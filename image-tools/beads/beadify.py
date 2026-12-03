#!/usr/bin/env python3
"""图片 -> 拼豆图纸（本地 CPU，不占任何云端额度）。

上游仓库（均由本脚本在首次运行时 clone 到 .cache/image-tools/upstream/，并固定到下面的 SHA）：

- 引擎  TrinityYao54/photo-to-pindou  (MIT)  scripts/convert.py
        prepare / quantize / limit_colors / declutter / render_chart / render_preview
- 色卡  HansBug/pindou-color-data    (MIT)  mard-221-alfonse-doudou/colors.json
        MARD 221 色，国内 2.6mm 小豆最通用的色号体系

本脚本只做编排，不改上游算法：

1. 按目标宽度推导行数，保留原图比例（手机壁纸 1080x2400 -> 52x116 / 104x231 / 156x347）；
2. 逐张、逐尺寸调用上游函数，渲染参数按格数自适应，避免大图预览把内存撑爆；
3. 补上上游没有的产物：像素图、用量 CSV（Excel 可直接打开）、元数据 JSON、全量汇总。

用法：
    python image-tools/beads/beadify.py IMG [IMG ...] --out DIR [--widths 52,104,156]
依赖：Pillow、numpy；系统没有中文字体时自动从 pymupdf 里取 Droid Sans Fallback。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / ".cache" / "image-tools" / "upstream"
FONT_CACHE = ROOT / ".cache" / "image-tools" / "fonts"

ENGINE = {
    "name": "TrinityYao54/photo-to-pindou",
    "url": "https://github.com/TrinityYao54/photo-to-pindou.git",
    "sha": "273f780cf1a8d9f6bc6dc6ee7d9edd4c8d29ab3c",
    "license": "MIT",
}
PALETTE = {
    "name": "HansBug/pindou-color-data",
    "url": "https://github.com/HansBug/pindou-color-data.git",
    "sha": "178dafbc9e77d3de556550dbd058270200129186",
    "license": "MIT",
    "series": "mard-221-alfonse-doudou",
}

# 2.6mm 小豆一块大板是 52x52，宽度取 52 的整数倍最省板。
DEFAULT_WIDTHS = "52,104,156"
# 色数上限：种类太多没法备料；上游建议 58~72 格宽用 18~24 色。
AUTO_MAX_COLORS = {52: 24, 104: 40, 156: 56}


def ensure_clone(spec: dict, dest: Path) -> str:
    """Clone（完整历史，方便 checkout 到固定 SHA）并返回实际 HEAD。"""
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "--quiet", spec["url"], str(dest)], check=True)
    head = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if head != spec["sha"]:
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", spec["sha"]], check=True)
        head = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    if head != spec["sha"]:
        raise SystemExit(f"{spec['name']}: expected {spec['sha']}, got {head}")
    return head


def load_engine(engine_dir: Path):
    path = engine_dir / "scripts" / "convert.py"
    spec = importlib.util.spec_from_file_location("pindou_convert", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def setup_font(conv, font_path: str | None) -> str:
    """让上游的 font() 能画出中文；返回实际使用的字体路径。"""
    if font_path:
        conv.CJK = conv.CJK_B = conv.FB = conv.FB_B = font_path
        return font_path
    # 只认上游的 CJK 字体路径：FB 里的 DejaVu 没有中日韩字形，回落到它中文会整段消失。
    for candidate in (conv.CJK, conv.CJK_B):
        if os.path.exists(candidate):
            return candidate
    # 沙箱里通常没有中文字体：PyMuPDF 自带 Droid Sans Fallback（Apache-2.0），覆盖中日韩字形。
    try:
        import pymupdf  # type: ignore

        FONT_CACHE.mkdir(parents=True, exist_ok=True)
        cached = FONT_CACHE / "DroidSansFallback.ttf"
        if not cached.exists():
            cached.write_bytes(pymupdf.Font("cjk").buffer)
        conv.CJK = conv.CJK_B = conv.FB = conv.FB_B = str(cached)
        return str(cached)
    except Exception as exc:  # pragma: no cover - 环境缺字体时的降级
        print(f"[warn] 没有可用的中文字体（{exc}），图纸里的中文会缺失", file=sys.stderr)
        return ""


def preview_cell_for(cols: int, rows: int, budget_px: int = 80_000_000, ss: int = 3) -> int:
    """上游预览是 ss 倍超采样后缩小；按像素预算反推每颗豆的格边长。"""
    cell = int((budget_px / (ss * ss * cols * rows)) ** 0.5)
    return max(8, min(40, cell))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_one(conv, src: Path, out_dir: Path, width: int, max_colors: int, args, pal_lab, colors, pal_meta, engine_sha, font_used) -> dict:
    t0 = time.time()
    src_img = ImageOps.exif_transpose(Image.open(src))
    ratio = src_img.width / src_img.height
    height = max(4, round(width / ratio))
    grid = (width, height)

    small = conv.prepare(src_img, grid, "none", args.boost, args.contrast, not args.no_smooth)
    idx = conv.limit_colors(conv.quantize(small, pal_lab), pal_lab, max_colors)
    if args.declutter > 0:
        idx = conv.declutter(idx, args.declutter)
        idx = conv.limit_colors(idx, pal_lab, max_colors)
    counts = [(colors[k]["id"], int(n)) for k, n in Counter(idx.flatten()).most_common()]

    base = f"{src.stem}_{width}x{height}"
    chart = out_dir / f"{base}_图纸.png"
    preview = out_dir / f"{base}_预览.png"
    pixel = out_dir / f"{base}_像素.png"
    bom = out_dir / f"{base}_用量.csv"
    meta_path = out_dir / f"{base}.json"

    stats = f"尺寸 {width}×{height}  ·  MARD {len(counts)} 色  ·  {width * height} 颗"
    conv.render_chart(idx, colors, str(chart), counts, f"{args.title} · {src.stem}", stats, cell=args.cell)
    conv.render_preview(idx, colors, str(preview), cell=preview_cell_for(width, height))

    rgb = np.array([conv.hx(c["hex"]) for c in colors], dtype=np.uint8)[idx]
    Image.fromarray(rgb).resize((width * 8, height * 8), Image.NEAREST).save(pixel)

    by_id = {c["id"]: c for c in colors}
    with open(bom, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["色号", "HEX", "颗数", "色系"])
        for cid, n in counts:
            col = by_id[cid]
            w.writerow([cid, col["hex"], n, col.get("group", "")])
        w.writerow(["合计", "", width * height, ""])

    record = {
        "source": src.name,
        "source_sha256": sha256_of(src),
        "source_size": [src_img.width, src_img.height],
        "grid": {"cols": width, "rows": height, "beads": width * height},
        "palette": {"id": pal_meta.get("id"), "title": pal_meta.get("title"), "colors_used": len(counts)},
        "engine": {"repo": ENGINE["name"], "sha": engine_sha, "license": ENGINE["license"]},
        "params": {
            "max_colors": max_colors, "declutter": args.declutter, "boost": args.boost,
            "contrast": args.contrast, "smooth": not args.no_smooth, "chart_cell": args.cell,
            "font": font_used,
        },
        "counts": [{"code": cid, "hex": by_id[cid]["hex"], "count": n} for cid, n in counts],
        "files": {"chart": chart.name, "preview": preview.name, "pixel": pixel.name, "bom": bom.name},
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(time.time() - t0, 2),
    }
    meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    record["files"]["meta"] = meta_path.name
    gc.collect()
    print(f"[ok] {src.name} -> {base}  {len(counts)} 色  {time.time() - t0:.1f}s", flush=True)
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description="图片转拼豆图纸（MARD 221 色卡）")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default=str(ROOT / ".cache" / "image-tools" / "out" / "beads"))
    ap.add_argument("--widths", default=DEFAULT_WIDTHS, help="逗号分隔的目标宽度（格）")
    ap.add_argument("--max-colors", type=int, default=0, help="0=按宽度自动（52:24 / 104:40 / 156:56）")
    ap.add_argument("--declutter", type=int, default=1, help="孤立杂点合并轮数，0 关闭")
    ap.add_argument("--boost", type=float, default=1.10)
    ap.add_argument("--contrast", type=float, default=1.05)
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--cell", type=int, default=26, help="图纸每格像素")
    ap.add_argument("--title", default="拼豆图纸")
    ap.add_argument("--font", default="")
    ap.add_argument("--engine-dir", default=str(UPSTREAM / "photo-to-pindou"))
    ap.add_argument("--palette", default=str(UPSTREAM / "pindou-color-data" / PALETTE["series"] / "colors.json"))
    args = ap.parse_args()

    widths = [int(w) for w in args.widths.split(",") if w.strip()]
    if not widths or min(widths) < 4:
        raise SystemExit("--widths 至少 4 格")

    engine_sha = ensure_clone(ENGINE, Path(args.engine_dir))
    palette_path = Path(args.palette)
    if not palette_path.exists():
        ensure_clone(PALETTE, UPSTREAM / "pindou-color-data")
    if not palette_path.exists():
        raise SystemExit(f"找不到色卡：{palette_path}")

    conv = load_engine(Path(args.engine_dir))
    font_used = setup_font(conv, args.font or None)
    pal_meta = json.loads(palette_path.read_text(encoding="utf-8"))
    pname, colors = conv.load_palette(str(palette_path))
    pal_lab = conv.srgb_to_lab(np.array([conv.hx(c["hex"]) for c in colors], dtype=np.float64))
    print(f"[engine] {ENGINE['name']}@{engine_sha[:7]}  [palette] {pal_meta.get('title', pname)} {len(colors)} 色  [font] {font_used or 'default'}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for image in args.images:
        src = Path(image)
        if not src.exists():
            print(f"[skip] 不存在：{src}", file=sys.stderr)
            continue
        for width in widths:
            max_colors = args.max_colors or AUTO_MAX_COLORS.get(width, max(16, round(width * 0.36)))
            records.append(convert_one(conv, src, out_dir, width, max_colors, args, pal_lab, colors, pal_meta, engine_sha, font_used))

    summary = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": {"repo": ENGINE["name"], "url": ENGINE["url"], "sha": engine_sha, "license": ENGINE["license"]},
        "palette": {"repo": PALETTE["name"], "url": PALETTE["url"], "sha": PALETTE["sha"], "series": PALETTE["series"], "license": PALETTE["license"]},
        "widths": widths,
        "patterns": [{k: r[k] for k in ("source", "grid", "palette", "files", "seconds")} for r in records],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with open(out_dir / "_用量汇总.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["原图", "尺寸", "色号", "HEX", "颗数"])
        for r in records:
            for c in r["counts"]:
                w.writerow([r["source"], f"{r['grid']['cols']}x{r['grid']['rows']}", c["code"], c["hex"], c["count"]])

    total = sum(r["grid"]["beads"] for r in records)
    print(f"[done] {len(records)} 张图纸，合计 {total} 颗 -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
