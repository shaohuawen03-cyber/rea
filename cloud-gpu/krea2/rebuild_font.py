#!/usr/bin/env python3
"""重建内联字体子集：字符集从 payload 的所有文案表自动提取。

背景：v2 的字体是手挑字符子集，v3 加了新场景后「刚/炉/咬/雨/声/听/故/事/更/甜」
等字没有字形，气泡里直接空白（「面包 出 ！」）。手维护字符表必然漏字，
所以这里改成从代码里所有文案来源自动收集字符，再子集化。

fontsource 的 noto-sans-sc 把字形切成 102 个 unicode-range 分片，任一片都不全
（93 个汉字散在 15 片里），所以要用 fontTools.merge 把需要的分片并起来。
手工拼 glyf 表会破坏 hmtx 一致性（TTLibError: not enough hmtx data），别那么干。

用法：
    /tmp/v3/bin/python cloud-gpu/krea2/rebuild_font.py --payload cloud-gpu/jobs/krea2_replica.py --embed
"""

from __future__ import annotations

import argparse
import base64
import glob
import os
import re
import sys

from fontTools import subset
from fontTools.merge import Merger
from fontTools.ttLib import TTFont

# 文案一定会用到：标点、数字、英文（编号/种子出现在标记里）
EXTRA = (
    "！？，。、；：（）《》「」…—～· \n"
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "@#%&*+=/\\|<>[]{}'\"`^_$"
)

SHARD_GLOB = "/tmp/fsrc/package/files/noto-sans-sc-*-400-normal.woff2"


def collect_chars(payload: str) -> set[str]:
    """导入 payload，读所有场景表的字符串字段。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(payload)))
    mod_name = os.path.splitext(os.path.basename(payload))[0]
    mod = __import__(mod_name)
    chars: set[str] = set()
    for attr in ("SCENES", "V3_SCENES", "VNEXT_SCENES"):
        for row in getattr(mod, attr, None) or []:
            for cell in row:
                if isinstance(cell, str):
                    chars.update(cell)
    return chars


def pick_shards(chars: set[str]) -> tuple[list[str], set[str]]:
    """挑出能覆盖这些字符的分片，返回 (文件列表, 已覆盖字符)。"""
    files = sorted(glob.glob(SHARD_GLOB))
    if not files:
        raise SystemExit("找不到 woff2 源字体：先 npm pack @fontsource/noto-sans-sc 并解包到 /tmp/fsrc")
    need: list[str] = []
    covered: set[str] = set()
    for f in files:
        try:
            cmap = TTFont(f).getBestCmap() or {}
        except Exception:
            continue
        hit = {c for c in chars if ord(c) in cmap}
        if hit:
            need.append(f)
            covered |= hit
    return need, covered


def build(chars: set[str], out_path: str) -> dict:
    need, covered = pick_shards(chars)
    missing = sorted(chars - covered)
    if not need:
        raise SystemExit("没有任何分片覆盖所需字符")

    merged_path = "/tmp/font_merged.ttf"
    if len(need) == 1:
        src = need[0]
    else:
        merger = Merger()
        font = merger.merge(need)
        font.save(merged_path)
        src = merged_path

    opts = subset.Options()
    opts.layout_features = ["*"]
    opts.name_IDs = ["*"]
    opts.notdef_outline = True
    opts.recalc_bounds = True
    opts.drop_tables += ["DSIG"]
    f = subset.load_font(src, opts)
    sub = subset.Subsetter(options=opts)
    sub.populate(text="".join(sorted(chars)))
    sub.subset(f)
    subset.save_font(f, out_path, opts)

    return {
        "shards": len(need),
        "covered": len(covered),
        "missing": "".join(missing)[:120],
        "missing_count": len(missing),
        "bytes": os.path.getsize(out_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", default="cloud-gpu/jobs/krea2_replica.py")
    ap.add_argument("--out", default="/tmp/font_subset.ttf")
    ap.add_argument("--embed", action="store_true")
    args = ap.parse_args()

    chars = collect_chars(args.payload) | set(EXTRA)
    cjk = {c for c in chars if "\u4e00" <= c <= "\u9fff"}
    print("需要字符 %d（汉字 %d）" % (len(chars), len(cjk)))

    info = build(chars, args.out)
    print("子集：%s" % info)

    # 验证：每个汉字都要有字形
    cmap = TTFont(args.out).getBestCmap() or {}
    gone = [c for c in sorted(cjk) if ord(c) not in cmap]
    print("验证缺失汉字 %d %s" % (len(gone), "".join(gone[:60])))
    if gone:
        print("!! 仍有缺字，不要提交")
        return 1
    print("✅ 全部汉字都有字形")

    if args.embed:
        b64 = base64.b64encode(open(args.out, "rb").read()).decode("ascii")
        src = open(args.payload, encoding="utf-8").read()
        new_src, n = re.subn(r'FONT_B64 = "[^"]*"',
                             'FONT_B64 = "%s"' % b64, src, count=1)
        if n != 1:
            print("!! 没找到 FONT_B64")
            return 1
        open(args.payload, "w", encoding="utf-8").write(new_src)
        print("已写回，FONT_B64 %d 字符，payload %.0f KB"
              % (len(b64), os.path.getsize(args.payload) / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
