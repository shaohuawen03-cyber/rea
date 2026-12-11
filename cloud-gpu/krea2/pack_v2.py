#!/usr/bin/env python3
"""把 v2 的 10 张复刻图打包成发布目录 + 总览图 + 复刻记录。"""
import csv
import glob
import json
import os
import shutil

from PIL import Image, ImageDraw

SRC = "cloud-gpu/results/krea2-v2-out1"
OUT = "replica_publish_v2"
os.makedirs(OUT, exist_ok=True)

manifest = json.load(open(os.path.join(SRC, "replica_replica_manifest.json"), encoding="utf-8"))
items = sorted(manifest["items"], key=lambda d: d["num"])

rows = []
thumbs = []
for it in items:
    num = it["num"]
    jpgs = glob.glob(os.path.join(SRC, "replica_%s_*K2复刻.jpg" % num))
    if not jpgs:
        print("MISSING", num)
        continue
    src = jpgs[0]
    dst = os.path.join(OUT, os.path.basename(src))
    shutil.copy2(src, dst)
    with Image.open(dst) as im:
        w, h = im.size
        thumbs.append((num, im.copy(), it.get("left", ""), it.get("right", "")))
    rows.append({
        "编号": num,
        "文案左": it.get("left", ""),
        "文案右": it.get("right", ""),
        "尺寸": "%dx%d" % (w, h),
        "生成耗时秒": it.get("gen_seconds"),
        "随机种子": it.get("seed"),
        "完成时间UTC": it.get("finished_at_utc"),
        "LoRA": "bubu_lora_r32_448 (r32, mult 1.0)",
        "VAE分块": "tile 384 (原生尺寸直出)",
        "文件": os.path.basename(dst),
    })

# 总览：5 列 × 2 行
COLS, ROWS = 5, 2
TH = 420
cell_w = TH
cell_h = int(TH * 1376 / 848) + 46
sheet = Image.new("RGB", (COLS * cell_w, ROWS * cell_h), "white")
draw = ImageDraw.Draw(sheet)
for i, (num, im, left, right) in enumerate(thumbs):
    im2 = im.copy()
    im2.thumbnail((cell_w - 12, cell_h - 52), Image.LANCZOS)
    cx = (i % COLS) * cell_w + (cell_w - im2.width) // 2
    cy = (i // COLS) * cell_h + 8
    sheet.paste(im2, (cx, cy))
    draw.text(((i % COLS) * cell_w + 10, cy + im2.height + 10),
              "%s  %s / %s" % (num, left, right), fill="#4A342A")

sheet.save(os.path.join(OUT, "总览-10张复刻-v2.jpg"), quality=92, optimize=True)

with open(os.path.join(OUT, "复刻记录.csv"), "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

with open(os.path.join(OUT, "复刻记录.md"), "w", encoding="utf-8") as fh:
    fh.write("# 复刻记录（v2 · LoRA + 原生分辨率）\n\n")
    fh.write("生成方式：Krea 2 RAW + 布布风格 LoRA r32 + VAE 分块解码，原生尺寸直出，无放大。\n\n")
    fh.write("| 编号 | 文案 | 尺寸 | 耗时 | 完成时间(UTC) |\n|---|---|---|---|---|\n")
    for r in rows:
        fh.write("| %s | %s / %s | %s | %ss | %s |\n" % (
            r["编号"], r["文案左"], r["文案右"], r["尺寸"], r["生成耗时秒"], r["完成时间UTC"]))

print("packed %d images -> %s" % (len(rows), OUT))
for r in rows:
    print(" ", r["编号"], r["尺寸"], r["生成耗时秒"], "s")
