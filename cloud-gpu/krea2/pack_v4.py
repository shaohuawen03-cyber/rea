#!/usr/bin/env python3
"""打包 v3 场景测试：5 张 + 总览 + 逐张时间记录。"""
import csv
import glob
import json
import os
import shutil

from PIL import Image, ImageDraw

SRC = "cloud-gpu/results/krea2-v4-out1"
OUT = "replica_publish_v4"
os.makedirs(OUT, exist_ok=True)

man = json.load(open(os.path.join(SRC, "replica_replica_manifest.json"), encoding="utf-8"))
items = sorted(man["items"], key=lambda d: d["num"])

SCENE_CN = {
    "301": "秋天邮局",
    "302": "雪中小屋热可可",
    "303": "星空馆",
    "304": "明信片小店",
    "305": "图书馆梯子",
    "306": "天台晾衣",
    "307": "小小茶室",
    "308": "松饼早晨",
    "309": "山顶放风筝",
    "310": "水族馆隧道",
}

rows, thumbs = [], []
for it in items:
    num = it["num"]
    hits = glob.glob(os.path.join(SRC, "replica_%s_*K2复刻.jpg" % num))
    if not hits:
        print("MISSING", num)
        continue
    dst = os.path.join(OUT, os.path.basename(hits[0]))
    shutil.copy2(hits[0], dst)
    with Image.open(dst) as im:
        w, h = im.size
        thumbs.append((num, im.copy(), it.get("left", ""), it.get("right", "")))
    rows.append({
        "编号": num,
        "场景": SCENE_CN.get(num, it.get("slug", "")),
        "文案左": it.get("left", ""),
        "文案右": it.get("right", ""),
        "尺寸": "%dx%d" % (w, h),
        "生成耗时秒": it.get("gen_seconds"),
        "随机种子": it.get("seed"),
        "开始时间UTC": it.get("started_at_utc", ""),
        "完成时间UTC": it.get("finished_at_utc"),
        "LoRA": "bubu_lora_r32_448 (r32, mult 1.0)",
        "VAE分块": "tile 384 (原生直出)",
        "文件": os.path.basename(dst),
    })

COLS, ROWS, TH = 5, 2, 400
cell_w = TH
cell_h = int(TH * 1376 / 848) + 48
sheet = Image.new("RGB", (COLS * cell_w, ROWS * cell_h), "white")
d = ImageDraw.Draw(sheet)
for i, (num, im, left, right) in enumerate(thumbs):
    t = im.copy()
    t.thumbnail((cell_w - 12, cell_h - 54), Image.LANCZOS)
    cx = (i % COLS) * cell_w + (cell_w - t.width) // 2
    cy = (i // COLS) * cell_h + 8
    sheet.paste(t, (cx, cy))
    d.text(((i % COLS) * cell_w + 8, cy + t.height + 8),
           "%s %s" % (num, SCENE_CN.get(num, "")), fill="#4A342A")
sheet.save(os.path.join(OUT, "总览-10张场景-v4.jpg"), quality=92, optimize=True)

with open(os.path.join(OUT, "场景记录-v4.csv"), "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

with open(os.path.join(OUT, "场景记录-v4.md"), "w", encoding="utf-8") as fh:
    fh.write("# v4 场景记录（10 张）\n\n")
    fh.write("角色 IP 已冻结（LoRA r32 + 原生尺寸 + VAE 分块解码）。本轮只动**场景**。\n\n")
    fh.write("## 优化手段\n\n")
    fh.write("1. 每个场景明确写出**前/中/后三层**，强制模型分层布局\n")
    fh.write("2. 加**方向光**（窗光/烛光/灯笼光），不再均光\n")
    fh.write("3. 道具写**成组**而不是单件（一篮面包、一排罐子）\n")
    fh.write("4. 提示词补 `rich detailed background / clear depth layers / filled composition`\n\n")
    fh.write("## 逐张记录\n\n")
    fh.write("| 编号 | 场景 | 文案 | 尺寸 | 耗时 | 完成时间(UTC) |\n|---|---|---|---|---|---|\n")
    for r in rows:
        fh.write("| %s | %s | %s / %s | %s | %ss | %s |\n" % (
            r["编号"], r["场景"], r["文案左"], r["文案右"],
            r["尺寸"], r["生成耗时秒"], r["完成时间UTC"]))
    fh.write("\n## 修掉的问题\n\n")
    fh.write("上一轮气泡缺字（「面包 出 ！」少了「刚炉」）。原因是内联字体是给 v2 文案手挑的"
             "子集，v3 新字（刚/炉/咬/雨/声/听/故/事/更/甜）没有字形。\n\n")
    fh.write("已改为 `rebuild_font.py`：**从代码里所有文案表自动收集字符**，"
             "再从 fontsource 的 102 个分片中挑出覆盖它们的 15 片合并、子集化。"
             "验证 93 个汉字零缺失。以后加新场景不会再漏字。\n")

print("packed %d -> %s" % (len(rows), OUT))
for r in rows:
    print(" ", r["编号"], r["场景"], r["尺寸"], r["生成耗时秒"])
