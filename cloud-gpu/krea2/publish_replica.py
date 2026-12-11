#!/usr/bin/env python3
"""把复刻结果整理成 Drive 上传目录 + 可读的时间记录表。

输入（来自 relay 的 output 拉取）：
  cloud-gpu/results/krea2-replica-outN/replica_replica_manifest.json

输出：
  replica_publish/                     ← 整个目录上传到 Drive
    121_烦恼洗衣机_K2复刻.jpg …          ← 10 张成图
    复刻记录.csv                        ← Excel 可直开的时间/参数表
    复刻记录.md                         ← 人读版说明
    replica_manifest.json               ← 完整机器可读记录
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from datetime import datetime

OUT = "replica_publish"
SRC_GLOB = "cloud-gpu/results/krea2-replica-out*/replica_replica_manifest.json"

TITLES = {
    "121": "烦恼洗衣机", "122": "云朵棉花糖", "123": "小雨快递", "124": "面包枕头",
    "125": "勇气扭蛋", "126": "草莓列车", "127": "月亮充电站", "128": "彩虹修补店",
    "129": "泡泡潜水艇", "130": "晚安自动贩卖机",
}
SOURCE_PX = {"121": "768x1376", "122": "768x1376", "127": "768x1376"}


def latest_manifest() -> str:
    cands = []
    for pat_root in ("cloud-gpu/results",):
        if not os.path.isdir(pat_root):
            continue
        for d in os.listdir(pat_root):
            if not d.startswith("krea2-replica-out"):
                continue
            f = os.path.join(pat_root, d, "replica_replica_manifest.json")
            if os.path.exists(f):
                cands.append((os.path.getmtime(f), f))
    if not cands:
        sys.exit("没有找到 replica_manifest.json")
    return max(cands)[1]


def main() -> int:
    mf = latest_manifest()
    data = json.load(open(mf, encoding="utf-8"))
    items = data.get("items", [])
    print(f"manifest: {mf}  items={len(items)}")

    os.makedirs(OUT, exist_ok=True)
    rows = []
    copied = 0
    for it in items:
        num = it["num"]
        title = TITLES.get(num, it.get("slug", ""))
        src = None
        # 成图在 results/<job>/replica/<name>，先找同名文件
        base = it.get("path")
        if base:
            for cand in (os.path.join(os.path.dirname(mf), "replica", base),
                         os.path.join("cloud-gpu/results", "krea2-replica-out1", "replica", base)):
                if os.path.exists(cand):
                    src = cand
                    break
        dst_name = f"{num}_{title}_K2复刻.jpg"
        if src:
            shutil.copy2(src, os.path.join(OUT, dst_name))
            copied += 1
        rows.append({
            "编号": num,
            "主题": title,
            "源图尺寸": SOURCE_PX.get(num, "848x1264"),
            "复刻尺寸": f"{it.get('size', ['', ''])[0]}x{it.get('size', ['', ''])[1]}"
                        if it.get("size") else "",
            "生成尺寸": ("x".join(map(str, it["gen_size"])) if it.get("gen_size") else ""),
            "随机种子": it.get("seed", ""),
            "生成耗时秒": it.get("gen_seconds", ""),
            "生成完成时间UTC": it.get("finished_at_utc", ""),
            "排版完成时间UTC": it.get("composed_at_utc", ""),
            "左气泡": it.get("left", ""),
            "右气泡": it.get("right", ""),
            "文件名": dst_name if src else "",
            "提示词": it.get("prompt", ""),
        })

    # CSV：加 BOM，Excel 打开中文不乱码
    csv_path = os.path.join(OUT, "复刻记录.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    shutil.copy2(mf, os.path.join(OUT, "replica_manifest.json"))

    started = data.get("started_at_utc", "")
    finished = data.get("finished_at_utc", "")
    total_s = sum(r["生成耗时秒"] or 0 for r in rows)
    md = [
        "# 复刻记录",
        "",
        f"- 任务开始（UTC）：`{started}`",
        f"- 任务结束（UTC）：`{finished}`",
        f"- 成图数量：**{copied} / {len(items)}**",
        f"- 总生成耗时：**{total_s:.1f} 秒**（约 {total_s/60:.1f}  GPU 分钟）",
        "",
        "## 逐张明细",
        "",
        "| 编号 | 主题 | 输出尺寸 | 种子 | 耗时(s) | 完成时间(UTC) | 文案 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(f"| {r['编号']} | {r['主题']} | {r['复刻尺寸']} | {r['随机种子']} | "
                  f"{r['生成耗时秒']} | {r['生成完成时间UTC']} | "
                  f"{r['左气泡']} / {r['右气泡']} |")
    md += [
        "",
        "## 方法",
        "",
        "1. Krea 2 Turbo（Kaggle T4，8 步，fp8_scaled，blocks_to_swap 26）按源图长宽比生成**无文字**底图。",
        "2. PIL 代码合成中文对话气泡（思源黑体 Bold 子集，字符从文案表程序化提取，零缺字）。",
        "",
        "时间均为 UTC；本地时间 = UTC + 9（东京）。",
    ]
    open(os.path.join(OUT, "复刻记录.md"), "w", encoding="utf-8").write("\n".join(md))

    print(f"copied={copied} -> {OUT}/")
    return 0 if copied else 2


if __name__ == "__main__":
    sys.exit(main())
