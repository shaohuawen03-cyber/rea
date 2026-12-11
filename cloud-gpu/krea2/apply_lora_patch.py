#!/usr/bin/env python3
"""把 krea2_lora_train.py 改成「从 Drive 拉数据集」的正式训练版。

为什么需要这个补丁脚本：轮询/派发流程会 `git reset --hard origin/<branch>`，
本地未提交的改动会被冲掉。把改造固化成脚本，重跑幂等。

用法：python3 cloud-gpu/krea2/apply_lora_patch.py
"""

from __future__ import annotations

import re
import sys

TARGET = "cloud-gpu/jobs/krea2_lora_train.py"

DRIVE_BLOCK = '''# 数据集直接从 Google Drive 拉原始 10 张图（文件 ID 已公开可下载）。
# 不在仓库里内联 base64：8 MB 会把脚本撑到 8.2 MB，Kaggle 内核 push 直接 400 拒绝。
DRIVE_FILES = {
    "121": "1jWgLETPZ1fA8Dt2XXVoa8S8483HKPPTs", "122": "1L6CCADV9NujNI1nt2-LjfgAro37ho3fQ",
    "123": "1pOfB2HalGYYwRo97_GC8kXa-GCBoCdUp", "124": "1eKwFgnqzIiabWEK1rJ6DWQMD82qORvPr",
    "125": "15ovG0TJ2i9FrVtRjy9XKk3S-yeswt9T4", "126": "12nDDUWiDkMkrLP48O4Nhw5iOqzZYbDH6",
    "127": "1hhCB0Fgo4wPAnXksqwGlKrlSSS9v8dBd", "128": "1p8c9iD-LP3qZ6HjBzjFWF-tGMB1mp2QJ",
    "129": "11CqW03F9MCfVJ6b5354AIHoLo9fyzMLl", "130": "1dBRt_EQk89dHuJtt7bWbxUW_BUFwccyC",
}

# 字幕：统一触发词 + 两个角色的固定描述 + 该张场景。刻意不写气泡文字。
CAPTIONS = {
 "121": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks holding a ball of lint yarn, a brown bear with yellow cheeks hugging a white quilt, pastel laundry room with washing machines and wicker baskets",
 "122": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks holding a cotton candy on a stick standing on a light blue cart, a brown bear with yellow cheeks holding a paper bag, blue sky with pastel clouds",
 "123": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks peeking out of a cardboard box, a brown bear with yellow cheeks holding a clear umbrella, cozy apartment hallway with pastel doors",
 "124": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks sleeping on a big loaf of bread, a brown bear with yellow cheeks in a checkered apron, warm bakery with bread shelves and an oven",
 "125": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks reaching for a capsule toy from a pastel gachapon machine, a brown bear with yellow cheeks cheering with raised arms, mint green shop with bunting flags",
 "126": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks riding a wooden toy train, a brown bear with yellow cheeks in the wagon behind, children's room with tracks and blocks",
 "127": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks hugging a pink heart on a crescent moon, a brown bear with yellow cheeks holding a charging cable, starry night sky with purple clouds",
 "128": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks pulling a rainbow ribbon, a brown bear with yellow cheeks mending it with an awl, craft shop with thread spools and buttons",
 "129": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks driving a round bubble submarine, a brown bear with yellow cheeks swimming beside it, underwater with a yellow rubber duck",
 "130": "bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks hugging a pink heart, a brown bear with yellow cheeks holding a paper bag, night city street with a star street lamp and a vending machine",
}


def materialize_drive_dataset() -> str | None:
    """从 Drive 下载原图 -> 裁掉气泡区 -> 配字幕，得到干净训练集。"""
    from PIL import Image
    root = os.path.join(WORK, "dataset", "bubu")
    os.makedirs(root, exist_ok=True)
    done = 0
    for num, fid in DRIVE_FILES.items():
        dst = os.path.join(root, f"{num}_bu.png")
        try:
            if not os.path.exists(dst):
                url = f"https://drive.google.com/uc?id={fid}&export=download"
                raw = os.path.join(root, f"{num}_src.bin")
                with urllib.request.urlopen(
                        urllib.request.Request(url, headers={"User-Agent": "arena-krea2"}),
                        timeout=300) as r, open(raw, "wb") as f:
                    shutil.copyfileobj(r, f)
                im = Image.open(raw).convert("RGB")
                w, h = im.size
                # 裁掉上方 42%（气泡带），居中裁成 2:3，让 LoRA 专注角色与场景
                crop = im.crop((0, int(h * 0.42), w, h))
                cw, ch = crop.size
                tw = min(cw, int(ch * 2 / 3))
                x0 = (cw - tw) // 2
                crop.crop((x0, 0, x0 + tw, ch)).save(dst)
                os.remove(raw)
            with open(os.path.join(root, f"{num}_bu.txt"), "w", encoding="utf-8") as f:
                f.write(CAPTIONS[num])
            done += 1
        except Exception as exc:  # noqa: BLE001
            stage(f"dataset {num} failed", error=f"{type(exc).__name__}: {str(exc)[:150]}")
    stage("drive dataset", ok=done, total=len(DRIVE_FILES), dir=root)
    return root if done >= 6 else None


'''


def main() -> int:
    s = open(TARGET, encoding="utf-8").read()
    changed = []

    # 1) 去掉可能残留的内联数据集
    if "DATASET_B64" in s:
        s = re.sub(r'DATASET_B64 = """.*?"""\n\n', "", s, flags=re.S)
        changed.append("drop inline dataset")

    # 2) 正式训练默认值
    subs = [
        ('RES = int(os.environ.get("K2_RES", "512"))          # T4 上 512 起步，显存够了再抬',
         'RES = int(os.environ.get("K2_RES", "768"))          # 768 起步；OOM 回落 640/512'),
        ('EPOCHS = int(os.environ.get("K2_EPOCHS", "1"))       # 冒烟默认 1；正式跑由外部注入',
         'EPOCHS = int(os.environ.get("K2_EPOCHS", "16"))      # docs 推荐 16 epoch'),
        ('SMOKE = os.environ.get("K2_SMOKE", "1") == "1"',
         'SMOKE = os.environ.get("K2_SMOKE", "0") == "1"       # 默认正式训练'),
        ('"--output_dir", out_dir, "--output_name", "krea2_lora_smoke",',
         '"--output_dir", out_dir, "--output_name", f"bubu_lora_r{RANK}_{RES}",'),
    ]
    for a, b in subs:
        if a in s:
            s = s.replace(a, b)
            changed.append(a[:40])

    # 3) 数据集来源改为 Drive
    if "materialize_drive_dataset" not in s:
        start = s.index("def materialize_inline_dataset()") if "def materialize_inline_dataset()" in s \
            else s.index("def fetch_dataset()")
        end = s.index("def fetch_dataset()")
        s = s[:start] + DRIVE_BLOCK + s[end:]
        changed.append("drive dataset")
    inline_call = re.search(r"    inline = materialize_\w+\(\)", s)
    if inline_call and "materialize_drive_dataset()" not in inline_call.group(0):
        s = s.replace(inline_call.group(0), "    inline = materialize_drive_dataset()")
        changed.append("switch call")

    # 4) 数据集校验（图/字幕配对）
    if "captions missing" not in s:
        old = '''    report["dataset"] = {"image_dir": image_dir,
                         "images": len([f for f in os.listdir(image_dir)
                                        if f.lower().endswith((".png", ".jpg", ".jpeg"))])}'''
        new = '''    imgs = [f for f in os.listdir(image_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    caps = [f for f in os.listdir(image_dir) if f.endswith(".txt")]
    report["dataset"] = {"image_dir": image_dir, "images": len(imgs), "captions": len(caps)}
    stage("dataset ready", images=len(imgs), captions=len(caps))
    if len(caps) < len(imgs):
        report["error"] = "captions missing"
        json.dump(report, open(os.path.join(OUT, "krea2_lora.json"), "w"), indent=2)
        return 1'''
        if old in s:
            s = s.replace(old, new)
            changed.append("dataset check")

    if "import base64" in s and "base64." not in s.replace("import base64", ""):
        s = s.replace("import base64\n", "")
        changed.append("drop unused base64 import")

    open(TARGET, "w", encoding="utf-8").write(s)
    print(f"{TARGET}: {len(s)} bytes; changes: {changed or 'none (already patched)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
