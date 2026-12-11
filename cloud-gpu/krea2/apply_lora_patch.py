#!/usr/bin/env python3
"""把 krea2_lora_train.py 改成「从 Drive 拉数据集 + T4 可训练」的正式版。

为什么需要补丁脚本：派发/轮询流程会 `git reset --hard origin/<branch>`，
本地未提交的改动会被冲掉。把改造固化成幂等脚本，重跑安全。

本脚本修掉两个实测故障（results/krea2-bubu-lora-out1/krea2_lora.json）：
  1. Drive 直链对较大文件返回 HTML 确认页 -> 10/10 图 UnidentifiedImageError。
     改为探测 Content-Type，是 HTML 就抓 confirm token，再走 usercontent 直链。
  2. `--convrot_int8` 走 Triton，在 T4(sm_75) 上 make_ttgir -> PassManager::run
     failed，训练 0/32 步即崩。去掉它，只用 block swap。

用法：python3 cloud-gpu/krea2/apply_lora_patch.py
"""

from __future__ import annotations

import sys

TARGET = "cloud-gpu/jobs/krea2_lora_train.py"

# --- 替换掉原来的「数据集来源」整块（从 materialize_* / fetch_dataset 起） ---
DRIVE_BLOCK = r'''# 数据集直接从 Google Drive 拉原始 10 张图。
# 不内联 base64：8 MB 会把脚本撑到 8.2 MB，Kaggle 内核 push 直接 400。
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


def _drive_download(fid, dst):
    """下载 Drive 文件，兼容大文件的 HTML 确认页。

    直接 GET /uc?id=... 时，超过阈值的文件会回一个确认页 HTML 而不是图片，
    上一轮 10/10 都是这么拿到 HTML 的。这里先探测 Content-Type，是 HTML
    就抓 confirm token，再用 usercontent 直链兜底。
    """
    import re as _re
    ua = {"User-Agent": "arena-krea2"}
    first = "https://drive.google.com/uc?export=download&id=" + fid
    html = ""
    with urllib.request.urlopen(urllib.request.Request(first, headers=ua), timeout=300) as r:
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "text/html" not in ctype:
            with open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
            if os.path.getsize(dst) > 20000:
                return
        else:
            html = r.read().decode("utf-8", "ignore")

    token = None
    for pat in (r'name="confirm"\s+value="([^"]+)"', r"confirm=([0-9A-Za-z_-]+)",
                r'id="download-form"[^>]*action="([^"]+)"'):
        m = _re.search(pat, html)
        if m:
            token = m.group(1)
            break
    if token and token.startswith("http"):
        url = token
    elif token:
        url = ("https://drive.usercontent.google.com/download?id=" + fid
               + "&export=download&confirm=" + token)
    else:
        url = "https://drive.usercontent.google.com/download?id=" + fid + "&export=download"
    with urllib.request.urlopen(urllib.request.Request(url, headers=ua), timeout=600) as r, \
            open(dst, "wb") as f:
        shutil.copyfileobj(r, f)
    if os.path.getsize(dst) < 20000:
        raise RuntimeError("drive returned %d bytes (likely HTML)" % os.path.getsize(dst))


def materialize_drive_dataset():
    """从 Drive 下载原图 -> 裁掉气泡区 -> 配字幕，得到干净训练集。"""
    from PIL import Image
    root = os.path.join(WORK, "dataset", "bubu")
    os.makedirs(root, exist_ok=True)
    done = 0
    for num, fid in DRIVE_FILES.items():
        dst = os.path.join(root, num + "_bu.png")
        try:
            if not os.path.exists(dst):
                raw = os.path.join(root, num + "_src.bin")
                _drive_download(fid, raw)
                im = Image.open(raw).convert("RGB")
                w, h = im.size
                # 裁掉上方 42%（气泡带），居中裁成 2:3，让 LoRA 专注角色与场景
                crop = im.crop((0, int(h * 0.42), w, h))
                cw, ch = crop.size
                tw = min(cw, int(ch * 2 / 3))
                x0 = (cw - tw) // 2
                crop.crop((x0, 0, x0 + tw, ch)).save(dst)
                os.remove(raw)
            with open(os.path.join(root, num + "_bu.txt"), "w", encoding="utf-8") as f:
                f.write(CAPTIONS[num])
            done += 1
        except Exception as exc:  # noqa: BLE001
            stage("dataset %s failed" % num,
                  error="%s: %s" % (type(exc).__name__, str(exc)[:150]))
    stage("drive dataset", ok=done, total=len(DRIVE_FILES), dir=root)
    return root if done >= 6 else None


'''

SUBS = [
    ('RES = int(os.environ.get("K2_RES", "512"))          # T4 上 512 起步，显存够了再抬',
     'RES = int(os.environ.get("K2_RES", "768"))          # 768 起步；OOM 回落 640/512'),
    ('EPOCHS = int(os.environ.get("K2_EPOCHS", "1"))       # 冒烟默认 1；正式跑由外部注入',
     'EPOCHS = int(os.environ.get("K2_EPOCHS", "16"))      # docs 推荐 16 epoch'),
    ('SMOKE = os.environ.get("K2_SMOKE", "1") == "1"',
     'SMOKE = os.environ.get("K2_SMOKE", "0") == "1"       # 默认正式训练\n'
     'WINDOW = int(os.environ.get("K2_WINDOW", "0"))        # >0 开窗口注意力省显存'),
    ('"--output_dir", out_dir, "--output_name", "krea2_lora_smoke",',
     '"--output_dir", out_dir, "--output_name", "bubu_lora_r%d_%d" % (RANK, RES),'),
    # 去掉 Triton 崩溃源，并加窗口注意力开关
    ('        # T4 关键：无 fp8 硬件，用 ConvRot int8 + block swap\n'
     '        "--convrot_int8", "--blocks_to_swap", str(BLOCKS),\n    ]',
     '        # T4：block swap 把主块换到 CPU。不要用 --convrot_int8：\n'
     '        # 它走 Triton kernel，在 T4(sm_75) 上 make_ttgir -> PassManager::run failed。\n'
     '        "--blocks_to_swap", str(BLOCKS),\n'
     '        *(["--window_attn_size", str(WINDOW)] if WINDOW > 0 else []),\n    ]'),
    ('    inline = materialize_inline_dataset()', '    inline = materialize_drive_dataset()'),
]


def main() -> int:
    s = open(TARGET, encoding="utf-8").read()
    changed = []

    # 1) 数据集区块整块替换（把 _drive_download 一定带进去）
    if "def _drive_download" not in s:
        start = None
        for cand in ("def materialize_inline_dataset()",
                     "def materialize_drive_dataset()",
                     "def fetch_dataset()"):
            if cand in s:
                start = s.index(cand)
                break
        if start is not None:
            s = s[:start] + DRIVE_BLOCK + s[s.index("def fetch_dataset()"):]
            changed.append("drive dataset + confirm-token download")

    # 2) 其余定点替换
    for a, b in SUBS:
        if a in s and b not in s:
            s = s.replace(a, b)
            changed.append(a.strip().splitlines()[0][:44])

    # 3) 字幕配对校验
    if "captions missing" not in s:
        old = ('    report["dataset"] = {"image_dir": image_dir,\n'
               '                         "images": len([f for f in os.listdir(image_dir)\n'
               '                                        if f.lower().endswith((".png", ".jpg", ".jpeg"))])}')
        new = ('    imgs = [f for f in os.listdir(image_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]\n'
               '    caps = [f for f in os.listdir(image_dir) if f.endswith(".txt")]\n'
               '    report["dataset"] = {"image_dir": image_dir, "images": len(imgs), "captions": len(caps)}\n'
               '    stage("dataset ready", images=len(imgs), captions=len(caps))\n'
               '    if len(caps) < len(imgs):\n'
               '        report["error"] = "captions missing"\n'
               '        json.dump(report, open(os.path.join(OUT, "krea2_lora.json"), "w"), indent=2)\n'
               '        return 1')
        if old in s:
            s = s.replace(old, new)
            changed.append("caption pairing check")

    # 4) 清掉不再需要的内联 base64
    if "DATASET_B64" in s:
        import re as _re
        s = _re.sub(r'DATASET_B64 = """.*?"""\n\n', "", s, flags=_re.S)
        changed.append("drop inline base64 blob")

    open(TARGET, "w", encoding="utf-8").write(s)
    print("%s: %d bytes" % (TARGET, len(s)))
    print("changes:", changed or "none (already patched)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
