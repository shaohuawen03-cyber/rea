#!/usr/bin/env python3
"""Krea 2 LoRA 微调（Kaggle T4 x2）—— musubi-tuner 官方推荐流程。

官方口径（docs/krea2.md + krea-ai/krea-2 README）：
  TRAIN on RAW  ->  RUN on Turbo
  * DiT: Krea-2 Raw（base，未蒸馏，可塑性强，是训练 LoRA 的底座）
  * 文本编码器 / VAE 输出**预缓存**，训练循环里不再加载这 8.3 GB + 243 MB
  * LoRA 默认打满 264 个 Linear（作者推荐 rank/alpha = 32）

T4 的现实（见 cloud-gpu/results/krea2-env-probe-20261210/）：
  * 16 GB 显存、31 GB 内存、无 fp8 硬件（compute 7.5）
  * 所以这里走 `--convrot_int8`（无 fp8 卡上的 int8 量化，权重砍半，配 triton 提速）
    + `--blocks_to_swap` 把 28 个主块里的若干块换到 CPU
  * 显存不够就自动逐级降级：block swap 加大 -> 分辨率降 -> batch 已经是 1

数据集：`--dataset-json` 指向一个 Drive/远端可下载的 zip（图片 + 同名 .txt 字幕），
或用 `KREA2_DATASET_URL` 直接给 URL。没有数据集时只跑「预缓存 + 1 步训练」的冒烟路径，
证明整条链路通，而不消耗数小时 GPU 额度。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile

WORK = "/tmp/krea2"
CKPT = os.path.join(WORK, "models")
REPO = os.path.join(WORK, "musubi-tuner")
OUT = "/kaggle/working"

# 训练底座必须用 RAW
RAW = ("Comfy-Org/Krea-2", "diffusion_models/krea2_raw_bf16.safetensors",
       "krea2_raw_bf16.safetensors", 26_283_332_608)
TE = ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_4b_bf16.safetensors",
      "qwen3vl_4b_bf16.safetensors", 8_875_719_384)
VAE = ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors",
       "qwen_image_vae.safetensors", 253_806_246)

RES = int(os.environ.get("K2_RES", "768"))          # 768 起步；OOM 就回落 640/512
BLOCKS = int(os.environ.get("K2_BLOCKS_TO_SWAP", "26"))
EPOCHS = int(os.environ.get("K2_EPOCHS", "16"))      # docs 推荐 16 epoch
RANK = int(os.environ.get("K2_LORA_RANK", "32"))
LR = os.environ.get("K2_LR", "1e-4")
SMOKE = os.environ.get("K2_SMOKE", "0") == "1"       # 默认正式训练

STAGES: list[dict] = []


def stage(name: str, **extra) -> None:
    STAGES.append({"stage": name, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra})
    print(f"[stage] {name} {json.dumps(extra, ensure_ascii=False)}", flush=True)


def run(cmd, timeout=7200, cwd=None, env=None):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    return {"rc": p.returncode, "seconds": round(time.time() - t0, 1),
            "tail": ((p.stdout or "")[-3000:] + (p.stderr or "")[-3000:]).strip()}


def download(repo, filename, dest, approx):
    if os.path.exists(dest) and os.path.getsize(dest) == approx:
        return {"skipped": True}
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    req = urllib.request.Request(url, headers={"User-Agent": "arena-krea2",
                                               **({"Range": f"bytes={have}-"} if have else {})})
    got = have
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if have else "wb") as f:
        while True:
            buf = r.read(8 << 20)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
    return {"bytes": got, "gib": round(got / 2**30, 2)}


# 数据集直接从 Google Drive 拉原始 10 张图（文件 ID 已公开可下载）。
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


# 数据集直接从 Google Drive 拉原始 10 张图。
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


def fetch_dataset() -> str | None:
    """取数据集：内联 > KREA2_DATASET_URL > 冒烟占位图。返回图片目录。"""
    inline = materialize_drive_dataset()
    if inline:
        return inline
    url = os.environ.get("KREA2_DATASET_URL", "").strip()
    root = os.path.join(WORK, "dataset")
    if url:
        os.makedirs(root, exist_ok=True)
        zpath = os.path.join(root, "data.zip")
        stage("dataset download", url=url.split("?")[0][:120])
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "arena"}), timeout=600) as r, \
                    open(zpath, "wb") as f:
                shutil.copyfileobj(r, f)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(root)
            for dirpath, _, files in os.walk(root):
                if sum(1 for x in files if x.lower().endswith((".png", ".jpg", ".jpeg"))) >= 2:
                    return dirpath
        except Exception as exc:  # noqa: BLE001
            stage("dataset failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
    # 无数据集：造 4 张几何占位图，只为验证管线（不产生有意义的 LoRA）
    gen_dir = os.path.join(root, "smoke")
    os.makedirs(gen_dir, exist_ok=True)
    try:
        from PIL import Image, ImageDraw
        for i, color in enumerate([(200, 60, 60), (60, 160, 200), (240, 200, 60), (90, 190, 120)]):
            im = Image.new("RGB", (RES, RES), color)
            d = ImageDraw.Draw(im)
            d.ellipse([RES // 4, RES // 4, RES * 3 // 4, RES * 3 // 4], outline=(20, 20, 20), width=6)
            im.save(os.path.join(gen_dir, f"smoke{i}.png"))
            with open(os.path.join(gen_dir, f"smoke{i}.txt"), "w", encoding="utf-8") as f:
                f.write("a flat colored test square with a circle outline")
        stage("smoke dataset synthesized", n=4, dir=gen_dir)
    except Exception as exc:  # noqa: BLE001
        stage("smoke dataset failed", error=str(exc)[:200])
    return gen_dir


def write_toml(image_dir: str, cache_dir: str) -> str:
    path = os.path.join(WORK, "dataset.toml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""[general]
resolution = [{RES}, {RES}]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true
bucket_no_upscale = false

[[datasets]]
image_directory = "{image_dir}"
cache_directory = "{cache_dir}"
num_repeats = 1
""")
    return path


def main() -> int:
    os.makedirs(CKPT, exist_ok=True)
    report = {"started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "config": {"res": RES, "blocks_to_swap": BLOCKS, "epochs": EPOCHS,
                         "rank": RANK, "lr": LR, "smoke": SMOKE}}

    if not os.path.isdir(REPO):
        r = run(["git", "clone", "--depth", "1",
                 "https://github.com/kohya-ss/musubi-tuner.git", REPO], timeout=900)
        stage("clone", rc=r["rc"])
    # 只装「镜像里没有、musubi 又真的 import」的包。绝对不能碰 torch/transformers：
    # Kaggle 自带 torch 2.11+cu130，升级会连带重装 3 GB 的 CUDA 轮子甚至降级。
    # 注意 transformers 也不用装：Krea 2 的文字编码器走 safetensors 单文件加载。
    r = run([sys.executable, "-m", "pip", "install", "-q", "--no-input",
             # av：image_video_dataset.py 顶层 import（即使纯出图也会走到）
             "av",
             # musubi pyproject 钉死但镜像常缺/版本不合的
             "einops", "toml", "voluptuous", "easydict",
             # Qwen3-VL 文本编码器链路
             "transformers==5.17.0", "sentencepiece", "ftfy",
             # 训练用 8bit 优化器
             "bitsandbytes",
             # block swap / 预缓存
             "accelerate", "tqdm", "rich",
             ], timeout=2400)
    stage("pip", rc=r["rc"])

    paths = {}
    for key, (repo, fn, name, approx) in (("raw", RAW), ("te", TE), ("vae", VAE)):
        dest = os.path.join(CKPT, name)
        try:
            info = download(repo, fn, dest, approx)
            paths[key] = dest
            stage(f"download {key}", **{k: v for k, v in info.items()})
        except Exception as exc:  # noqa: BLE001
            stage(f"download {key} FAILED", error=f"{type(exc).__name__}: {str(exc)[:200]}")
    if len(paths) != 3:
        report["error"] = "weights incomplete"
        json.dump(report, open(os.path.join(OUT, "krea2_lora.json"), "w"), indent=2)
        return 1

    # musubi-tuner 的所有脚本都以 `from musubi_tuner.*` 导入自身，必须把 src 放上 PYTHONPATH
    src_env = dict(os.environ)
    src_env["PYTHONPATH"] = os.path.join(REPO, "src") + (
        os.pathsep + src_env["PYTHONPATH"] if src_env.get("PYTHONPATH") else "")

    image_dir = fetch_dataset()
    cache_dir = os.path.join(WORK, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    toml = write_toml(image_dir, cache_dir)
    imgs = [f for f in os.listdir(image_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    caps = [f for f in os.listdir(image_dir) if f.endswith(".txt")]
    report["dataset"] = {"image_dir": image_dir, "images": len(imgs), "captions": len(caps)}
    stage("dataset ready", images=len(imgs), captions=len(caps))
    if len(caps) < len(imgs):
        report["error"] = "captions missing"
        json.dump(report, open(os.path.join(OUT, "krea2_lora.json"), "w"), indent=2)
        return 1

    # 1) latent 预缓存
    r = run([sys.executable, os.path.join(REPO, "src", "musubi_tuner", "krea2_cache_latents.py"),
             "--dataset_config", toml, "--vae", paths["vae"]], timeout=3600, env=src_env)
    stage("cache latents", rc=r["rc"], seconds=r["seconds"])
    report["cache_latents"] = {"rc": r["rc"], "tail": r["tail"][-1500:]}
    if r["rc"] != 0:
        json.dump(report, open(os.path.join(OUT, "krea2_lora.json"), "w"), indent=2)
        return 1

    # 2) 文本编码器输出预缓存
    r = run([sys.executable, os.path.join(REPO, "src", "musubi_tuner",
                                          "krea2_cache_text_encoder_outputs.py"),
             "--dataset_config", toml, "--text_encoder", paths["te"], "--batch_size", "1"],
            timeout=3600, env=src_env)
    stage("cache TE", rc=r["rc"], seconds=r["seconds"])
    report["cache_te"] = {"rc": r["rc"], "tail": r["tail"][-1500:]}
    if r["rc"] != 0:
        json.dump(report, open(os.path.join(OUT, "krea2_lora.json"), "w"), indent=2)
        return 1

    # 3) 训练
    out_dir = os.path.join(WORK, "lora_out")
    os.makedirs(out_dir, exist_ok=True)
    train_cmd = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16",
        os.path.join(REPO, "src", "musubi_tuner", "krea2_train_network.py"),
        "--dit", paths["raw"], "--vae", paths["vae"], "--dataset_config", toml,
        "--sdpa", "--mixed_precision", "bf16",
        "--timestep_sampling", "shift", "--weighting_scheme", "none",
        "--discrete_flow_shift", "2.5",
        "--optimizer_type", "adamw8bit", "--learning_rate", LR,
        "--gradient_checkpointing", "--gradient_checkpointing_cpu_offload",
        "--max_data_loader_n_workers", "2", "--persistent_data_loader_workers",
        "--network_module", "networks.lora_krea2",
        "--network_dim", str(RANK), "--network_alpha", str(RANK),
        "--max_train_epochs", str(EPOCHS), "--seed", "42",
        "--output_dir", out_dir, "--output_name", f"bubu_lora_r{RANK}_{RES}",
        # T4：block swap 把主块换到 CPU。不要用 --convrot_int8：
        # 它走 Triton kernel，在 T4(sm_75) 上 make_ttgir -> PassManager::run failed。
        "--blocks_to_swap", str(BLOCKS),
        *(["--window_attn_size", str(WINDOW)] if WINDOW > 0 else []),
    ]
    if SMOKE:
        train_cmd += ["--max_train_steps", "2"]
    r = run(train_cmd, timeout=7200, cwd=REPO, env=src_env)
    stage("train", rc=r["rc"], seconds=r["seconds"])
    report["train"] = {"rc": r["rc"], "seconds": r["seconds"], "tail": r["tail"][-3000:]}

    # 4) 收 LoRA 与小日志
    produced = []
    for fn in sorted(os.listdir(out_dir)):
        src = os.path.join(out_dir, fn)
        size = os.path.getsize(src)
        if size <= 2 * 1024 * 1024:
            shutil.copy2(src, os.path.join(OUT, fn))
        produced.append({"file": fn, "bytes": size,
                         "delivered_in_git": size <= 2 * 1024 * 1024})
    report["lora_files"] = produced
    report["stages"] = STAGES
    report["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(OUT, "krea2_lora.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return 0 if report.get("train", {}).get("rc") == 0 else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise
