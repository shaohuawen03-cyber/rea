#!/usr/bin/env python3
"""Krea 2 首次部署 + 生图（Kaggle T4 x2，16 GB/卡）。

按 musubi-tuner 官方 docs/krea2.md 的推荐路径：
  TRAIN on RAW  ->  RUN on Turbo

本任务只做「部署成功」这一步：
  1. 装 musubi-tuner（git clone，含 krea2 支持）+ 依赖；
  2. 下 Turbo bf16 DiT + Qwen3-VL-4B 文本编码器 + Qwen-Image VAE 到 /tmp（2.5 TB 可用，
     /kaggle/working 只有 20 GB，放不下 26 GB 权重）；
  3. 用 --fp8_scaled + --blocks_to_swap 把 12.9B DiT 塞进 16 GB 卡；
  4. 生成图片，写 JPEG（体积可控，能随 git 回传）+ manifest JSON；
  5. 逐阶段记录耗时与 VRAM 峰值，便于判断后面 LoRA 训练的现实成本。

所有模型文件与仓库都用公开镜像：
  Comfy-Org/Krea-2             （非 gated，与 krea/Krea-2-* 字节数一致）
  Comfy-Org/Qwen3-VL           （qwen3vl_4b_bf16.safetensors）
  Comfy-Org/Qwen-Image_ComfyUI （qwen_image_vae.safetensors）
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

WORK = "/tmp/krea2"
CKPT = os.path.join(WORK, "models")
REPO = os.path.join(WORK, "musubi-tuner")
OUT = "/kaggle/working"

FILES = {
    # key: (repo, filename, local name, approx bytes)
    "dit_turbo": ("Comfy-Org/Krea-2", "diffusion_models/krea2_turbo_bf16.safetensors",
                  "krea2_turbo_bf16.safetensors", 26_283_332_608),
    "text_encoder": ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_4b_bf16.safetensors",
                     "qwen3vl_4b_bf16.safetensors", 8_875_719_384),
    "vae": ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors",
            "qwen_image_vae.safetensors", 253_806_246),
}

# T4 只有 15 GB 可用，12.9B DiT 必须 fp8 + 把大部分 block 换到 CPU
BLOCKS_TO_SWAP = int(os.environ.get("K2_BLOCKS_TO_SWAP", "26"))
WIDTH = int(os.environ.get("K2_WIDTH", "768"))
HEIGHT = int(os.environ.get("K2_HEIGHT", "768"))
STEPS = int(os.environ.get("K2_STEPS", "8"))
# T4 只有 14.56 GiB 可用；VAE 在 1024x1024 解码需要 5.06 GiB 连续显存，实测 OOM。
# 768x768 的 latent 小约 44%，加上 block swap=26 + 窗口化注意力才放得下。
BLOCK_SWAP_RING = os.environ.get("K2_RING", "")

PROMPTS = [
    "a red fox sitting in fresh snow, golden hour, photorealistic, shallow depth of field",
    "an ancient moss-covered stone temple in a bamboo forest, morning mist, cinematic lighting",
]

STAGES: list[dict] = []


def stage(name: str, **extra) -> None:
    rec = {"stage": name, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
    STAGES.append(rec)
    print(f"[stage] {name} {json.dumps(extra, ensure_ascii=False)}", flush=True)


def run(cmd, timeout=3600, cwd=None, env=None):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    return {
        "cmd": " ".join(cmd) if isinstance(cmd, list) else cmd,
        "rc": p.returncode,
        "seconds": round(time.time() - t0, 1),
        "tail": ((p.stdout or "")[-2500:] + (p.stderr or "")[-2500:]).strip(),
    }


def download(repo: str, filename: str, dest: str, approx: int) -> dict:
    """带断点续传的直连下载（HF resolve 支持 Range）。"""
    if os.path.exists(dest) and os.path.getsize(dest) == approx:
        return {"skipped": True, "bytes": approx, "seconds": 0}
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    t0 = time.time()
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    headers = {"User-Agent": "arena-krea2"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    got = have
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if have else "wb") as f:
        while True:
            buf = r.read(8 << 20)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
            if got % (2 << 30) < (8 << 20):  # 约每 2 GiB 打一行进度
                print(f"  {os.path.basename(dest)}: {got/2**30:.1f} GiB", flush=True)
    dt = max(time.time() - t0, 1e-6)
    return {"skipped": False, "bytes": got, "gib": round(got / 2**30, 2),
            "seconds": round(dt, 2), "mib_per_s": round(got / 2**20 / dt, 1)}


def gpu_mem() -> dict:
    try:
        import torch
        return {"allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:120]}


def main() -> int:
    os.makedirs(CKPT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    report: dict = {"started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "config": {"blocks_to_swap": BLOCKS_TO_SWAP, "width": WIDTH,
                               "height": HEIGHT, "steps": STEPS}}

    # ---------- 1) 代码与依赖 ----------
    if not os.path.isdir(REPO):
        r = run(["git", "clone", "--depth", "1",
                 "https://github.com/kohya-ss/musubi-tuner.git", REPO], timeout=900)
        stage("clone musubi-tuner", **{k: r[k] for k in ("rc", "seconds")})
        if r["rc"] != 0:
            report["error"] = r["tail"]
            raise SystemExit(json.dumps(report)[:2000])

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
    stage("pip deps", rc=r["rc"], seconds=r["seconds"])
    if r["rc"] != 0:
        report["pip_tail"] = r["tail"]  # 继续跑：缺包会在下一步暴露

    # ---------- 2) 权重 ----------
    sizes = {}
    for key, (repo, fn, dest_name, approx) in FILES.items():
        dest = os.path.join(CKPT, dest_name)
        try:
            info = download(repo, fn, dest, approx)
            sizes[key] = {"path": dest, **info}
            stage(f"download {key}", **{k: v for k, v in info.items() if k != "path"})
        except Exception as exc:  # noqa: BLE001
            sizes[key] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            stage(f"download {key} FAILED", error=sizes[key]["error"])
    report["downloads"] = sizes

    dit = sizes.get("dit_turbo", {}).get("path", "")
    te = sizes.get("text_encoder", {}).get("path", "")
    vae = sizes.get("vae", {}).get("path", "")
    if not all(os.path.exists(p) for p in (dit, te, vae) if p):
        report["error"] = "weights incomplete"
        with open(os.path.join(OUT, "krea2_deploy.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return 1

    # ---------- 3) 生成 ----------
    # musubi-tuner 的脚本以 `from musubi_tuner.* import ...` 导入自身，必须以仓库 src
    # 为根运行；否则就是 ModuleNotFoundError: No module named 'musubi_tuner'
    gen_env = dict(os.environ)
    # 碎片化会让"还差 200 MiB"变成硬 OOM；可扩展段把 VAE 的 5 GiB 请求拆开也要能过
    gen_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    gen_env["PYTHONPATH"] = os.path.join(REPO, "src") + (
        os.pathsep + gen_env["PYTHONPATH"] if gen_env.get("PYTHONPATH") else "")
    gen_script = os.path.join(REPO, "src", "musubi_tuner", "krea2_generate_image.py")
    save_dir = os.path.join(WORK, "out")
    os.makedirs(save_dir, exist_ok=True)
    results = []
    for i, prompt in enumerate(PROMPTS):
        cmd = [sys.executable, gen_script, prompt,
               "--dit", dit, "--vae", vae, "--text_encoder", te,
               "--steps", str(STEPS), "--guidance_scale", "1", "--mu", "1.15",
               "--width", str(WIDTH), "--height", str(HEIGHT),
               "--attn_mode", "torch", "--seed", str(1000 + i),
               "--save_path", save_dir,
               # T4 关键三件套：fp8 量化 + block swap + 文本编码器留在 CPU
               "--fp8_scaled", "--blocks_to_swap", str(BLOCKS_TO_SWAP),
               "--text_encoder_cpu",
               "--use_pinned_memory_for_block_swap", "--block_swap_h2d_only",
               # 显存吃紧时环形缓冲取 1（最小占用）；2 才是传输/计算重叠的高速模式
               "--block_swap_ring_size", (BLOCK_SWAP_RING or "2")]
        r = run(cmd, timeout=5400, cwd=REPO, env=gen_env)
        stage(f"generate {i}", rc=r["rc"], seconds=r["seconds"], **gpu_mem())
        results.append({"prompt": prompt, "rc": r["rc"], "seconds": r["seconds"], "tail": r["tail"][-1800:]})
        report["generation"] = results

    # ---------- 4) 产物：转 JPEG（体积可控，能随 git 回传） ----------
    made = []
    try:
        from PIL import Image
        for fn in sorted(os.listdir(save_dir)):
            if not fn.lower().endswith(".png"):
                continue
            src = os.path.join(save_dir, fn)
            dst = os.path.join(OUT, fn.replace(".png", ".jpg"))
            with Image.open(src) as im:
                im.convert("RGB").save(dst, "JPEG", quality=92, optimize=True)
            made.append({"file": os.path.basename(dst),
                         "bytes": os.path.getsize(dst),
                         "size": list(Image.open(dst).size)})
    except Exception as exc:  # noqa: BLE001
        made.append({"error": f"{type(exc).__name__}: {exc}"})
    report["images"] = made
    report["stages"] = STAGES
    report["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with open(os.path.join(OUT, "krea2_deploy.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"images": made, "generation": [
        {k: v[k] for k in ("rc", "seconds")} for v in results]}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise
