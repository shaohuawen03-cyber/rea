#!/usr/bin/env python3
"""测量单张出图的时间构成：权重加载 / 去噪 / VAE 解码 各占多少。

为什么需要它：批处理后单张 564 s，但没人知道这 564 s 花在哪。
如果 VAE 解码占大头，调 tile 才有意义；如果去噪占大头，动 tile 就是白费。

做法：不改上游代码，只在导入后给 `AutoencoderKLQwenImage.decode` 打时间戳钩子，
顺带给它装 tiling 补丁（和主流程一致，否则 848x1264 会 OOM）。

用法（Kaggle 内核里）：
    K2_PROBE_TILE=384 python3 krea2_timing_probe.py
    K2_PROBE_TILE=512 python3 krea2_timing_probe.py   # 对比更大 tile
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback

REPO = "/tmp/krea2/musubi-tuner"
OUT = "/kaggle/working"
CKPT = "/krea2/models"

TILE = int(os.environ.get("K2_PROBE_TILE", "384"))
OVERLAP = float(os.environ.get("K2_PROBE_OVERLAP", "0.25"))
WIDTH = int(os.environ.get("K2_PROBE_W", "848"))
HEIGHT = int(os.environ.get("K2_PROBE_H", "1264"))
STEPS = int(os.environ.get("K2_PROBE_STEPS", "8"))
BLOCKS = int(os.environ.get("K2_BLOCKS_TO_SWAP", "26"))

# 与 v4 场景同款提示词，保证耗时可比
PROMPT = (
    "a chubby pure white panda character with dark brown round ears, small black dot eyes, "
    "pink cheek blush, open smiling mouth with tiny pink tongue, short stubby arms and legs "
    "holding a warm croissant with both stubby arms and blowing on it, a chubby milk-brown "
    "bear character with round brown ears, small black dot eyes, yellow cheek blush, open "
    "smiling mouth with tiny pink tongue, short stubby arms and legs standing on tiptoe, "
    "cozy little bakery at morning: foreground a wicker basket brimming with round golden "
    "bread rolls, middle ground a wooden counter with stacked jars of jam, background shelves "
    "of baguettes fading into a warm haze, tall window on the left pouring in slanted golden "
    "morning sunlight, flat vector illustration, cute chibi kawaii style, thick dark brown "
    "outlines, macaron pastel palette, soft flat colors, no gradients, no shading, clean "
    "lineart, children's picture book illustration, rich detailed background, clear depth "
    "layers, filled composition, no text, no letters, no words"
)

FILES = {
    # 路径必须与主流程一致：DiT 在 diffusion_models/ 下，没有 split_files/ 前缀（那是 VAE 的）
    "dit": ("Comfy-Org/Krea-2", "diffusion_models/krea2_turbo_bf16.safetensors",
            "krea2_turbo_bf16.safetensors", 26_283_332_608),
    "vae": ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors",
            "qwen_image_vae.safetensors", 200 * 2**20),
    "te": ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_4b_bf16.safetensors",
           "qwen3vl_4b_bf16.safetensors", 8 * 2**30),
}


def stage(name, **kw):
    print("[stage] %s %s" % (name, json.dumps(kw, ensure_ascii=False)), flush=True)


def download(repo, filename, dest):
    import urllib.request
    if os.path.exists(dest) and os.path.getsize(dest) > 100 * 2**20:
        return {"skipped": True, "bytes": os.path.getsize(dest)}
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = "https://huggingface.co/%s/resolve/main/%s" % (repo, filename)
    req = urllib.request.Request(url, headers={"User-Agent": "arena-krea2"})
    got = 0
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        while True:
            buf = r.read(8 << 20)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
    return {"bytes": got, "gib": round(got / 2**30, 2)}


def main() -> int:
    rec = {"tile": TILE, "overlap": OVERLAP, "size": [WIDTH, HEIGHT],
           "steps": STEPS, "blocks_to_swap": BLOCKS}
    t_all = time.time()

    # ---- 环境准备 ----
    if not os.path.isdir(REPO):
        r = subprocess.run(["git", "clone", "--depth", "1",
                            "https://github.com/kohya-ss/musubi-tuner.git", REPO],
                           capture_output=True, text=True, timeout=900)
        stage("clone", rc=r.returncode)
    # 依赖清单必须与 krea2_replica.py 一致：musubi_tuner.dataset.image_video_dataset
    # 顶层 import av，少了它 qwen_image_utils 直接 ModuleNotFoundError。
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input",
                        "av", "einops", "toml", "voluptuous", "easydict",
                        "transformers==5.17.0", "sentencepiece", "ftfy",
                        "accelerate", "tqdm", "rich", "safetensors", "protobuf"],
                       capture_output=True, text=True, timeout=2400)
    stage("pip", rc=r.returncode)

    # ---- 权重 ----
    paths = {}
    for key, (repo, fn, name, _approx) in FILES.items():
        dest = os.path.join(CKPT, name)
        try:
            info = download(repo, fn, dest)
            paths[key] = dest
            stage("download %s" % key, **info)
        except Exception as exc:  # noqa: BLE001
            stage("download %s FAILED" % key, error=str(exc)[:200])
            rec.setdefault("download_errors", {})[key] = str(exc)[:200]
    if len(paths) != 3:
        rec["error"] = "weights incomplete"
        json.dump(rec, open(os.path.join(OUT, "timing_probe.json"), "w"), indent=2)
        return 1

    sys.path.insert(0, os.path.join(REPO, "src"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    # BlockSwapConfig 必须在模块级 import：函数内 from ... import 会让它变成局部名，
    # 后面 if BLOCKS>0 分支里引用会 UnboundLocalError。
    from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig
    import musubi_tuner.qwen_image.qwen_image_autoencoder_kl as kl
    from musubi_tuner.krea2 import krea2_utils
    from musubi_tuner.qwen_image import qwen_image_utils
    from musubi_tuner import krea2_generate_image as gen
    import argparse

    # ---- VAE 分块补丁 + 解码计时钩子 ----
    _orig_decode = kl.AutoencoderKLQwenImage.decode
    decode_marks: list[float] = []

    def _decode(self, *a, **kw):
        try:
            self.use_tiling = True
            self.tile_sample_min_height = TILE
            self.tile_sample_min_width = TILE
            stride = int(TILE * (1.0 - OVERLAP))
            self.tile_sample_stride_height = stride
            self.tile_sample_stride_width = stride
        except Exception:
            pass
        t0 = time.time()
        out = _orig_decode(self, *a, **kw)
        decode_marks.append(round(time.time() - t0, 1))
        return out

    kl.AutoencoderKLQwenImage.decode = _decode
    stage("PATCHED_TILING", tile=TILE, overlap=OVERLAP,
          stride=int(TILE * (1.0 - OVERLAP)))

    # ---- 加载（分项计时）----
    t0 = time.time()
    encoder = krea2_utils.load_krea2_text_encoder(paths["te"], dtype=torch.bfloat16)
    rec["load_te_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    ae = qwen_image_utils.load_vae(paths["vae"], input_channels=3,
                                   device="cpu", disable_mmap=True)
    rec["load_vae_s"] = round(time.time() - t0, 1)

    # LoRA 必须在**加载时**合并：fp8 量化后的权重没法事后 merge
    lora_sd = None
    lora_path = os.environ.get("K2_LORA_LOCAL", "").strip()
    if lora_path and os.path.exists(lora_path):
        from safetensors.torch import load_file
        lora_sd = [load_file(lora_path)]
        stage("lora_loaded", path=lora_path, bytes=os.path.getsize(lora_path))

    t0 = time.time()
    # 注意：load_krea2_dit 没有 blocks_to_swap 参数，block swap 在其后用
    # enable_block_swap 配置，这里为省事只测"无 swap"与主流程的差异由外部看
    dit = krea2_utils.load_krea2_dit(
        paths["dit"], device="cuda", dtype=torch.bfloat16,
        fp8_scaled=True, attn_mode="torch",
        lora_weights=lora_sd, lora_multipliers=[1.0] if lora_sd else None,
    )
    rec["load_dit_s"] = round(time.time() - t0, 1)
    rec["lora_merged"] = bool(lora_sd)

    # block swap 必须手动开：load_krea2_dit 只负责建模型，不搬块。
    # 不搬的话 26 GiB 模型压进 14.6 GiB 的 T4，第一次 forward 就 OOM。
    # 顺序也照抄上游：先冻结，再 enable（offloader 构造时断言权重 requires_grad=False），
    # 最后 switch_block_swap_for_inference()。
    t0 = time.time()
    dit.eval().requires_grad_(False)
    if BLOCKS > 0:
        swap_config = BlockSwapConfig(torch.device("cuda"), supports_backward=False)
        dit.enable_block_swap(BLOCKS, swap_config)
        dit.move_to_device_except_swap_blocks("cuda")
        dit.switch_block_swap_for_inference()
    else:
        dit.to("cuda")
    rec["block_swap_s"] = round(time.time() - t0, 1)
    rec["blocks_swapped"] = BLOCKS
    stage("swap_ready", block_swap_s=rec["block_swap_s"], gpu_alloc_gib=round(
        __import__("torch").cuda.memory_allocated() / 2**30, 2))
    stage("loaded", load_te_s=rec["load_te_s"], load_vae_s=rec["load_vae_s"],
          load_dit_s=rec["load_dit_s"])

    # ---- 生成（去噪 + 解码）----
    save_path = os.path.join(OUT, "probe_out")
    args = argparse.Namespace(
        prompt=PROMPT, negative_prompt=None, num_images=1, seed=777,
        width=WIDTH, height=HEIGHT, steps=STEPS, guidance_scale=1.0, mu=1.15,
        y1=0.5, y2=1.15,
        blocks_to_swap=BLOCKS, save_path=save_path, device="cuda",
    )
    t0 = time.time()
    gen.generate(args, dit, ae, encoder, "cuda", torch.bfloat16, "cpu")
    rec["generate_total_s"] = round(time.time() - t0, 1)

    rec["decode_calls_s"] = decode_marks
    rec["decode_total_s"] = round(sum(decode_marks), 1)
    if rec["generate_total_s"] > 0:
        rec["decode_pct"] = round(100.0 * rec["decode_total_s"] / rec["generate_total_s"], 1)
        rec["denoise_s"] = round(rec["generate_total_s"] - rec["decode_total_s"], 1)

    # 产物尺寸，确认没退化成小图
    pngs = []
    if os.path.isdir(save_path):
        pngs = [f for f in os.listdir(save_path) if f.endswith(".png")]
    if pngs:
        try:
            from PIL import Image
            with Image.open(os.path.join(save_path, sorted(pngs)[-1])) as im:
                rec["out_size"] = list(im.size)
                rec["out_file"] = sorted(pngs)[-1]
        except Exception:
            pass

    rec["wall_total_s"] = round(time.time() - t_all, 1)
    json.dump(rec, open(os.path.join(OUT, "timing_probe.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    stage("RESULT", decode_pct=rec.get("decode_pct"), decode_s=rec["decode_total_s"],
          denoise_s=rec.get("denoise_s"), out_size=rec.get("out_size"))
    print(json.dumps(rec, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
