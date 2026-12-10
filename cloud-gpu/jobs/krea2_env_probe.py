#!/usr/bin/env python3
"""Krea 2 部署可行性探测（Kaggle T4 x2）。

在真正下载 20+ GB 权重之前，先把「这台机器到底装不装得下」量清楚：

  1. 全部挂载点与可用空间（/kaggle/working 只有 20 GB，权重放不下就得换目录）；
  2. 内存 / CPU / 显卡（blocks_to_swap 靠 CPU RAM 扛冻结权重，29 GB 是硬顶）；
  3. Hugging Face 可达性 + 四个必需文件的**真实字节数**（HEAD，不落盘）；
  4. 实测下载吞吐（测 64 MB 就够，别拿 20 GB 去试）；
  5. bf16 / fp8 / int8 在本机是否可用（T4 是 compute 7.5，没有 fp8 硬件）；
  6. triton 是否可装（musubi 的 convrot_int8 融合内核靠它）。

输出 /kaggle/working/krea2_env_probe.json，由中继取回。
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request

OUT = "/kaggle/working/krea2_env_probe.json"

# musubi-tuner docs/krea2.md 列出的四个必需文件
HF_FILES = {
    "dit_raw": ("krea/Krea-2-Raw", "raw.safetensors"),
    "dit_turbo": ("krea/Krea-2-Turbo", "turbo.safetensors"),
    "vae_qwen_image": ("Comfy-Org/Qwen-Image-Edit_ComfyUI", "split_files/vae/qwen_image_vae.safetensors"),
    "text_encoder_qwen3vl_4b": ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_4b_bf16.safetensors"),
}


def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return ((p.stdout or "") + (("" if not p.stderr else "\n[stderr] " + p.stderr))).strip()
    except Exception as exc:  # noqa: BLE001
        return f"[failed: {type(exc).__name__}: {exc}]"


def head_size(repo: str, filename: str) -> dict:
    """HEAD 一个 HF 文件：拿 Content-Length 与是否可见（不下载内容）。"""
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "arena-krea2-probe"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            n = int(r.headers.get("Content-Length") or 0)
            return {"ok": True, "bytes": n, "gib": round(n / 2**30, 2), "final_url_host": r.url.split("/")[2]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def throughput(repo: str, filename: str, chunk_bytes: int = 64 * 2**20) -> dict:
    """只读前 64 MiB，量真实吞吐；不写盘。"""
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "arena-krea2-probe", "Range": f"bytes=0-{chunk_bytes-1}"})
    try:
        t0 = time.time()
        got = 0
        with urllib.request.urlopen(req, timeout=120) as r:
            while got < chunk_bytes:
                buf = r.read(1 << 20)
                if not buf:
                    break
                got += len(buf)
        dt = max(time.time() - t0, 1e-6)
        return {"ok": True, "mib": round(got / 2**20, 1), "seconds": round(dt, 2),
                "mib_per_s": round(got / 2**20 / dt, 1)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def main() -> int:
    report: dict = {
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }

    # 1) 磁盘：把每个挂载点都列出来，权重放哪由数据决定
    mounts = []
    for line in run(["df", "-h"]).splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 6 and parts[5].startswith("/"):
            mounts.append({"mount": parts[5], "size": parts[1], "avail": parts[3], "use": parts[4]})
    report["mounts"] = mounts
    # 可写目录的实测剩余空间（df 的 avail 对 overlay 会骗人）
    writable = {}
    for d in ("/kaggle/working", "/tmp", "/root", "/home"):
        try:
            os.makedirs(d, exist_ok=True)
            st = os.statvfs(d)
            writable[d] = {"free_gib": round(st.f_bavail * st.f_frsize / 2**30, 2),
                           "total_gib": round(st.f_blocks * st.f_frsize / 2**30, 2)}
        except Exception as exc:  # noqa: BLE001
            writable[d] = {"error": str(exc)[:120]}
    report["writable_dirs"] = writable

    # 2) 内存 / CPU
    report["meminfo"] = run(["sh", "-c", "head -3 /proc/meminfo"])
    report["cpu_count"] = os.cpu_count()
    report["nvidia_smi"] = run(["nvidia-smi", "--query-gpu=index,name,memory.total",
                                "--format=csv,noheader"])

    # 3) HF 可达性 + 真实文件大小
    sizes = {}
    for key, (repo, fn) in HF_FILES.items():
        sizes[key] = {"repo": repo, "file": fn, **head_size(repo, fn)}
    report["hf_files"] = sizes
    total = sum(v.get("bytes", 0) for v in sizes.values())
    report["hf_total_gib"] = round(total / 2**30, 2)

    # 4) 吞吐（只测最小那个文件，通常是 VAE）
    smallest = min(
        (v for v in sizes.values() if v.get("ok")),
        key=lambda v: v["bytes"], default=None)
    report["throughput"] = (
        throughput(smallest["repo"], smallest["file"]) if smallest else {"ok": False, "error": "no reachable file"}
    )

    # 5) 精度能力：T4 = compute 7.5，没有 fp8 硬件，只有 int8/tf32
    try:
        import torch
        cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
        report["precision"] = {
            "torch": torch.__version__,
            "capability": f"{cap[0]}.{cap[1]}",
            "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else None,
            "fp8_hardware": cap[0] >= 8 and cap[1] >= 9,  # sm_89/sm_90 才有 fp8 单元
            "note": "T4 无 fp8 硬件；musubi 的 --fp8_* 在 T4 上只是存储/反量化，速度不会变快",
        }
    except Exception as exc:  # noqa: BLE001
        report["precision"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 6) triton（convrot_int8 的融合内核依赖）
    triton_probe = run(
        [sys.executable, "-c",
         "import triton, torch; print('triton', triton.__version__, 'torch', torch.__version__)"],
        timeout=120)
    report["triton"] = triton_probe

    # 结论：装得下吗？
    working_free = writable.get("/kaggle/working", {}).get("free_gib", 0)
    tmp_free = writable.get("/tmp", {}).get("free_gib", 0)
    best = max(working_free, tmp_free)
    report["verdict"] = {
        "biggest_writable_gib": best,
        "weights_gib": report["hf_total_gib"],
        "weights_fit_on_disk": bool(report["hf_total_gib"] and best > report["hf_total_gib"] * 1.15),
        "dit_raw_alone_gib": sizes.get("dit_raw", {}).get("gib"),
        # 训练要 RAW(bf16) 在 CPU 侧做 block swap，29 GB RAM 是硬顶
        "ram_gib": 29.0,
        "note": "T4 16GB：推理需要 --fp8_scaled/--blocks_to_swap；训练 12.9B LoRA 极慢，先看 probe 数据再决定",
    }

    report["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("writable_dirs", "hf_files", "hf_total_gib",
                                            "throughput", "precision", "triton", "verdict")},
                     ensure_ascii=False, indent=2)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise
