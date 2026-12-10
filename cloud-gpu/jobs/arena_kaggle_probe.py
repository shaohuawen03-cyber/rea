#!/usr/bin/env python3
"""Arena × Kaggle GPU 能力探针（凭据体检 + 硬件体检）。

用途：在真正派发训练任务之前，一次性确认「这条 Kaggle 凭据 + 这台 GPU 内核」可用。
它只做工程验证，不产生任何科学结论。

检查项：
  1. 身份：本内核确实由哪条 Kaggle 凭据推出（只打印 token 指纹前 6 位十六进制，不打印 token）；
  2. 硬件：nvidia-smi、CUDA 可见设备数、torch/CUDA 版本、显存；
  3. 算子：fp32/fp16 matmul 吞吐 + 正确性；
  4. 生态：Kaggle 预装包清单（torch / sklearn / pandas / transformers / Bio / esm）；
  5. 模型：pip install fair-esm --no-deps 后加载 esm2_t12_35M_UR50D 做前向（ESM-2 权重联网下载）；
  6. 时间：内核可用墙钟（Kaggle 免费档单会话上限 12h）；
  7. 结果：JSON 写到 /kaggle/working/arena_kaggle_probe.json，由中继取回。
     若环境里有 DRIVE_UPLOAD_URI，再 PUT 一份到预授权的 Drive resumable 会话。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import urllib.request

PROBE_LABEL = os.environ.get("ARENA_PROBE_LABEL", "unspecified")
OUT_DIR = os.environ.get("ARENA_PROBE_OUT", "/kaggle/working")

PEPTIDES = {
    "magainin-2": "GIGKFLHSAKKFGKAFVGEIMNS",
    "melittin": "GIGAVLKVLTTGLPALISWIKRKRQQ",
    "LL-37": "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
    "defensin-HNP1": "ACYCRIPACIAGERRYGTCIYQGRLWAFCC",
    "cecropin-A": "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
    "temporin-1a": "FLPLIGRVLSGIL",
    "protegrin-1": "RGGRLCYCRRRFCVCVGR",
    "indolicidin": "ILPWKWPWWPWRR",
}

PIP_CANDIDATES = ["fair-esm", "scikit-learn", "pandas", "numpy", "biopython", "transformers"]


def run(cmd: list[str], timeout: int = 120) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return ((p.stdout or "") + (("" if not p.stderr else "\n[stderr] " + p.stderr))).strip()
    except Exception as exc:  # noqa: BLE001
        return f"[failed: {type(exc).__name__}: {exc}]"


def upload(session_uri: str, payload: bytes, mime: str = "application/json") -> dict:
    total = len(payload)
    req = urllib.request.Request(
        session_uri,
        data=payload,
        method="PUT",
        headers={
            "Content-Type": mime,
            "Content-Length": str(total),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
            "X-Goog-Upload-Protocol": "resumable",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = resp.read().decode("utf-8", "replace")
        return {"status": resp.status, "upload_status": resp.headers.get("X-Goog-Upload-Status"), "body": body[:200]}


def token_fingerprint() -> dict:
    """只报告「有没有凭据」和不可逆指纹，绝不打印凭据本身。"""
    info: dict = {"access_token_file": False, "kaggle_json": False, "fingerprint": None}
    tok = os.path.expanduser("~/.kaggle/access_token")
    if os.path.exists(tok):
        raw = open(tok, encoding="utf-8", errors="replace").read().strip()
        info["access_token_file"] = True
        if raw:
            info["fingerprint"] = hashlib.sha256(raw.encode()).hexdigest()[:6]
            info["token_prefix_kind"] = raw.split("_")[0] + "_" if "_" in raw else "opaque"
    if os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json")):
        info["kaggle_json"] = True
    return info


def main() -> int:
    started = time.time()
    report: dict = {
        "probe_label": PROBE_LABEL,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cwd": os.getcwd(),
        "checks": {},
    }
    checks = report["checks"]

    checks["identity"] = token_fingerprint()
    checks["nvidia_smi"] = run(["nvidia-smi"], timeout=60)
    checks["nvidia_smi_query"] = run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
         "--format=csv,noheader"], timeout=60
    )

    # --- torch / CUDA -------------------------------------------------------
    try:
        import torch

        info = {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
            "devices": [],
            "matmul": {},
        }
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["devices"].append(
                {"index": i, "name": props.name, "total_mem_gib": round(props.total_memory / 2**30, 2),
                 "capability": f"{props.major}.{props.minor}"}
            )
        if torch.cuda.is_available():
            for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
                a = torch.randn(4096, 4096, device="cuda", dtype=dtype)
                b = torch.randn(4096, 4096, device="cuda", dtype=dtype)
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(5):
                    c = a @ b
                torch.cuda.synchronize()
                dt = (time.time() - t0) / 5
                info["matmul"][dtype_name] = {
                    "seconds_per_4096_cube": round(dt, 4),
                    "tflops": round(2 * 4096**3 / dt / 1e12, 2),
                    "finite": bool(torch.isfinite(c).all().item()),
                }
                del a, b, c
                torch.cuda.empty_cache()
        checks["torch"] = info
    except Exception as exc:  # noqa: BLE001
        checks["torch"] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1500:]}

    # --- 预装包 -------------------------------------------------------------
    checks["packages"] = run(
        [sys.executable, "-m", "pip", "list", "--format=freeze"], timeout=180
    ).splitlines()

    # --- ESM-2 前向 ---------------------------------------------------------
    esm_report: dict = {}
    try:
        inst = run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "--no-deps", "fair-esm"],
                   timeout=600)
        esm_report["pip"] = inst[-600:] or "ok"
        import esm  # noqa: PLC0415
        import torch  # noqa: PLC0415

        esm_report["version"] = getattr(esm, "__version__", "unknown")
        loader = getattr(esm.pretrained, "esm2_t12_35M_UR50D")
        model, alphabet = loader()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        bc = alphabet.get_batch_converter()
        data = [(k, v) for k, v in PEPTIDES.items()]
        _, _, tokens = bc(data)
        tokens = tokens.to(device)
        with torch.no_grad():
            t0 = time.time()
            out = model(tokens, repr_layers=[12], return_contacts=False)
            torch.cuda.synchronize() if device == "cuda" else None
            dt = time.time() - t0
        reps = out["representations"][12]
        lengths = (tokens != alphabet.padding_idx).sum(dim=1)
        pooled = torch.stack([reps[i, 1:int(lengths[i]) - 1].mean(0) for i in range(len(data))])
        esm_report.update(
            {
                "device": device,
                "sequences": len(data),
                "tokens_shape": list(tokens.shape),
                "embedding_dim": int(pooled.shape[-1]),
                "forward_seconds": round(dt, 4),
                "all_finite": bool(torch.isfinite(pooled).all().item()),
                "mean_pairwise_cos": round(
                    float(
                        torch.nn.functional.cosine_similarity(
                            pooled.unsqueeze(1), pooled.unsqueeze(0), dim=-1
                        ).mean()
                    ),
                    4,
                ),
            }
        )
    except Exception as exc:  # noqa: BLE001
        esm_report["error"] = f"{type(exc).__name__}: {exc}"
        esm_report["traceback"] = traceback.format_exc()[-1500:]
    checks["esm2"] = esm_report

    checks["disk"] = run(["df", "-h", "/kaggle/working"], timeout=30)
    checks["wall_clock"] = {
        "elapsed_seconds": round(time.time() - started, 2),
        "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # --- 判定 ---------------------------------------------------------------
    verdict = {
        "gpu_visible": checks.get("nvidia_smi_query", "").count("\n") >= 0
        and "failed" not in checks.get("nvidia_smi_query", "failed"),
        "cuda_ok": bool(checks.get("torch", {}).get("cuda_available")),
        "matmul_ok": all(v.get("finite") for v in checks.get("torch", {}).get("matmul", {}).values())
        if checks.get("torch", {}).get("matmul") else False,
        "esm2_ok": "error" not in checks["esm2"],
    }
    verdict["all_green"] = all(verdict.values())
    report["verdict"] = verdict

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "arena_kaggle_probe.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(json.dumps({"verdict": verdict, "esm2": {k: v for k, v in checks["esm2"].items() if k != "traceback"},
                      "torch": {k: v for k, v in checks.get("torch", {}).items() if k != "packages"}},
                     ensure_ascii=False, indent=2)[:3000], flush=True)
    print(f"[probe] wrote {out_path}", flush=True)

    uri = os.environ.get("DRIVE_UPLOAD_URI", "").strip()
    if uri:
        try:
            with open(out_path, "rb") as f:
                res = upload(uri, f.read())
            print(f"[probe] drive upload: {res}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[probe] drive upload failed: {type(exc).__name__}: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
