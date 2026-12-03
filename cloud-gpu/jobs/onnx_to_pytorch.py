#!/usr/bin/env python3
"""把 Real-ESRGAN 的 ONNX 模型还原成 PyTorch state_dict（离线验证 / 无外网环境用）。

为什么需要它：官方 `.pth` 只在 GitHub Release 资产里（`release-assets.githubusercontent.com`），
部分沙箱访问不到；但 `net2cn/Real-ESRGAN_GUI`（MIT）把同一批权重的 ONNX 版本提交进了 git 树，
可以用 GitHub API 的 blob 接口取到。这个脚本把 ONNX 里的 initializer 按计算图顺序填回
`upscale_4k_tpu.py` 里的网络，并用 onnxruntime 做数值比对，证明还原出来的权重和原模型等价。

注意：TPU / Colab / Kaggle 上网正常，直接用 `upscale_4k_tpu.py` 下载官方 `.pth` 即可，不需要本脚本。

用法：
    python onnx_to_pytorch.py --onnx realesrgan-x4plus_anime_6B.onnx --model anime6b --out anime6b.pth --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import upscale_4k_tpu as up  # noqa: E402


def convert(onnx_path: Path, model_name: str) -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    graph = onnx.load(str(onnx_path)).graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    model = up.build_model(model_name)
    ref = model.state_dict()
    sd: dict[str, torch.Tensor] = {}

    def put(key: str, arr: np.ndarray) -> None:
        if key not in ref:
            raise KeyError(f"{key} is not a parameter of {model_name}")
        if tuple(arr.shape) != tuple(ref[key].shape):
            raise ValueError(f"{key}: shape {tuple(arr.shape)} != expected {tuple(ref[key].shape)}")
        sd[key] = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))

    # 1) 名字本来就对得上的（SRVGGNetCompact 导出时保留了 body.N.weight / body.N.bias）
    for name, arr in init.items():
        if name in ref:
            put(name, arr)

    # 2) Conv：按计算图顺序 ↔ named_modules() 的注册顺序（两者都是前向执行顺序）
    convs = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Conv2d)]
    onnx_convs = [n for n in graph.node if n.op_type == "Conv"]
    if len(convs) != len(onnx_convs):
        raise ValueError(f"Conv count mismatch: pytorch {len(convs)} vs onnx {len(onnx_convs)}")
    for (name, _mod), node in zip(convs, onnx_convs):
        if node.input[1] in sd or (node.input[1] + ".weight") in sd:
            continue
        put(name + ".weight", init[node.input[1]])
        if len(node.input) > 2:
            put(name + ".bias", init[node.input[2]])

    # 3) PReLU：斜率在 ONNX 里是 (C,1,1)，PyTorch 是 (C,)
    prelus = [n for n, m in model.named_modules() if isinstance(m, torch.nn.PReLU)]
    onnx_prelus = [n for n in graph.node if n.op_type == "PRelu"]
    if len(prelus) != len(onnx_prelus):
        raise ValueError(f"PRelu count mismatch: pytorch {len(prelus)} vs onnx {len(onnx_prelus)}")
    for name, node in zip(prelus, onnx_prelus):
        if len(node.input) > 1 and node.input[1] in init:
            put(name + ".weight", init[node.input[1]].reshape(-1))

    missing = sorted(set(ref) - set(sd))
    extra = sorted(set(sd) - set(ref))
    if missing or extra:
        raise ValueError(f"state_dict mismatch; missing={missing[:5]} extra={extra[:5]}")
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, sd


def check_against_ort(model: torch.nn.Module, onnx_path: Path, hw: int = 48, ww: int = 64) -> float:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x = rng.random((1, 3, hw, ww), dtype=np.float32)
    y_ort = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    with torch.inference_mode():
        y_pt = model(torch.from_numpy(x)).numpy()
    if y_ort.shape != y_pt.shape:
        raise ValueError(f"output shape {y_pt.shape} != onnx {y_ort.shape}")
    return float(np.abs(y_ort - y_pt).max())


def main() -> int:
    ap = argparse.ArgumentParser(description="ONNX -> PyTorch state_dict for Real-ESRGAN")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--model", required=True, choices=sorted(up.MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="用 onnxruntime 做数值比对")
    args = ap.parse_args()

    onnx_path = Path(args.onnx)
    model, sd = convert(onnx_path, args.model)
    n = sum(v.numel() for v in sd.values())
    print(f"[convert] {args.model}: {len(sd)} tensors, {n} params, strict load OK")
    if args.check:
        diff = check_against_ort(model, onnx_path)
        print(f"[check] max |pytorch - onnxruntime| = {diff:.3e}")
        if diff > 2e-4:
            raise SystemExit("outputs differ: weight mapping is wrong")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params_ema": sd}, out)
    print(f"[save] {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
