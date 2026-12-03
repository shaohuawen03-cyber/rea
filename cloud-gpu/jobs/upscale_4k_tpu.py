#!/usr/bin/env python3
"""手机壁纸 -> 4K 超分（Real-ESRGAN），优先跑 TPU。

设计目标：1080x2400 的 9:20 竖屏壁纸 -> 2160x4800（2x），用 Real-ESRGAN 的 anime 6B 模型
（x4 推理后 Lanczos 缩到 2x，和官方 `--outscale 2` 同一做法）。

三条执行路径共用这一个脚本：

1. **Colab TPU**（推荐，零凭据、零 GPU 额度）：打开 `cloud-gpu/colab/Upscale_4K_TPU.ipynb`，
   运行时选 TPU，全部运行。脚本从挂载的 Drive 目录读图，结果写回 Drive。
2. **Kaggle TPU v5e-8**（GitHub Actions 中继，需要 Kaggle API token）：
   `gpu_ctl.py enqueue --provider kaggle --accelerator TpuV5E8 --script cloud-gpu/jobs/upscale_4k_tpu.py`
   输入走 `DRIVE_INPUTS`（一次性信封里的 Drive 文件 ID），输出走 `DRIVE_UPLOAD_URIS`
   （预授权的 Drive resumable session URI）。大图只落在 /tmp，不进 /kaggle/working，
   因此不会随 kernel output 回传到公开仓库的 Actions artifact。
3. **Kaggle CPU**（不占任何加速器额度）：`--accelerator CPU`。4 核上 anime6b 约 10~20 分钟/张，
   `general` / `animevideo` 约 1 分钟/张，适合先验证链路再排 TPU 队列。

TPU 相关注意事项（来自 Kaggle 社区实测，2026-10）：
- `kaggle kernels push` 的 TPU 队列可能排 11~24 小时；一个账号同时只能有 1 个 batch TPU 会话；
  已排队的会话无法取消，只能 `kaggle kernels delete` 后重推。所以先在 CPU 上跑通再排 TPU。
- kaggle CLI 2.2.5（PyPI 最新）只从 kernel-metadata.json 读 `enable_tpu`，`--accelerator TpuV5E8`
  只设置 machine_shape；gpu_ctl.py 已按加速器名补写 `enable_tpu`。
- TPU 用 bfloat16；所有 tile 固定同一尺寸，避免 XLA 按形状反复重编译。

用法：
    python upscale_4k_tpu.py --input-dir DIR --out-dir DIR [--model anime6b] [--scale 2] [--device auto]
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# --------------------------------------------------------------------------------------
# 网络结构：改写自 BasicSR (Apache-2.0) 的 basicsr/archs/rrdbnet_arch.py 与 srvgg_arch.py
# https://github.com/xinntao/BasicSR
# 只去掉 registry / 初始化器依赖，state_dict 键名与官方权重完全一致。
# --------------------------------------------------------------------------------------


def _pixel_unshuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
    b, c, hh, hw = x.size()
    out_channel = c * (scale**2)
    h, w = hh // scale, hw // scale
    x_view = x.view(b, c, h, scale, w, scale)
    return x_view.permute(0, 1, 3, 5, 2, 4).reshape(b, out_channel, h, w)


class ResidualDenseBlock(torch.nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = torch.nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = torch.nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = torch.nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = torch.nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = torch.nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(torch.nn.Module):
    def __init__(self, num_feat: int, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(torch.nn.Module):
    """Real-ESRGAN 的 RRDBNet；scale=2/1 时先 pixel-unshuffle 降分辨率。"""

    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, scale: int = 4,
                 num_feat: int = 64, num_block: int = 23, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch *= 4
        elif scale == 1:
            num_in_ch *= 16
        self.conv_first = torch.nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = torch.nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = torch.nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = torch.nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 2:
            feat = _pixel_unshuffle(x, 2)
        elif self.scale == 1:
            feat = _pixel_unshuffle(x, 4)
        else:
            feat = x
        feat = self.conv_first(feat)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class SRVGGNetCompact(torch.nn.Module):
    """realesr-general-x4v3 / realesr-animevideov3 用的紧凑网络。"""

    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, num_feat: int = 64,
                 num_conv: int = 16, upscale: int = 4) -> None:
        super().__init__()
        self.upscale = upscale
        self.body = torch.nn.ModuleList()
        self.body.append(torch.nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(torch.nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(torch.nn.PReLU(num_parameters=num_feat))
        self.body.append(torch.nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = torch.nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


# 权重全部来自 Real-ESRGAN 官方 GitHub Release（BSD-3-Clause，xinntao/Real-ESRGAN）。
# size 是 release 资产字节数，用作下载完整性校验（GitHub API 对这些老资产没有 digest）。
MODELS = {
    "anime6b": {
        "arch": "rrdb", "scale": 4, "num_block": 6, "size": 17938799,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "note": "二次元/游戏立绘首选，6 个 RRDB 块",
    },
    "x4plus": {
        "arch": "rrdb", "scale": 4, "num_block": 23, "size": 67040989,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "note": "通用 23 块，写实照片更稳但慢 4 倍",
    },
    "x2plus": {
        "arch": "rrdb", "scale": 2, "num_block": 23, "size": 67061725,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "note": "原生 2x，通用",
    },
    "general": {
        "arch": "srvgg", "scale": 4, "num_conv": 32, "size": 4885111,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "note": "紧凑通用模型，CPU 也很快",
    },
    "animevideo": {
        "arch": "srvgg", "scale": 4, "num_conv": 16, "size": 2504012,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        "note": "紧凑二次元模型，最快",
    },
    "animevideox2": {
        "arch": "srvgg", "scale": 2, "num_conv": 16, "size": 2419014,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.3.0/RealESRGANv2-animevideo-xsx2.pth",
        "note": "原生 2x 的紧凑二次元模型（视频帧训练，单图略软）",
    },
}


def build_model(name: str) -> torch.nn.Module:
    spec = MODELS[name]
    if spec["arch"] == "rrdb":
        return RRDBNet(scale=spec["scale"], num_block=spec["num_block"])
    return SRVGGNetCompact(num_conv=spec["num_conv"], upscale=spec["scale"])


def ensure_weights(name: str, weights_dir: Path) -> Path:
    spec = MODELS[name]
    weights_dir.mkdir(parents=True, exist_ok=True)
    path = weights_dir / (spec["url"].rsplit("/", 1)[-1])
    if path.exists() and path.stat().st_size == spec["size"]:
        return path
    print(f"[weights] downloading {spec['url']}", flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(spec["url"], tmp)
    got = tmp.stat().st_size
    if got != spec["size"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"weight size mismatch: expected {spec['size']}, got {got}")
    tmp.rename(path)
    return path


def load_weights(model: torch.nn.Module, path: Path) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "params_ema" in state:
        state = state["params_ema"]
    elif "params" in state:
        state = state["params"]
    model.load_state_dict(state, strict=True)


def plan_tiles(h: int, w: int, tile: int, pad: int) -> dict:
    """把 h×w 的图切成固定尺寸的窗口。

    先把图四周各 pad 像素、再补到 tile 的整数倍，这样每个窗口都是 (tile+2*pad)²，
    TPU 上只编译一次；窗口里去掉四周 pad 的中间 tile² 区域才写回输出。

    返回的坐标都在「补边后的图」上：窗口左上角 (ty, tx)，有效区左上角 (ty+pad, tx+pad)。
    纯算术，不依赖 torch，可单独测试。
    """
    if tile < 16 or pad < 0 or pad >= tile:
        raise ValueError(f"bad tile/pad: tile={tile} pad={pad}")
    gh = -(-h // tile) * tile
    gw = -(-w // tile) * tile
    tiles = [(ty, tx) for ty in range(0, gh, tile) for tx in range(0, gw, tile)]
    return {
        "grid_h": gh, "grid_w": gw,
        "pad_left": pad, "pad_top": pad,
        "pad_right": pad + (gw - w), "pad_bottom": pad + (gh - h),
        "window": tile + 2 * pad, "tile": tile, "pad": pad, "tiles": tiles,
    }


def upscale_image(model: torch.nn.Module, img_u8: np.ndarray, scale: int, tile: int, pad: int,
                  device: torch.device, dtype: torch.dtype) -> np.ndarray:
    """img_u8: (H,W,3) uint8。返回 (H*scale, W*scale, 3) uint8。

    输出按 tile 逐块写进一块 uint8 大数组（1080x2400 的 x4 结果约 124 MB），
    不保留整张 float32（那要 ~500 MB）。
    """
    h, w = img_u8.shape[:2]
    plan = plan_tiles(h, w, tile, pad)
    x = torch.from_numpy(img_u8).permute(2, 0, 1).unsqueeze(0).contiguous().float().div_(255.0)
    mode = "reflect"
    if max(plan["pad_left"], plan["pad_right"]) >= w or max(plan["pad_top"], plan["pad_bottom"]) >= h:
        mode = "replicate"  # 小图：reflect 要求补边小于原图边长
    x = F.pad(x, (plan["pad_left"], plan["pad_right"], plan["pad_top"], plan["pad_bottom"]), mode=mode)
    win, t, p = plan["window"], plan["tile"], plan["pad"]
    assert x.shape[2] == plan["grid_h"] + 2 * p and x.shape[3] == plan["grid_w"] + 2 * p, (x.shape, plan)
    # 输出按「补边后的图」分配：每个窗口的输出是 (tile+2*pad)*scale，最后一个窗口会越过 grid*scale。
    out = np.empty(((plan["grid_h"] + 2 * p) * scale, (plan["grid_w"] + 2 * p) * scale, 3), dtype=np.uint8)
    with torch.inference_mode():
        for ty, tx in plan["tiles"]:
            patch = x[:, :, ty:ty + win, tx:tx + win].to(device=device, dtype=dtype)
            sr = model(patch).float().clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
            sr = sr[0].permute(1, 2, 0).contiguous().numpy()
            oy, ox = (ty + p) * scale, (tx + p) * scale
            out[oy:oy + t * scale, ox:ox + t * scale] = sr[p * scale:(p + t) * scale, p * scale:(p + t) * scale]
    return out[p * scale:(p + h) * scale, p * scale:(p + w) * scale]


def pick_device(pref: str):
    """返回 (kind, torch.device, torch_xla 句柄或 None)。

    - pref=tpu：必须拿到 TPU，否则直接失败（避免在 TPU 会话里悄悄跑 CPU）。
    - pref=auto：环境里有 TPU（COLAB_TPU_ADDR / TPU_NAME）就按 TPU 处理，否则有 torch_xla 用 XLA、
      没有就用 CPU。
    """
    tpu_env = bool(os.environ.get("COLAB_TPU_ADDR") or os.environ.get("TPU_NAME"))
    if pref in ("auto", "tpu"):
        if not os.environ.get("PJRT_DEVICE") and tpu_env:
            os.environ["PJRT_DEVICE"] = "TPU"
        want_tpu = pref == "tpu" or tpu_env
        try:
            try:
                import torch_xla  # noqa: F401
            except ImportError as exc:
                if not want_tpu or os.environ.get("UPSCALE_NO_AUTO_INSTALL"):
                    raise
                # Kaggle 的 TPU 镜像偶尔没带 torch_xla：按当前 torch 版本补装（版本必须严格一致）。
                ver = torch.__version__.split("+")[0]
                print(f"[device] torch_xla missing ({exc}); installing torch_xla[tpu]=={ver}", flush=True)
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", f"torch_xla[tpu]=={ver}",
                     "-f", "https://storage.googleapis.com/libtpu-releases/index.html"],
                    check=True,
                )
                import torch_xla  # noqa: F811
            import torch_xla.core.xla_model as xm
            import torch_xla.runtime as xr

            dev = xm.xla_device()
            hw = getattr(xm, "xla_device_hw", lambda: "TPU")()
            if hw != "TPU":
                raise RuntimeError(f"XLA device is {hw}, not TPU")
            print(f"[device] TPU {xr.device_count()} chip(s), torch_xla {torch_xla.__version__}, using {dev}", flush=True)
            return "tpu", dev, xm
        except Exception as exc:  # noqa: BLE001 - 任何 XLA 初始化失败都算没有 TPU
            if want_tpu:
                raise SystemExit(f"[device] TPU requested but unavailable: {exc}")
            print(f"[device] torch_xla unavailable ({exc}); falling back to CPU", flush=True)
    return "cpu", torch.device("cpu"), None


def drive_download(file_id: str, dest: Path) -> None:
    """下载「知道链接即可访问」的 Drive 文件；拿到 HTML 说明没开链接共享。"""
    last: Exception | None = None
    for url in (
        f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t",
        f"https://drive.google.com/uc?export=download&id={file_id}&confirm=t",
    ):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = resp.read()
            head = data[:256].lstrip().lower()
            if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
                raise RuntimeError("Drive returned an HTML page (file is not link-shared?)")
            dest.write_bytes(data)
            return
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"Drive download failed for {file_id}: {last}")


def upload_resumable(session_uri: str, file_path: Path, mime_type: str) -> dict:
    """与 cloud-gpu/scripts/drive_put.py 同一协议：向预授权 session URI 分块 PUT。"""
    total = file_path.stat().st_size
    chunk_size = 8 * 1024 * 1024
    offset = 0
    last_body = ""
    with open(file_path, "rb") as f:
        while offset < total:
            buf = f.read(chunk_size)
            final = (offset + len(buf)) >= total
            headers = {
                "Content-Type": mime_type,
                "Content-Length": str(len(buf)),
                "X-Goog-Upload-Offset": str(offset),
                "X-Goog-Upload-Command": "upload, finalize" if final else "upload",
                "X-Goog-Upload-Total-Size": str(total),
                "Content-Range": f"bytes {offset}-{offset + len(buf) - 1}/{total}",
            }
            req = urllib.request.Request(session_uri, data=buf, headers=headers, method="PUT")
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    last_body = resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                if exc.code != 308:
                    raise RuntimeError(f"Drive PUT failed at {offset} (HTTP {exc.code}): {exc.read().decode('utf-8', 'replace')}") from exc
            offset += len(buf)
    try:
        meta = json.loads(last_body) if last_body.strip().startswith("{") else {}
    except json.JSONDecodeError:
        meta = {}
    return {"bytes": total, "file_id": meta.get("id"), "name": meta.get("name")}


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description="Real-ESRGAN 4K upscale (TPU first)")
    ap.add_argument("--input-dir", default="", help="本地/挂载盘里的图片目录")
    ap.add_argument("--inputs", nargs="*", default=[], help="直接指定图片文件（优先于 --input-dir）")
    ap.add_argument("--exclude", nargs="*", default=[], help="按文件名通配符跳过（例如 00-*）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="anime6b", choices=sorted(MODELS))
    ap.add_argument("--scale", type=int, default=2, help="目标放大倍数（2 = 2160x4800）")
    ap.add_argument("--device", default="auto", choices=["auto", "tpu", "cpu"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--pad", type=int, default=32, help="重叠像素；anime6b 实测 pad=32 时接缝误差可忽略")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（冒烟用）")
    ap.add_argument("--weights-dir", default=os.path.expanduser("~/.cache/upscale-4k"))
    ap.add_argument("--weights", default="", help="直接用本地权重文件（跳过下载）")
    ap.add_argument("--threads", type=int, default=0, help="CPU 线程数，0 = 沿用环境默认")
    ap.add_argument("--result", default="", help="把汇总 JSON 写到这里（Kaggle: /kaggle/working/result.json）")
    ap.add_argument("--redact-names", action="store_true", help="汇总里不写原始文件名（公开仓库回传时用）")
    ap.add_argument("--png", action="store_true", help="输出 PNG（默认 JPEG q95 4:4:4）")
    args = ap.parse_args()

    spec = MODELS[args.model]
    if args.scale > spec["scale"]:
        raise SystemExit(f"--scale {args.scale} 超过模型原生 {spec['scale']}x；请换模型或降低 scale")

    # ---- 输入：目录优先；否则用 DRIVE_INPUTS（一次性信封里的 Drive 文件 ID）----
    work = Path("/tmp/upscale-4k")
    work.mkdir(parents=True, exist_ok=True)
    inputs: list[Path] = []
    if args.inputs:
        inputs = [Path(p) for p in args.inputs]
    elif args.input_dir:
        src = Path(args.input_dir)
        inputs = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    else:
        raw = os.environ.get("DRIVE_INPUTS", "").strip()
        if not raw:
            raise SystemExit("no --input-dir and no DRIVE_INPUTS in env")
        for item in json.loads(raw)["files"]:
            dest = work / "in" / item["name"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            drive_download(item["id"], dest)
            inputs.append(dest)
    if args.exclude:
        inputs = [p for p in inputs if not any(fnmatch.fnmatch(p.name, pat) for pat in args.exclude)]
    if args.limit:
        inputs = inputs[: args.limit]
    if not inputs:
        raise SystemExit("no input images found")

    kind, device, _xm = pick_device(args.device)
    dtype = torch.bfloat16 if (args.dtype == "bf16" or (args.dtype == "auto" and kind == "tpu")) else torch.float32

    if args.threads:
        torch.set_num_threads(args.threads)
    weights = Path(args.weights) if args.weights else ensure_weights(args.model, Path(args.weights_dir))
    model = build_model(args.model)
    load_weights(model, weights)
    model.eval().to(device=device, dtype=dtype)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {args.model} ({spec['note']}) params={n_params / 1e6:.2f}M scale={spec['scale']} dtype={dtype}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    upload_map = json.loads(os.environ.get("DRIVE_UPLOAD_URIS", "{}"))
    records = []
    t_all = time.time()
    for idx, src in enumerate(inputs, 1):
        t0 = time.time()
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            img_u8 = np.array(im, dtype=np.uint8, copy=True)
        arr = upscale_image(model, img_u8, spec["scale"], args.tile, args.pad, device, dtype)
        out_im = Image.fromarray(arr)
        target = (round(w * args.scale), round(h * args.scale))
        if out_im.size != target:
            out_im = out_im.resize(target, Image.LANCZOS)
        ext = ".png" if args.png else ".jpg"
        # Kaggle 路径下输出只放 /tmp（不进 kernel output），文件名用序号，Drive 侧的名字由上传会话决定。
        named = bool(args.input_dir or args.inputs)
        stem = src.stem if named else f"{idx:02d}"
        out_path = out_dir / f"{stem}_{args.scale}x{ext}"
        if args.png:
            out_im.save(out_path, optimize=True)
        else:
            out_im.save(out_path, quality=95, subsampling=0, optimize=True)
        rec = {
            "index": idx,
            "in_size": [w, h],
            "out_size": list(out_im.size),
            "seconds": round(time.time() - t0, 2),
            "bytes": out_path.stat().st_size,
            "sha256_16": sha256_short(out_path),
            "local": out_path.name,
        }
        if not args.redact_names:
            rec["source"] = src.name
        uri = upload_map.get(out_path.name)
        if uri:
            up = upload_resumable(uri, out_path, "image/png" if args.png else "image/jpeg")
            rec["drive_bytes"] = up["bytes"]
            if not args.redact_names:
                rec["drive_file_id"] = up["file_id"]
            out_path.unlink()  # 私有成品不留在 kernel output 里
        records.append(rec)
        print(f"[ok] {idx}/{len(inputs)} {w}x{h} -> {out_im.size[0]}x{out_im.size[1]} {rec['seconds']}s", flush=True)

    summary = {
        "device": kind,
        "torch": torch.__version__,
        "model": args.model,
        "model_scale": spec["scale"],
        "target_scale": args.scale,
        "dtype": str(dtype).replace("torch.", ""),
        "tile": args.tile,
        "pad": args.pad,
        "images": len(records),
        "seconds_total": round(time.time() - t_all, 2),
        "records": records,
    }
    if args.result:
        Path(args.result).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {len(records)} images in {summary['seconds_total']}s on {kind}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
