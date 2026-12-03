# image-tools

图片处理小工具：**拼豆图纸生成** 和 **手机壁纸 4K 超分**。

| 任务 | 入口 | 计算资源 |
| --- | --- | --- |
| 图片 → 拼豆图纸 | `image-tools/beads/beadify.py` | 本地 CPU |
| 图片 → 4K | `cloud-gpu/jobs/upscale_4k_tpu.py` | TPU（Colab / Kaggle）优先，也可 CPU |

## 1. 拼豆图纸

把任意图片转成按真实拼豆色号（MARD 221 色）标注的图纸，带行列号、色号图例和每色颗数。

- 引擎：[TrinityYao54/photo-to-pindou](https://github.com/TrinityYao54/photo-to-pindou) 的 `scripts/convert.py`（MIT，commit `273f780`）
- 色卡：[HansBug/pindou-color-data](https://github.com/HansBug/pindou-color-data) 的 `mard-221-alfonse-doudou`（MIT，commit `178dafb`，221 色）
- 中文字体：pymupdf 自带的 Droid Sans Fallback

### 准备

```bash
git clone https://github.com/TrinityYao54/photo-to-pindou .cache/image-tools/upstream/photo-to-pindou
git clone https://github.com/HansBug/pindou-color-data  .cache/image-tools/upstream/pindou-color-data
python -c "import pymupdf; open('.cache/image-tools/fonts/DroidSansFallback.ttf','wb').write(pymupdf.Font('cjk').buffer)"
pip install pillow numpy pymupdf
```

### 运行

```bash
python image-tools/beads/beadify.py google_drive/01-*.jpg --widths 52,104,156 --out out/beads
```

常用参数：`--max-colors N`（颜色上限，默认按宽度 52→24、104→40、156→56）、
`--declutter 0`（关闭孤点清理）、`--boost` / `--contrast`（落色前的亮度/对比度微调）、
`--engine-dir` / `--palette` / `--font`（换引擎、色卡、字体）。

每张图纸输出 5 个文件：

| 文件 | 内容 |
| --- | --- |
| `<图名>_<W>x<H>_图纸.png` | 带行列号、色号图例、颗数统计的施工图纸 |
| `<图名>_<W>x<H>_预览.png` | 无网格的效果预览 |
| `<图名>_<W>x<H>_像素.png` | 原始像素图 |
| `<图名>_<W>x<H>_用量.csv` | 色号 / HEX / 颗数 / 色系（UTF-8-BOM，Excel 可直接打开） |
| `<图名>_<W>x<H>.json` | 原图 sha256、网格、色卡、参数、文件清单 |

整批另有 `summary.json` 和 `_用量汇总.csv`。

### 尺寸参考（9:20 竖屏 1080×2400）

| 宽度 | 网格 | 颗数 | 说明 |
| --- | --- | --- | --- |
| 52 | 52×116 | 6,032 | 一块 2.6 mm 标准拼豆板宽，适合小挂件 |
| 104 | 104×231 | 24,024 | 细节和颜色明显更好 |
| 156 | 156×347 | 54,132 | 接近原图观感，板数和颜色多 |

## 2. 4K 超分（Real-ESRGAN）

1080×2400 → **2160×4800**（2×）。模型是 Real-ESRGAN 官方权重
`RealESRGAN_x4plus_anime_6B`（x4 推理后 Lanczos 缩到 2×，和官方 `--outscale 2` 同一做法）。

- 网络定义改写自 [xinntao/BasicSR](https://github.com/xinntao/BasicSR)（Apache-2.0），权重来自
  [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)（BSD-3-Clause）
- 推理按 256 px 切块、重叠 32 px；实测重叠 32 px 时块间接缝误差可忽略（>4 灰阶的像素 0.02%）
- 全程不占 GPU 额度：TPU 走 `torch_xla`，或直接用 CPU

### 方式 A：Colab TPU（推荐，不需要任何密钥）

打开 `cloud-gpu/colab/Upscale_4K_TPU.ipynb`，运行时类型选 **TPU**，然后“全部运行”。
输入输出都在自己的 Google Drive 里。

### 方式 B：Kaggle TPU v5e-8（GitHub Actions 中继，需要 Kaggle API token）

```bash
python cloud-gpu/scripts/gpu_ctl.py enqueue --provider kaggle --accelerator TpuV5E8 \
    --script cloud-gpu/jobs/upscale_4k_tpu.py \
    --script-args "--model anime6b --scale 2 --device tpu --out-dir /tmp/upscale-4k/out --result /kaggle/working/result.json"
```

- 输入：`DRIVE_INPUTS={"files":[{"id":"<Drive 文件 ID>","name":"01-xxx.jpg"}, …]}`。脚本用
  `drive.usercontent.google.com` 下载，所以这些文件必须先设成「知道链接即可访问」。
- 输出：`DRIVE_UPLOAD_URIS={"01_2x.jpg":"<预授权上传会话 URI>", …}`，会话由 Drive 连接器的
  `initiate_resumable_upload` 创建（7 天有效）。脚本按 `01_2x.jpg` 这样的本地名查表上传。
- 两个环境变量都经一次性信封（`cloud-gpu/secrets/*.enc`）传给中继，不进明文提交。
- 大图只写 `/tmp`，不会随 kernel output 回传到仓库。

注意（Kaggle 社区 2026-10 实测）：

- TPU 队列可能排 11–24 小时；一个账号同时只能有 1 个 batch TPU 会话；排队中的会话只能
  `kaggle kernels delete` 取消。所以先在 CPU 上验证，再排 TPU。
- `kaggle` CLI 2.2.5 只从 `kernel-metadata.json` 读 `enable_tpu`，`--accelerator TpuV5E8` 只设置
  `machine_shape`；`gpu_ctl.py` 已按加速器名补写 `enable_tpu`，否则 TPU 请求会静默跑在 CPU 上。

### 方式 C：本地 CPU

```bash
python cloud-gpu/jobs/upscale_4k_tpu.py --inputs google_drive/01-*.jpg \
    --out-dir out/upscale --model anime6b --scale 2 --device cpu
```

2 核 CPU 上 anime6b 约 7 分钟/张；`--model animevideox2`（原生 2× 的紧凑模型）约 0.5 分钟/张，
但单图略软。

### 模型

| `--model` | 网络 | 原生倍数 | 权重大小 | 适用 |
| --- | --- | --- | --- | --- |
| `anime6b`（默认） | RRDBNet 6 块 | 4 | 17.9 MB | 二次元 / 游戏立绘 |
| `x4plus` | RRDBNet 23 块 | 4 | 67.0 MB | 通用、写实 |
| `x2plus` | RRDBNet 23 块 | 2 | 67.1 MB | 通用原生 2× |
| `general` | SRVGG 32 层 | 4 | 4.9 MB | 通用、CPU 很快 |
| `animevideo` | SRVGG 16 层 | 4 | 2.5 MB | 二次元、最快 |
| `animevideox2` | SRVGG 16 层 | 2 | 2.4 MB | 二次元原生 2× |

### 离线环境：ONNX → PyTorch 权重

官方 `.pth` 只在 GitHub Release 资产里（`release-assets.githubusercontent.com`），部分网络环境访问不到。
`net2cn/Real-ESRGAN_GUI`（MIT）把同一批权重的 ONNX 版本提交进了 git 树，可以用 GitHub API 的 blob
接口取到，再用 `cloud-gpu/jobs/onnx_to_pytorch.py` 还原成 state_dict：

```bash
python cloud-gpu/jobs/onnx_to_pytorch.py --onnx realesrgan-x4plus_anime_6B.onnx \
    --model anime6b --out anime6b.pth --check
python cloud-gpu/jobs/upscale_4k_tpu.py --inputs in.jpg --out-dir out --weights anime6b.pth
```

`--check` 会用 onnxruntime 做数值比对（实测最大差 7.7e-7）。联网环境不需要这一步。
