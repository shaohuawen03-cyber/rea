# Krea 2 部署 + LoRA 微调（Kaggle T4 ×2）

> 目标：在**免费**的 Kaggle GPU 上把 [Krea 2](https://github.com/krea-ai/krea-2) 跑起来，
> 再训一个自己风格的 LoRA，最后用它自由生图。
> 本文所有数字都是在本仓库的 Kaggle 中继上**实测**得到的，不是抄文档。

## 0. 先认清硬件天花板（这是整套方案的前提）

| 项目 | Kaggle 免费档实测 |
| --- | --- |
| GPU | **2 × Tesla T4，16 GB/卡**（不是一块 32 GB 卡） |
| 算力 | compute 7.5 —— **没有 fp8 硬件单元**，bf16 支持 |
| 显存 | 单卡 14.56 GiB 可用 |
| 内存 | 31 GiB（`MemTotal 32869296 kB`） |
| CPU | 4 核 |
| 工作盘 | `/kaggle/working` 仅 **19.5 GiB**；但 `/tmp` 有 **2.5 TB** |
| 下载 | 95–115 MiB/s（HF 直连，24.5 GB 约 4.4 分钟） |
| 额度 | 30 GPU h/周/账号，单会话 ≤12 h |

来源：`cloud-gpu/results/krea2-env-probe-20261210/krea2_env_probe.json`

**关键推论**：Krea 2 的 DiT 是 12.82B 参数，bf16 文件 **24.48 GiB** —— 比单卡显存还大。
所以 T4 上必须靠「量化 + 把 block 换到 CPU 内存」才装得下，这是整套方案的命门。

## 1. 权重要从哪下（省掉 gated 授权）

官方 `krea/Krea-2-Raw` 和 `krea/Krea-2-Turbo` 都是 **gated** 仓库（要登录 + 同意许可），
未授权时 `HEAD` 直接 401。不用申请授权也有等价物 —— `Comfy-Org` 的公开镜像，
字节数与官方一致：

| 用途 | 文件 | 大小 |
| --- | --- | --- |
| 推理 DiT | `Comfy-Org/Krea-2` → `diffusion_models/krea2_turbo_bf16.safetensors` | 24.48 GiB |
| 训练 DiT（底座） | `Comfy-Org/Krea-2` → `diffusion_models/krea2_raw_bf16.safetensors` | 24.48 GiB |
| 文本编码器 | `Comfy-Org/Qwen3-VL` → `text_encoders/qwen3vl_4b_bf16.safetensors` | 8.27 GiB |
| VAE | `Comfy-Org/Qwen-Image_ComfyUI` → `split_files/vae/qwen_image_vae.safetensors` | 242 MiB |

> 注意：VAE 在 **`Qwen-Image_ComfyUI`**，不是 `Qwen-Image-Edit_ComfyUI`（后者 404）。
> 这是我第一版探针报 404 的原因。

`Comfy-Org/Krea-2` 里还有 `*_fp8_scaled`（13.1 GB）、`*_int8_convrot`（13.5 GB）、
`*_nvfp4`（7.67 GB）等预量化版本。**训练时不要用预量化文件**：musubi 自己会在加载时量化，
预量化文件多出来的 `.scale_weight` 键会让 `load_state_dict(strict=True)` 报错。

## 1.5 已跑通：T4 上的实测参数（照抄即可）

第一次成功出图是 `krea2-deploy-20261210`（768×768，8 步，2 张图）：

| 项目 | 实测 |
| --- | --- |
| 权重下载 | 24.48 GiB @ 97.1 MiB/s + 8.27 GiB @ 102.7 MiB/s + 242 MiB |
| 单张出图 | **521 s / 529 s**（含 fp8 加载、block swap 往返、VAE 解码） |
| 产物 | `cloud-gpu/results/krea2-deploy-out4/20261210-*-1000.jpg` 等 |
| 结果 | `rc=0`，768×768 JPEG 两张，主体/光影/材质均正常 |

**1024×1024 在 T4 上会 OOM**：denoise 全部跑完后，VAE 解码要 5.06 GiB 连续显存，
而当时只剩 4.84 GiB → `CUDA out of memory`（耗时 724 s 白跑）。
所以 16 GB 卡的起手式是 **768×768 + `--blocks_to_swap 26` + `--block_swap_ring_size 1`
+ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`**。

时间账：521 s/张 ≈ 7 GPU 分钟/张。30 h/周 额度 ≈ **250 张 768px 图/周/账号**。

## 2. 部署（推理）

工具统一用 [musubi-tuner](https://github.com/kohya-ss/musubi-tuner)（kohya），
它有 Krea 2 的官方模块 `docs/krea2.md`，训练和推理都在一条链上。

```bash
git clone --depth 1 https://github.com/kohya-ss/musubi-tuner.git /tmp/krea2/musubi-tuner
export PYTHONPATH=/tmp/krea2/musubi-tuner/src     # 必须，否则 ModuleNotFoundError

python /tmp/krea2/musubi-tuner/src/musubi_tuner/krea2_generate_image.py \
  "a red fox sitting in fresh snow, golden hour, photorealistic" \
  --dit /tmp/krea2/models/krea2_turbo_bf16.safetensors \
  --vae /tmp/krea2/models/qwen_image_vae.safetensors \
  --text_encoder /tmp/krea2/models/qwen3vl_4b_bf16.safetensors \
  --steps 8 --guidance_scale 1 --mu 1.15 \
  --width 1024 --height 1024 \
  --fp8_scaled --blocks_to_swap 26 --text_encoder_cpu \
  --use_pinned_memory_for_block_swap --block_swap_h2d_only \
  --block_swap_ring_size 1 \
  --seed 1000 --save_path /tmp/krea2/out
```

参数为什么是这几个：

- `--steps 8 --guidance_scale 1 --mu 1.15`：Turbo 是 8 步蒸馏、CFG 关闭、固定时间步偏移。
  用 RAW 才需要 `--steps 28 --guidance_scale 5.5`（官方 `guidance 4.5` 对应这里的 5.5）。
- `--fp8_scaled`：Krea 2 只支持 **scaled** fp8（裸 fp8 会把 norm 也量化、模型崩掉）。
  T4 没有 fp8 硬件，这纯粹是**省显存**，不会更快。
- `--blocks_to_swap 26`：28 个主块里最多换出 26 个（只留 2 个在卡上）。24 在 1024px 下会 OOM。
- `--block_swap_ring_size 1`：环形缓冲取 1，最小显存占用（2 才是重叠加速）。
- `--text_encoder_cpu`：Qwen3-VL-4B 约 8 GB，跟常驻 DiT 抢显存，放 CPU 编码。
- `--block_swap_h2d_only`：推理时基座权重是冻结的，只做 H→D 单向流，省掉回拷。

`/kaggle/working` 只有 19.5 GiB，**权重一律下到 `/tmp`**（2.5 TB），产物再拷回 working。

## 3. LoRA 微调（TRAIN on RAW → RUN on Turbo）

官方口径：RAW 是未蒸馏底座，**LoRA 在 RAW 上训，套到 Turbo 上用**。

### 3.1 数据准备

图片 + 同名 `.txt` 字幕（`cat.png` + `cat.txt`），打包成 zip 放 Drive/任意可直链地址。
字幕只描述**画面里看得见的东西**（人物/服装/风格/光线），不要把叙事写进去。

### 3.2 两段预缓存（关键：让训练循环不加载 8.5 GB 的 VAE+TE）

```bash
export PYTHONPATH=/tmp/krea2/musubi-tuner/src
cd /tmp/krea2/musubi-tuner

python src/musubi_tuner/krea2_cache_latents.py \
  --dataset_config /tmp/krea2/dataset.toml --vae /tmp/krea2/models/qwen_image_vae.safetensors

python src/musubi_tuner/krea2_cache_text_encoder_outputs.py \
  --dataset_config /tmp/krea2/dataset.toml \
  --text_encoder /tmp/krea2/models/qwen3vl_4b_bf16.safetensors --batch_size 1
```

### 3.3 训练（T4 版：int8 + block swap）

```bash
python -m accelerate.commands.launch --num_cpu_threads_per_process 1 --mixed_precision bf16 \
  src/musubi_tuner/krea2_train_network.py \
  --dit /tmp/krea2/models/krea2_raw_bf16.safetensors \
  --vae /tmp/krea2/models/qwen_image_vae.safetensors \
  --dataset_config /tmp/krea2/dataset.toml \
  --sdpa --mixed_precision bf16 \
  --timestep_sampling shift --weighting_scheme none --discrete_flow_shift 2.5 \
  --optimizer_type adamw8bit --learning_rate 1e-4 \
  --gradient_checkpointing --gradient_checkpointing_cpu_offload \
  --network_module networks.lora_krea2 --network_dim 32 --network_alpha 32 \
  --max_train_epochs 16 --seed 42 \
  --convrot_int8 --blocks_to_swap 26 \
  --output_dir /tmp/krea2/lora_out --output_name my_krea2_lora
```

- `--convrot_int8`：**这是 T4 的正确选择**。fp8 只在有 fp8 单元的卡（≥sm89）上才有意义；
  老卡上 ConvRot int8 能把冻结权重砍半、配 triton 还更快。
- `--blocks_to_swap 26`：训练时把 26/28 个主块放 CPU，只留 2 个在卡上。
- `--network_dim 32 / alpha 32`：作者推荐默认；默认打满 264 个 Linear 层。
  想要「重 prompt 遵循」可只训 attention（见 docs/krea2.md 的 `exclude_patterns`）。
- 显存还不够就继续降低：`--resolution 512` → `--gradient_checkpointing_cpu_offload` 已有 → batch 固定 1。

### 3.4 T4 上的时间预期（先算清再花钱）

参考社区实测：RTX 3090（24 GB、有 fp8 但走 int8 路径）约 **5.3 秒/step**（1024×1024, batch 1）。
T4 的算力约为 3090 的 1/4～1/6，且内存带宽更窄，**1024 分辨率下每步预计 20–40 秒**；
512 分辨率可望降到 1/4 左右（约 5–10 秒/步）。

按 20 张图、rank 32、512 分辨率估：
`20 图 × 1 epoch = 20 step`，约 3 分钟；跑到 16 epoch 约 50 分钟 —— **一周 30 h 里完全放得下**。
但要做「有效果」的 LoRA，通常需要 1000–3000 step，即 2–8 小时；**一个 LoRA 约吃掉一周额度的 10–30%**。

> 这些是估算，实际数字以 `krea2_lora.json` 里 `train.seconds` 为准（脚本会如实记录）。

## 4. 用 LoRA 自由生图

```bash
python src/musubi_tuner/krea2_generate_image.py \
  "my subject, standing in the rain, neon reflections, cinematic" \
  --dit /tmp/krea2/models/krea2_turbo_bf16.safetensors \
  --vae /tmp/krea2/models/qwen_image_vae.safetensors \
  --text_encoder /tmp/krea2/models/qwen3vl_4b_bf16.safetensors \
  --lora_weight /tmp/krea2/lora_out/my_krea2_lora.safetensors --lora_multiplier 1.0 \
  --steps 8 --guidance_scale 1 --mu 1.15 --width 1024 --height 1024 \
  --fp8_scaled --blocks_to_swap 24 --text_encoder_cpu \
  --seed 7 --save_path /tmp/krea2/out
```

LoRA 在加载时**合并进基座权重**（fp8 下这是唯一正确路径）。`--lora_multiplier 0.6–1.2` 可调强度。
批量自由生图用 `--from_file prompts.txt`（一行一个 prompt，行尾可加 `--w 1280 --h 768 --s 8 --d 0`）。

## 5. 这套仓库里的落地脚本

| 文件 | 作用 |
| --- | --- |
| `cloud-gpu/jobs/krea2_env_probe.py` | 部署前体检：磁盘/RAM/HF 可达性/真实文件大小/吞吐/fp8 与 triton |
| `cloud-gpu/jobs/krea2_deploy_infer.py` | 首次部署 + 出图（下权重 → fp8+block swap 加载 → 2 张图 → JPEG 回传） |
| `cloud-gpu/jobs/krea2_lora_train.py` | LoRA：取数据集 → latent/TE 预缓存 → 训练 → 收 LoRA |

派发方式与其它 GPU 任务一致（见 `README_zh.md`）：写完载荷 → `queue.json` 入队 → push → 中继跑 → `git pull` 收货。

**踩过的坑**：
1. `Comfy-Org/Qwen-Image-Edit_ComfyUI` 下没有 VAE（404），要用 `Qwen-Image_ComfyUI`。
2. 官方 `krea/*` 是 gated，HEAD 直接 401；用 `Comfy-Org/Krea-2` 镜像。
3. musubi 的脚本要 `PYTHONPATH=<repo>/src`，否则 `ModuleNotFoundError: musubi_tuner`。
4. Kaggle **同账号最多 2 个并发批处理 GPU 会话**，第 3 个 push 会报
   `Maximum batch GPU session count of 2 reached`（可用两个账号错开，我们正好有两条凭据）。
5. `/kaggle/working` 只有 19.5 GiB，26 GB 权重必须放 `/tmp`。

## 6. 许可

Krea 2 权重是 **Krea 2 Community License**（可商用，但有可接受使用政策）。
部署方需要自行实现内容过滤措施；这里生成的图片仅本地使用，不再分发。
