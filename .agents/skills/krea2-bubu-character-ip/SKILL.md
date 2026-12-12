---
name: krea2-bubu-character-ip
description: 用 Krea 2 + 自训 LoRA 固化原创角色 IP（白熊猫「布布」+ 奶茶棕小熊），并做原生高分辨率出图。覆盖 LoRA 训练配方、权重取用与校验、VAE 分块解码（清晰度真因）、角色提示词、以及所有会让 LoRA 失效的坑。适用于任何"要固定角色形象反复出图"的活儿，不限于本仓库。
---

# Krea 2 固定角色 IP（布布 / 小熊）

目标：同一个角色在几十张图里长得一样，且线条细节不糊。
两件事必须同时做对——**LoRA 固定形象**、**VAE 分块解码保证原生清晰度**。少一个都会退化成"风格像但脸不像"或"脸像但糊"。

## 1 角色设定（已定稿，勿凭记忆改）

白熊猫「布布」：
- 纯白身体，深棕圆形耳（耳色不是纯黑）
- 小黑点眼，两点间距较宽
- **粉色**腮红
- 张嘴笑 + 小粉舌头
- 短粗四肢，无脖子

奶茶棕小熊：
- 奶咖棕身体，同款深棕圆耳
- 小黑点眼
- **黄色/橙色**腮红
- 张嘴笑 + 小粉舌头
- 短粗四肢

两者共同：扁平矢量、深棕粗描边、马卡龙柔和色、**无渐变无阴影**、儿童绘本感。文字色 `#4A342A`。

> 曾经写错过：以为熊猫是 `ω` 闭嘴、小熊是 `D` 笑、布布戴棕色蝴蝶结。
> 对照训练图后发现**两只都是张嘴吐舌、都没有蝴蝶结**。错误描述会和 LoRA 打架，脸就崩。

## 2 LoRA 训练配方（一次训练，长期复用）

权重：`bubu_lora_r32_448.safetensors`（469,315,344 B）
sha256：`e2c4a72800eb32f2ac32e71b3964e35e149a13036cfd330110986e688af26b3a`

| 项 | 值 |
|---|---|
| base | `krea2_raw_bf16.safetensors`（RAW，**不是** turbo） |
| 训练集 | 10 张，裁掉上方 42% 气泡区（避免学写字），448 桶 |
| network | `networks.lora_krea2`, dim 32, alpha 32 |
| epoch / steps | 16 / 160 |
| optimizer | adamw8bit, lr 1e-4, constant |
| 精度 | bf16 + `--fp8_base --fp8_scaled`（必须成对） |
| 其他 | `--blocks_to_swap 26 --gradient_checkpointing --timestep_sampling shift --discrete_flow_shift 2.5 --num_processes 1` |

实测：160/160 步，6883 s（T4 上 115 分钟），loss 收敛 0.09–0.10。

### 训练踩过的坑（都是硬性限制，不是调参问题）

- **`--convrot_int8` 在 T4/sm_75 崩**：`triton ... make_ttgir → PassManager::run failed`。用 fp8。
- **`--gradient_checkpointing_cpu_offload` 必被 SIGKILL**：把激活搬到系统内存，和 swap 出去的主块抢同 31 GB。去掉即好。
- **`--blocks_to_swap` 上限 26**：`enable_block_swap` 断言 `num_blocks <= num_main_blocks - 2`。
- **`--fp8_base` 单独给会被拒**：会把 norm 也降 fp8 弄坏模型，必须 `--fp8_scaled` 一起。

## 3 取权重（不重训）

Kaggle 每次运行都是**全新容器**，`/kaggle/working` 不保留，所以权重必须能从外部取回。

本仓库已把权重以 **236 个 1.9 MiB 分片**放在
`cloud-gpu/results/krea2-lora-out9/bubu_lora_r32_448.safetensors.partNNN`，
分片尺寸远低于 relay 的 2 MiB 回传上限，任何环境都能取。

```bash
cat bubu_lora_r32_448.safetensors.part* > bubu_lora_r32_448.safetensors
sha256sum -c bubu_lora_r32_448.safetensors.sha256   # e2c4a728...
```

> **Release 走不通**：沙箱到 `uploads.github.com` 的 TLS 被切断（SSL_ERROR_SYSCALL），
> 469 MB 资产传不上去。Release 页面留着当文档，资产是空的。要能直接下载的权重，
> 走用户网盘或 Hugging Face。

## 4 清晰度的真因：VAE 分块解码

**不要相信"T4 只能出 768"这个结论。** 根因是 musubi 的
`qwen_image/qwen_image_utils.py::load_vae()` 构造 `AutoencoderKLQwenImage` 时
`__init__` 写死 `use_tiling = False`，而 `tiled_decode` 只在
`use_tiling` 为真**且画面大于 tile** 时才走。于是解码 848×1264 会一次性分配
整幅 latent→pixel 张量，14.56 GiB 直接 OOM。

补丁要点：

```python
# 打在 src/musubi_tuner/qwen_image/qwen_image_autoencoder_kl.py 末尾
_orig = AutoencoderKLQwenImage.decode

def _decode(self, *a, **kw):
    self.use_tiling = True
    self.tile_sample_min_height = self.tile_sample_min_width = 384   # 必须 < 目标边长
    self.tile_sample_stride_height = self.tile_sample_stride_width = int(384 * 0.75)
    return _orig(self, *a, **kw)

AutoencoderKLQwenImage.decode = _decode
```

- 类定义在 `qwen_image_autoencoder_kl.py`，`load_vae` 在 `qwen_image_utils.py`。
  补丁要打在**类所在文件**；打在 utils 会报 `class not in file`。
- tile 必须小于目标边长，否则 `tiled_decode` 根本不触发，补丁等于没打。
- 效果：848×1264 原生直出 `rc 0`，约 715–760 s/张，**全程无放大**。

## 5 出图命令

```bash
PYTHONPATH=<repo>/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -m musubi_tuner.krea2_generate_image "PROMPT" \
  --dit krea2_turbo_bf16.safetensors --vae qwen_image_vae.safetensors \
  --text_encoder qwen3vl_4b_bf16.safetensors \
  --lora_weight bubu_lora_r32_448.safetensors --lora_multiplier 1.0 \
  --steps 8 --guidance_scale 1 --mu 1.15 \
  --width 848 --height 1264 \
  --fp8_scaled --blocks_to_swap 26 --block_swap_ring_size 1 \
  --text_encoder_cpu --use_pinned_memory_for_block_swap --block_swap_h2d_only \
  --attn_mode torch --seed 2121 --save_path ./out
```

参数名是 `--lora_weight` / `--lora_multiplier`（`nargs="*"`，可多个）。

## 6 提示词结构

三段拼接，顺序固定：

```
<角色描述> <两个角色各自的动作>, <场景环境>, <画风约束>
```

- 角色描述用第 1 节的定稿句子，**每次逐字复用**，不要换同义词。
- 画风约束：`flat vector illustration, cute chibi kawaii style, thick dark brown outlines,
  macaron pastel palette, soft flat colors, no gradients, no shading, clean lineart,
  children's picture book illustration, wholesome cozy mood, vertical composition,
  warm bright lighting`
- 负向（作为正向句尾）：`no text, no letters, no words, no speech bubbles, no captions,
  no watermark, no signature`
- **文字不要交给模型画**，气泡和文案用 PIL 后处理合成，字体 base64 内联进脚本。

## 7 换机器/换仓库时要检查

1. `--lora_weight` 真的接上了吗？看日志有没有 merge LoRA，别只看 `rc 0`。
2. 权重 sha256 对得上吗？分片拼接最常见的坑是**漏了尾部**。
3. VAE 补丁落在**类定义所在文件**，且 tile < 目标边长。
4. 训练/出图的 base 模型别搞混：**训练必须 RAW，出图用 turbo**。
5. 宽高要 16 的倍数。

## 8 已知局限

LoRA 固定的是**角色形象与画风**，不固定**构图**。原图里洗衣机的位置、
篮子的摆法这类布局，每次生成都会变。要做到逐像素对位，需要 img2img 或
ControlNet 约束构图——musubi 的 Krea 2 工具链目前只有纯文生图。
