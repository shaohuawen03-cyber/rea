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

## 5 出图：一定要批处理（单张 564 s vs 855 s）

**最大的时间陷阱是逐张起进程。** 每张图单独跑一次 `krea2_generate_image.py`，它都要
重新下载并加载 24.5 GB 的 DiT、再做 block swap 布置 —— 这套动作 250–300 s，
跟出图本身无关。十张就是 40 多分钟的纯浪费。

`--from_file` 让 DiT / VAE / 文本编码器**只构建一次**，逐行读提示词：

```bash
# prompts.txt：每行一个提示词，` --` 之后是逐行覆盖项
# <prompt text> --w 848 --h 1264 --d 2301
# <prompt text> --w 768 --h 1376 --d 2302
PYTHONPATH=<repo>/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -m musubi_tuner.krea2_generate_image \
  --from_file prompts.txt \
  --dit krea2_turbo_bf16.safetensors --vae qwen_image_vae.safetensors \
  --text_encoder qwen3vl_4b_bf16.safetensors \
  --lora_weight bubu_lora_r32_448.safetensors --lora_multiplier 1.0 \
  --steps 8 --guidance_scale 1 --mu 1.15 \
  --fp8_scaled --blocks_to_swap 26 --block_swap_ring_size 1 \
  --text_encoder_cpu --use_pinned_memory_for_block_swap \
  --block_swap_h2d_only --attn_mode torch \
  --save_path ./out
```

支持的逐行覆盖：`--w` `--h` `--s` `--d`（种子）`--g`/`--l` `--n`（负向）`--mu` `--i`。
注意 `--width/--height` 在 `--from_file` 模式下不生效，要用 `--w/--h`。

实测（848×1264、8 步、T4）：

| | 逐张 | 批处理 |
|---|---|---|
| 单张 | 855 s | **564 s** |
| 10 张 | ~8500 s | **5641 s** |

### 配对输出必须用种子，不能用文件顺序

生成器把文件写成 `<时间戳>_<seed>.png`。**不要**按 mtime 或目录顺序把图配给提示词：
只要有一张失败，后面所有文案就会整体错位一位，而且看起来还是"全部成功"。
按文件名尾部的 seed 配对，再用 `gen_size` 校验尺寸对得上。

## 5b 单张出图命令（调试用）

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

## 7b VAE 解码耗时怎么量

想知道单张 564 s 里解码占多少，不要去猜——给 `AutoencoderKLQwenImage.decode`
包一层时间戳就行，顺带把 tiling 设好：

```python
_orig = kl.AutoencoderKLQwenImage.decode
marks = []
def _decode(self, *a, **kw):
    self.use_tiling = True
    self.tile_sample_min_height = self.tile_sample_min_width = TILE
    stride = int(TILE * (1.0 - overlap))
    self.tile_sample_stride_height = self.tile_sample_stride_width = stride
    t0 = time.time()
    out = _orig(self, *a, **kw)
    marks.append(time.time() - t0)
    return out
kl.AutoencoderKLQwenImage.decode = _decode
```

`sum(marks)` 是解码总耗时，`generate_total - 解码` 就是去噪。
本仓库的 `cloud-gpu/jobs/krea2_timing_probe.py` 是可直接用的版本。

**动 tile 之前先量。** tile 变大/重叠变少确实能省时间，但会引入 tile 边界接缝；
解码占比低的时候，把 tile 从 384 调到 512 换来的几秒不值得冒画质风险。

### 实测结论（T4，848×1264，8 步，tile 384 / overlap 0.25）

| 环节 | 秒 | 占单张 |
|---|---|---|
| 下权重（24.5 GiB DiT + 8.3 GiB TE + VAE） | 212~283 | 一次性 |
| `load_dit`（fp8 量化 + 224 个 Linear 打补丁） | 105.3 | 一次性 |
| `load_te` / `load_vae` | 10.2 / 1.3 | 一次性 |
| block swap 布局（26 块） | 9.6 | 一次性 |
| **去噪（8 步）** | **530.0** | **98.3%** |
| **VAE 解码（含分块）** | **9.4** | **1.7%** |

**所以：解码只占 1.7%，tile 一点都不值得动。** 384/0.25 就留在那里，
不要为了 9 秒里的零头去冒接缝风险。想再快只能动**去噪**——降步数、
换更小分辨率、上更快硬件，或者继续靠批处理摊掉那 ~130 秒的一次性开销。

（`decode_total_s` 只有 9.4 s 反过来说明：分块解码本身非常便宜，
"清晰度靠分块"这个结论不是靠牺牲速度换来的。）

## 8 已知局限

LoRA 固定的是**角色形象与画风**，不固定**构图**。原图里洗衣机的位置、
篮子的摆法这类布局，每次生成都会变。要做到逐像素对位，需要 img2img 或
ControlNet 约束构图——musubi 的 Krea 2 工具链目前只有纯文生图。
