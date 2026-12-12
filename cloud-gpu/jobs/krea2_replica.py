#!/usr/bin/env python3
"""Krea 2 复刻 10 张「熊猫+小熊」插画（Kaggle T4）。

三步流水线，全部在本内核内完成：
  1. 用 Krea 2 Turbo 生成 **无文字** 的场景底图（768×768，seed 固定可复现）
  2. 把底图向底部延伸成目标竖版比例（先采样背景色做渐变填充，避免露出白边）
  3. PIL 叠加两个手绘风对话气泡 + 思源黑体加粗中文（模型画不好字，代码排版才稳）

产物：/kaggle/working/replica/*.jpg + replica_manifest.json（含每张的复刻时间、seed、耗时）。
"""

from __future__ import annotations

import json
import math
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
OUT = os.path.join("/kaggle/working", "replica")

FILES = {
    "dit_turbo": ("Comfy-Org/Krea-2", "diffusion_models/krea2_turbo_bf16.safetensors",
                  "krea2_turbo_bf16.safetensors", 26_283_332_608),
    "text_encoder": ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_4b_bf16.safetensors",
                     "qwen3vl_4b_bf16.safetensors", 8_875_719_384),
    "vae": ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors",
            "qwen_image_vae.safetensors", 253_806_246),
}

BLOCKS = int(os.environ.get("K2_BLOCKS_TO_SWAP", "26"))
SIZE = int(os.environ.get("K2_SIZE", "768"))
# 按目标长宽比生成，避免 768×768 硬拉成 768×1376 导致画面变形
RATIO_W = float(os.environ.get("K2_RATIO_W", "0.62"))
STEPS = int(os.environ.get("K2_STEPS", "8"))
# LoRA：留空则不挂（等于原版行为）。权重放 Hugging Face 才能跨内核复用，
# 因为每次 Kaggle 运行都是全新容器，/kaggle/working 不会保留。
LORA_MODE = os.environ.get("K2_LORA_MODE", "github").strip()   # github | hf | off
LORA_REPO = os.environ.get("K2_LORA_REPO", "").strip()
LORA_FILE = os.environ.get("K2_LORA_FILE", "bubu_lora_r32_448.safetensors").strip()
LORA_PATH = ""
LORA_MULT = float(os.environ.get("K2_LORA_MULT", "1.0"))
# VAE 分块解码的 tile 边长。必须小于目标边长才会触发 tiled_decode。
TILE = int(os.environ.get("K2_TILE", "384"))
# 场景集合：v2 = 原 10 张复刻；v3 = 5 张场景质量测试
SCENE_SET = os.environ.get("K2_SCENE_SET", "v2").strip()

# ---- v3 场景集：内联，因为 relay 只把脚本源码送进内核，同目录附属文件不会跟随 ----
PANDA_V3 = (
    "a chubby pure white panda character with dark brown round ears, small black dot eyes, "
    "pink cheek blush, open smiling mouth with tiny pink tongue, short stubby arms and legs"
)
BEAR_V3 = (
    "a chubby milk-brown bear character with round brown ears, small black dot eyes, "
    "yellow cheek blush, open smiling mouth with tiny pink tongue, "
    "short stubby arms and legs"
)
STYLE_V3 = (
    "flat vector illustration, cute chibi kawaii style, thick dark brown outlines, "
    "macaron pastel palette, soft flat colors, no gradients, no shading, clean lineart, "
    "children's picture book illustration, wholesome cozy mood, vertical composition, "
    "warm bright lighting, rich detailed background, clear depth layers, "
    "foreground middle ground and background, filled composition, lots of cozy props"
)
V3_SCENES = [
    (
        "201",
        "sunlit bakery morning",
        "848x1264",
        f"{PANDA_V3} holding a warm croissant with both stubby arms and blowing on it, "
        f"{BEAR_V3} standing on tiptoe reaching for a tray of bread on a high wooden shelf, "
        "cozy little bakery at morning: foreground a wicker basket brimming with round "
        "golden bread rolls and a checkered cloth, middle ground a wooden counter with "
        "stacked jars of jam and a small chalkboard, background shelves of baguettes and "
        "buns fading into a warm haze, tall window on the left pouring in slanted golden "
        "morning sunlight with visible dust motes, hanging pendant lamps, terracotta floor "
        "tiles, every shelf densely packed with pastries",
        "面包刚出炉！",
        "先咬一口！",
    ),
    (
        "202",
        "rainy window reading nook",
        "848x1264",
        f"{PANDA_V3} sitting cross legged on a thick knitted blanket hugging a big picture book, "
        f"{BEAR_V3} leaning on a cushion beside it holding a steaming mug with both arms, "
        "cozy reading nook on a rainy day: foreground a stack of picture books and a small "
        "potted succulent, middle ground a deep window seat with many cushions, background "
        "a large rain streaked window showing blurred pastel city buildings and drooping "
        "wet leaves, raindrops on the glass, soft grey blue daylight coming through the "
        "window, a string of warm fairy lights along the shelf, a mug of cocoa and a plate "
        "of cookies on a low stool",
        "雨声好好听",
        "故事更甜！",
    ),
    (
        "203",
        "flower shop watering",
        "848x1264",
        f"{PANDA_V3} holding a tiny watering can and tipping it over a pot of daisies, "
        f"{BEAR_V3} hugging a huge bouquet of pastel tulips that is taller than it, "
        "charming flower shop: foreground buckets overflowing with tulips daisies and "
        "babys breath on the floor, middle ground a wooden workbench with ribbon spools "
        "and brown paper wraps, background tall shelves of hanging plants and trailing "
        "vines fading into soft green haze, warm afternoon sun through a glass storefront "
        "casting long leaf shadows on the floor, a small black cat curled asleep on a "
        "stack of empty flower pots",
        "花开啦！",
        "送你一朵！",
    ),
    (
        "204",
        "bubble bath spa night",
        "848x1264",
        f"{PANDA_V3} sitting inside a round tub of fluffy white bubbles wearing a folded towel "
        f"on its head, {BEAR_V3} standing on a stool pouring from a tiny watering can into the "
        "bubbles, "
        "cozy bathroom at night: foreground a basket of rolled towels and a row of pastel "
        "bottles, middle ground a round tub with an overflowing bubble tower, background "
        "small tiled wall with a round mirror and a shelf of candles fading into warm haze, "
        "soft candlelight glowing from three candles, floating soap bubbles catching the "
        "light, a rubber duck on the tub rim, mint green tiles with cream grout, steam "
        "curling upward",
        "泡泡好多呀",
        "都是给你的",
    ),
    (
        "205",
        "star picnic on rooftop",
        "768x1376",
        f"{PANDA_V3} lying on its back on a picnic blanket pointing up at the sky, {BEAR_V3} sitting "
        "beside it holding a star shaped cookie up to the stars, "
        "rooftop picnic at night: foreground a wicker picnic basket with a thermos and two "
        "little cups and scattered star cookies, middle ground a checkered blanket with "
        "cushions and a small lantern, background a deep blue night sky full of stars and a "
        "large glowing crescent moon above distant pastel city rooftops with lit windows, "
        "warm lantern glow pooling on the blanket, string lights strung between two poles, "
        "a shooting star trail",
        "星星掉下来",
        "接住一颗！",
    ),
]

ONLY = os.environ.get("K2_ONLY", "")          # "121,124" 只跑指定编号
SKIP_GEN = os.environ.get("K2_SKIP_GEN", "0") == "1"   # 复用已有底图，只重排版

# ---- 角色与画风的共用提示词（见 KREA2/REPLICA_BRIEF.md 的角色圣经） ----
STYLE = (
    "flat vector illustration, cute chibi kawaii style, thick dark brown outlines, "
    "macaron pastel palette, soft flat colors, no gradients, no shading, clean lineart, "
    "children's picture book illustration, wholesome cozy mood, vertical composition, "
    "warm bright lighting"
)
PANDA = (
    "a chubby pure white panda character with dark brown round ears, small black dot eyes, "
    "pink cheek blush, open smiling mouth with tiny pink tongue, short stubby arms and legs"
)
BEAR = (
    "a chubby milk-brown bear character with round brown ears, small black dot eyes, "
    "yellow cheek blush, open smiling mouth with tiny pink tongue, "
    "short stubby arms and legs"
)
NO_TEXT = ("no text, no letters, no words, no speech bubbles, no captions, "
           "no watermark, no signature")

# 编号、场景描述（熊猫动作 / 小熊动作 / 环境）、目标尺寸、两段文案
SCENES = [
    ("121", "noisy washing machine", "768x1376",
     f"{PANDA} happily holding up a tangled ball of grey lint yarn, {BEAR} hugging a soft white "
     "cloud-like quilt, laundry room with a pastel washing machine, a pink detergent bottle, "
     "wicker baskets full of clothes, split pastel yellow and blue wall",
     "烦恼洗掉！", "快乐烘干！"),
    ("122", "cloud cotton candy", "768x1376",
     f"{PANDA} standing on a little light blue market cart holding a fluffy pale blue cotton "
     "candy on a stick, {BEAR} standing in front holding a kraft paper bag, bright blue sky with "
     "big fluffy pastel clouds, small rooftops below",
     "云朵能吃吗？", "先分我一口！"),
    ("123", "rainy delivery", "848x1264",
     f"{PANDA} peeking out of a cardboard delivery box on the floor, {BEAR} standing beside it "
     "holding a transparent umbrella, apartment hallway with pastel doors, a potted plant, "
     "cozy warm indoor light",
     "包裹下雨啦！", "小花猫喝饱啦！"),
    ("124", "bread pillow bakery", "848x1264",
     f"{PANDA} sleeping face down with its head resting on a big loaf of bread, {BEAR} wearing a "
     "checkered apron standing next to the bakery counter, warm bakery interior with bread "
     "shelves, jars and an oven",
     "枕头好香！", "那是面包呀！"),
    ("125", "courage gachapon", "848x1264",
     f"{PANDA} bending forward to catch a capsule toy from a big pastel gachapon machine full of "
     "white capsules, {BEAR} raising both arms cheering, mint green shop with triangle bunting "
     "flags and shop lights",
     "抽到什么？", "一颗勇气！"),
    ("126", "strawberry toy train", "848x1264",
     f"{PANDA} sitting in the front car of a small wooden toy train, {BEAR} sitting in the wagon "
     "behind, children's room with wooden tracks on the floor, building blocks, a toy car, "
     "a small green sofa",
     "开往哪里？", "开往开心！"),
    ("127", "moon charging station", "768x1376",
     f"{PANDA} hugging a pink heart-shaped pillow sitting on a crescent moon, {BEAR} holding a "
     "charging cable plug hopefully, starry night sky with soft purple clouds, distant city "
     "skyline, glowing stars",
     "月亮没电啦？", "让我充满爱！"),
    ("128", "rainbow repair shop", "848x1264",
     f"{PANDA} pulling a broken rainbow ribbon, {BEAR} holding a small awl and thread to mend it, "
     "craft shop interior with wall shelves of thread spools, buttons, ribbons and round "
     "scissors, wooden stools",
     "彩虹破啦！", "一起补好！"),
    ("129", "bubble submarine", "848x1264",
     f"{PANDA} driving a round glass bubble submarine with an antenna, {BEAR} swimming beside it, "
     "underwater scene with rising bubbles, a little yellow rubber duck, pale aqua background",
     "潜水出发！", "小鸭让路！"),
    ("130", "goodnight vending machine", "848x1264",
     f"{PANDA} hugging a pink heart, {BEAR} holding a paper bag, night city street with a "
     "twinkling star street lamp, a pastel vending machine on the right, purple blue night tones",
     "晚安多少钱？", "一个抱抱！"),
]


# ---------------------------------------------------------------- 工具
def patch_vae_tiling(repo, rec):
    """让 Qwen-Image VAE（Krea 2 复用）打开分块解码。

    根因：AutoencoderKLQwenImage.__init__ 写死 use_tiling = False，而
    tiled_decode 只在 use_tiling 为真且画面大于 tile 时才走。于是 848x1264
    解码会一次性分配整幅 latent->pixel 张量，T4 的 14.56 GiB 必 OOM ——
    历史上因此被误判成"硬件只支持 768"。

    类定义在 qwen_image_autoencoder_kl.py，但 load_vae 在 qwen_image_utils.py
    里 import 它，所以必须打在前者；两个文件都试一遍以防上游挪动位置。
    """
    wrapper_tpl = (
        "\n\n# ---- PATCHED_TILING: injected by krea2_replica.py ----\n"
        "_K2_TILE = __TILE__\n"
        "_k2_orig_decode = AutoencoderKLQwenImage.decode\n"
        "\n"
        "\n"
        "def _k2_decode(self, *a, **kw):\n"
        "    try:\n"
        "        self.use_tiling = True\n"
        "        self.tile_sample_min_height = _K2_TILE\n"
        "        self.tile_sample_min_width = _K2_TILE\n"
        "        self.tile_sample_stride_height = int(_K2_TILE * 0.75)\n"
        "        self.tile_sample_stride_width = int(_K2_TILE * 0.75)\n"
        "    except Exception:\n"
        "        pass\n"
        "    return _k2_orig_decode(self, *a, **kw)\n"
        "\n"
        "\n"
        "AutoencoderKLQwenImage.decode = _k2_decode\n"
    ).replace("__TILE__", str(TILE))

    cands = [
        os.path.join(repo, "src", "musubi_tuner", "qwen_image", "qwen_image_autoencoder_kl.py"),
        os.path.join(repo, "src", "musubi_tuner", "qwen_image", "qwen_image_utils.py"),
    ]
    done = []
    patched_any = False
    for path in cands:
        info = {"path": path}
        if not os.path.exists(path):
            info["error"] = "missing"
        else:
            src = open(path, encoding="utf-8").read()
            if "PATCHED_TILING" in src:
                info["already"] = True
                patched_any = True
            elif "class AutoencoderKLQwenImage" not in src:
                info["error"] = "class not in file"
            else:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(src.rstrip() + "\n" + wrapper_tpl)
                info["patched"] = True
                patched_any = True
        done.append(info)
    out = {"tile": TILE, "files": done, "applied": patched_any}
    rec.setdefault("patch", {})["vae_tiling"] = out
    print("[stage] PATCHED_TILING applied=%s tile=%s files=%s"
          % (patched_any, TILE, done), flush=True)
    return out


def fetch_lora_from_github(dest, rec):
    """从公开仓库的分片把 LoRA 拼回来。

    为什么不走 Release：沙箱到 uploads.github.com 的 TLS 被切断，469 MB
    资产传不上去，Release 里至今是空的。而 relay 已经把训练产物以 1.9 MiB
    分片提交进本仓库（公开可读），raw.githubusercontent.com 在内核里可达，
    所以直接按序号拉取拼接，再用 sha256 校验——不需要任何第三方存储。
    """
    import hashlib
    base = "https://raw.githubusercontent.com/shaohuawen03-cyber/rea/arena/c02e1a50-rea/cloud-gpu/results/krea2-lora-out9/"
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    hdrs = {"User-Agent": "arena-krea2"}
    if tok:
        hdrs["Authorization"] = f"token {tok}"
    expect_sha = os.environ.get("K2_LORA_SHA256", "").strip()
    h = hashlib.sha256()
    idx = 0
    total = 0
    with open(dest, "wb") as out:
        while True:
            name = "%s.part%03d" % (LORA_FILE, idx)
            url = base + name
            req = urllib.request.Request(url, headers=hdrs)
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    buf = r.read()
            except Exception as exc:  # noqa: BLE001
                if idx == 0:
                    raise RuntimeError("first part failed: %s" % exc) from exc
                break   # 后续 404 = 分片到头
            if not buf:
                break
            out.write(buf)
            h.update(buf)
            total += len(buf)
            idx += 1
    got = h.hexdigest()
    if expect_sha and got != expect_sha:
        raise RuntimeError("sha256 mismatch: %s != %s" % (got, expect_sha))
    return {"parts": idx, "bytes": total, "sha256": got,
            "sha256_verified": bool(expect_sha and got == expect_sha)}


def stage(rec: list, name: str, **extra) -> None:
    rec.append({"stage": name, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra})
    print(f"[stage] {name} {json.dumps(extra, ensure_ascii=False)}", flush=True)


def run(cmd, timeout=7200, cwd=None, env=None):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    return {"rc": p.returncode, "seconds": round(time.time() - t0, 1),
            "tail": ((p.stdout or "")[-2500:] + (p.stderr or "")[-2500:]).strip()}


def download(repo, filename, dest, approx):
    if approx and os.path.exists(dest) and os.path.getsize(dest) == approx:
        return {"skipped": True}
    # 带 token 时可以从私有/刚建的 repo 读；公开 repo 无需认证。
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    hdrs = {"User-Agent": "arena-krea2"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    req = urllib.request.Request(url, headers={**hdrs,
                                               **({"Range": f"bytes={have}-"} if have else {})})
    got = have
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if have else "wb") as f:
        while True:
            buf = r.read(8 << 20)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
    return {"bytes": got, "gib": round(got / 2**30, 2)}


# ---------------------------------------------------------------- 排版
# 字体以 base64 内联。relay 只把脚本源码本身送进内核，不会带上同目录的附属文件，
# 上一轮就是因此 10 张全部卡在 "中文字体缺失"。内联后没有任何路径依赖。
FONT_B64 = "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DlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlpsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmwABgAAAAAAAgAEAB4AJAAqFSQABgAAAAAAAwAEAAwAEgAYFRIAA/+oFQAAAwNQFPoAAf+IAAQGZgGYaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uaWNmYmljZnRpZGVvcm9tbmljZmJpY2Z0aWRlb3JvbW5pY2ZiaWNmdGlkZW9yb21uAmRERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpERkxUDlpjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxjeXJsDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxncmVrDmxoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlpoYW5pDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlprYW5hDlpsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmxsYXRuDmwABgAAAAAAAgAEAB4AJAAwADQABgAAAAAAAwAEAAwAEgAeACIAAwAgAAwAAwPIAAb/////gAAAAQAAAAEAeAPoAAAAHgAmABoAFgAhACEAIABGADcAQAArAD8ARQAfAB4AGwAXAB4AHgAeAFgAFAARAB8AHgAeABcAHgBHAF4AGgAeABsAIABgACIAHgBNACcAKABJACQAJAAZAIAAHgAjACAAHgAeAB8ALQAsAB4AIQAdAEIAeABoAB0AHwApACkAFwAbACAAGwAsAFgALgAlAEAAJAAcAFgAhAB+AIsAfgB+AIsAiwB+AIsAfwB+AIsBqQBOAAAAARAAAfT+DAAAC7j/BP9cC24AAAABAAAAAAAAAAAAAAAAAAE="
_FONT_PATH = os.path.join(WORK, "NotoSansSC-Bold-subset.ttf")


def ensure_font() -> str:
    """把内联字体解到磁盘，返回路径（幂等）。"""
    if os.path.exists(_FONT_PATH) and os.path.getsize(_FONT_PATH) > 20000:
        return _FONT_PATH
    import base64
    os.makedirs(WORK, exist_ok=True)
    if not FONT_B64 or FONT_B64.startswith("@@"):
        raise RuntimeError("内联字体数据缺失")
    with open(_FONT_PATH, "wb") as f:
        f.write(base64.b64decode(FONT_B64))
    return _FONT_PATH


def load_font(size: int):
    from PIL import ImageFont
    return ImageFont.truetype(ensure_font(), size)


def bubble(draw, xy, text, font, tail_dx=0, r=28, pad=(34, 24), fill=(255, 255, 255),
           outline=(74, 52, 42), ow=6):
    """圆角气泡 + 小尾巴。

    尾巴的画法：先画一个闭合三角（带粗描边），再用白填充的三角盖住它跟气泡
    相接的那条边。之前那版直接画两条线再叠多边形，结果描边把气泡底下切出一道
    缝，看起来像个破箭头。
    """
    x, y = xy
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    w, h = tw + pad[0] * 2, th + pad[1] * 2

    # 尾巴几何：从气泡底边中部向左下（tail_dx<0）或右下伸出去
    bx = x + w * 0.5 + tail_dx
    tip = (bx + (-34 if tail_dx <= 0 else 34), y + h + 34)
    tri = [(bx - 20, y + h - 3), (bx + 20, y + h - 3), tip]

    draw.polygon(tri, fill=fill, outline=outline)
    # 用 4 条线把三角的三边描出来（polygon 的 outline 只有 1px）
    for a, b in ((tri[0], tri[2]), (tri[2], tri[1])):
        draw.line([a, b], fill=outline, width=ow)
    # 盖掉三角与气泡相邻的那条边，让两者连成一体
    draw.polygon([(bx - 18, y + h - 6), (bx + 18, y + h - 6),
                  (tip[0] - 2, tip[1] + 3), (tip[0] + 2, tip[1] + 3)], fill=fill)

    draw.rounded_rectangle([x, y, x + w, y + h], radius=r, fill=fill, outline=outline, width=ow)
    # 气泡重画后再补一次白色三角根部，遮住圆角边
    draw.polygon([(bx - 15, y + h - ow - 1), (bx + 15, y + h - ow - 1),
                  (tip[0], tip[1] + 2)], fill=fill)
    draw.text((x + pad[0] - tb[0], y + pad[1] - tb[1]), text, font=font, fill=outline)
    return (x, y, x + w, y + h)


def compose(bottom_png: str, target: str, left_text: str, right_text: str, out_path: str) -> dict:
    """把生成的底图按目标比例裁切，再叠两个中文气泡。"""
    from PIL import Image, ImageDraw, ImageFilter

    W, H = (int(v) for v in target.split("x"))
    base = Image.open(bottom_png).convert("RGB")
    # 等比缩放到铺满目标画布，再居中裁切。
    # 旧做法是"铺满宽 + 底部补一条渐变"，目标比例比生成比例更高，补出来的渐变带
    # 与原图之间必然留一条硬接缝（121 的检查图上肉眼可见）。裁切没有任何接缝。
    scale = max(W / base.width, H / base.height)
    base = base.resize((max(W, int(base.width * scale + 0.5)),
                        max(H, int(base.height * scale + 0.5))), Image.LANCZOS)
    ox = (base.width - W) // 2
    oy = (base.height - H) // 2
    canvas = base.crop((ox, oy, ox + W, oy + H)).copy()

    # 2) 气泡：左上一个、右上一个，尾巴朝下指向角色
    d = ImageDraw.Draw(canvas)
    fs = max(26, int(W * 0.052))
    font = load_font(fs)
    bubble(d, (int(W * 0.045), int(H * 0.055)), left_text, font, tail_dx=-W * 0.06)
    bubble(d, (int(W * 0.485), int(H * 0.135)), right_text, font, tail_dx=+W * 0.06)

    canvas.save(out_path, "JPEG", quality=94, optimize=True)
    return {"path": os.path.basename(out_path), "size": [W, H],
            "bytes": os.path.getsize(out_path)}


# ---------------------------------------------------------------- 主流程
def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CKPT, exist_ok=True)
    rec: list = []
    report: dict = {"started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "config": {"size": SIZE, "steps": STEPS, "blocks_to_swap": BLOCKS}}

    if not os.path.isdir(REPO):
        r = run(["git", "clone", "--depth", "1",
                 "https://github.com/kohya-ss/musubi-tuner.git", REPO], timeout=900)
        stage(rec, "clone", rc=r["rc"])

    r = run([sys.executable, "-m", "pip", "install", "-q", "--no-input",
             "av", "einops", "toml", "voluptuous", "easydict",
             "transformers==5.17.0", "sentencepiece", "ftfy",
             "accelerate", "tqdm", "rich"], timeout=2400)
    stage(rec, "pip", rc=r["rc"])

    paths = {}
    if not SKIP_GEN:
        for key, (repo, fn, name, approx) in FILES.items():
            dest = os.path.join(CKPT, name)
            try:
                info = download(repo, fn, dest, approx)
                paths[key] = dest
                stage(rec, f"download {key}", **info)
            except Exception as exc:  # noqa: BLE001
                stage(rec, f"download {key} FAILED", error=str(exc)[:200])
        if len(paths) != 3:
            report["error"] = "weights incomplete"
            json.dump(report, open(os.path.join(OUT, "replica_manifest.json"), "w"), indent=2)
            return 1

    # 必须在任何 generate 子进程之前打补丁，否则 VAE 还是 use_tiling=False
    if not SKIP_GEN:
        patch_vae_tiling(REPO, report)

    # LoRA：优先从 Hugging Face 取（内核是全新容器，本地权重带不进来）
    global LORA_PATH
    if LORA_MODE == "github" and not SKIP_GEN:
        dest = os.path.join(CKPT, LORA_FILE)
        try:
            t0 = time.time()
            info = fetch_lora_from_github(dest, report)
            info["seconds"] = round(time.time() - t0, 1)
            LORA_PATH = dest
            stage(rec, "lora github", **info)
        except Exception as exc:  # noqa: BLE001
            report.setdefault("lora", {})["github_error"] = str(exc)[:300]
            stage(rec, "lora github FAILED", error=str(exc)[:300])
    elif LORA_REPO and not SKIP_GEN:
        dest = os.path.join(CKPT, LORA_FILE)
        try:
            info = download(LORA_REPO, LORA_FILE, dest, None)
            LORA_PATH = dest
            stage(rec, "lora download", **info)
        except Exception as exc:  # noqa: BLE001
            report.setdefault("lora", {})["download_error"] = str(exc)[:200]
            stage(rec, "lora download FAILED", error=str(exc)[:200])
    elif LORA_REPO:
        report.setdefault("lora", {})["skipped"] = "K2_SKIP_GEN=1"
    report.setdefault("lora", {}).update({"mode": LORA_MODE, "repo": LORA_REPO, "file": LORA_FILE,
                                          "multiplier": LORA_MULT,
                                          "loaded": bool(LORA_PATH)})

    gen_env = dict(os.environ)
    gen_env["PYTHONPATH"] = os.path.join(REPO, "src")
    gen_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    gen_script = os.path.join(REPO, "src", "musubi_tuner", "krea2_generate_image.py")
    # raw 图放 /kaggle/working：第二次运行是全新容器，/tmp 会被清空。
    raw_dir = os.path.join("/kaggle/working", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    want = {s.strip() for s in ONLY.split(",") if s.strip()}
    items = []
    scene_set = SCENE_SET
    if scene_set == "v3":
        # v3 场景测试：更密的布景、明确前中后景、方向光（见 scenes_v3 注释）
        active = V3_SCENES
    else:
        active = SCENES
    report["scene_set"] = scene_set
    report["scene_count"] = len(active)

    for num, slug, target, scene, left, right in active:
        if want and num not in want:
            continue
        prompt = f"{scene}, {STYLE}, {NO_TEXT}"
        item = {"num": num, "slug": slug, "target": target, "left": left, "right": right,
                "prompt": prompt}

        if not SKIP_GEN:
            # 原生分辨率直出：以前按 SIZE*SIZE 像素预算缩放，导致 848x1264 的图
            # 只能出 576x1024 再放大——线条和细节全糊。现在直接用目标尺寸。
            # 之前以为 768 是 T4 上限，其实是 VAE 没开 tiled_decode（见 patch_vae_tiling）。
            tw, th = (int(v) for v in target.split("x"))
            gw, gh = tw // 16 * 16, th // 16 * 16
            gw, gh = max(384, gw), max(384, gh)
            item["gen_size"] = [gw, gh]
            seed = 2000 + int(num)
            cmd = [sys.executable, gen_script, prompt,
                   "--dit", paths["dit_turbo"], "--vae", paths["vae"],
                   "--text_encoder", paths["text_encoder"],
                   "--steps", str(STEPS), "--guidance_scale", "1", "--mu", "1.15",
                   "--width", str(gw), "--height", str(gh),
                   "--attn_mode", "torch", "--seed", str(seed),
                   "--save_path", raw_dir,
                   "--fp8_scaled", "--blocks_to_swap", str(BLOCKS),
                   "--text_encoder_cpu", "--use_pinned_memory_for_block_swap",
                   "--block_swap_h2d_only", "--block_swap_ring_size", "1"]
            if LORA_PATH:
                cmd += ["--lora_weight", LORA_PATH, "--lora_multiplier", str(LORA_MULT)]
            t0 = time.time()
            r = run(cmd, timeout=5400, cwd=REPO, env=gen_env)
            item["gen_rc"] = r["rc"]
            item["gen_seconds"] = r["seconds"]
            item["seed"] = seed
            item["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            stage(rec, f"generate {num} {slug}", rc=r["rc"], seconds=r["seconds"])
            if r["rc"] != 0:
                item["gen_tail"] = r["tail"][-1200:]
                items.append(item)
                report["items"] = items
                json.dump(report, open(os.path.join(OUT, "replica_manifest.json"), "w"),
                          ensure_ascii=False, indent=2)
                continue
            # 找最新生成的 png
            pngs = sorted((os.path.join(raw_dir, f) for f in os.listdir(raw_dir)
                           if f.endswith(".png")), key=os.path.getmtime)
            item["raw_png"] = pngs[-1] if pngs else None

        # 排版
        try:
            raw = item.get("raw_png") or os.path.join(raw_dir, f"krea2_{num}.png")
            out_path = os.path.join(OUT, f"{num}_{slug}_K2复刻.jpg")
            item.update(compose(raw, item["target"], item["left"], item["right"], out_path))
            item["composed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        except Exception as exc:  # noqa: BLE001
            item["compose_error"] = f"{type(exc).__name__}: {exc}"
            item["compose_traceback"] = traceback.format_exc()[-800:]
        items.append(item)
        report["items"] = items
        json.dump(report, open(os.path.join(OUT, "replica_manifest.json"), "w"),
                  ensure_ascii=False, indent=2)

    report["stages"] = rec
    report["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["delivered"] = [i.get("path") for i in items if i.get("path")]
    with open(os.path.join(OUT, "replica_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"delivered": report["delivered"],
                      "total_seconds": sum(i.get("gen_seconds", 0) for i in items)},
                     ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise
