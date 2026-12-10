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
    "pink cheek blush, tiny brown bow tie at the neck, short stubby arms and legs"
)
BEAR = (
    "a chubby milk-brown bear character with round brown ears, small black dot eyes, "
    "yellow cheek blush, open smiling mouth with tiny pink tongue, short stubby arms and legs"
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
def stage(rec: list, name: str, **extra) -> None:
    rec.append({"stage": name, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra})
    print(f"[stage] {name} {json.dumps(extra, ensure_ascii=False)}", flush=True)


def run(cmd, timeout=7200, cwd=None, env=None):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    return {"rc": p.returncode, "seconds": round(time.time() - t0, 1),
            "tail": ((p.stdout or "")[-2500:] + (p.stderr or "")[-2500:]).strip()}


def download(repo, filename, dest, approx):
    if os.path.exists(dest) and os.path.getsize(dest) == approx:
        return {"skipped": True}
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    req = urllib.request.Request(url, headers={"User-Agent": "arena-krea2",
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
def load_font(size: int):
    from PIL import ImageFont
    # 子集字体随仓库一起进内核（28 KB，只含本任务用到的 74 个字形）
    for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets",
                           "NotoSansSC-Bold-subset.ttf"),
              "/kaggle/working/assets/NotoSansSC-Bold-subset.ttf",
              "/tmp/fonts/NotoSansSC-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise RuntimeError("中文字体缺失：需要 NotoSansSC-Bold.ttf")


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


def compose(bottom_png: str, target: str, left: str, right: str, out_path: str) -> dict:
    """把 768×768 底图延展成竖版，再叠两个气泡。"""
    from PIL import Image, ImageDraw, ImageFilter

    W, H = (int(v) for v in target.split("x"))
    base = Image.open(bottom_png).convert("RGB")
    base = base.resize((W, int(round(base.height * W / base.width))), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H))

    if H >= base.height:
        # 原图铺在上面；下方余量用原图最后一行像素做竖向渐变，看不出接缝
        canvas.paste(base, (0, 0))
        if H > base.height:
            # 取底部左右两个角的主色，做竖向渐变；扁平矢量图里这比拉伸像素自然得多
            w, h = base.size
            lc = base.getpixel((3, h - 2))
            rc = base.getpixel((w - 4, h - 2))
            fillimg = Image.new("RGB", (W, H - base.height))
            fd = ImageDraw.Draw(fillimg)
            fh = H - base.height
            for yy in range(fh):
                t = yy / max(1, fh - 1)
                col = tuple(int(lc[i] + (rc[i] - lc[i]) * t) for i in range(3))
                fd.line([(0, yy), (W, yy)], fill=col)
            # 顶部 24 px 与原图做柔和混合，消掉硬接缝
            canvas.paste(fillimg, (0, base.height))
            band = canvas.crop((0, max(0, base.height - 24), W, base.height + 24))
            canvas.paste(band.filter(ImageFilter.GaussianBlur(8)), (0, max(0, base.height - 24)))
    else:
        canvas.paste(base.crop((0, 0, W, H)), (0, 0))

    # 2) 气泡：左上一个、右上一个，尾巴朝下指向角色
    d = ImageDraw.Draw(canvas)
    fs = max(26, int(W * 0.052))
    font = load_font(fs)
    bubble(d, (int(W * 0.045), int(H * 0.055)), left, font, tail_dx=-W * 0.06)
    bubble(d, (int(W * 0.485), int(H * 0.135)), right, font, tail_dx=+W * 0.06)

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

    gen_env = dict(os.environ)
    gen_env["PYTHONPATH"] = os.path.join(REPO, "src")
    gen_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    gen_script = os.path.join(REPO, "src", "musubi_tuner", "krea2_generate_image.py")
    raw_dir = os.path.join(WORK, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    want = {s.strip() for s in ONLY.split(",") if s.strip()}
    items = []
    for num, slug, target, scene, left, right in SCENES:
        if want and num not in want:
            continue
        prompt = f"{scene}, {STYLE}, {NO_TEXT}"
        item = {"num": num, "slug": slug, "target": target, "left": left, "right": right,
                "prompt": prompt}

        if not SKIP_GEN:
            # Krea 2 的宽高需为 16 的倍数；T4 上把总像素压在 768*768 附近
            tw, th = (int(v) for v in target.split("x"))
            if th > tw:
                gw = int(round(math.sqrt(SIZE * SIZE * tw / th) / 16) * 16)
                gh = int(round(gw * th / tw / 16) * 16)
            else:
                gh = int(round(math.sqrt(SIZE * SIZE * th / tw) / 16) * 16)
                gw = int(round(gh * tw / th / 16) * 16)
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
