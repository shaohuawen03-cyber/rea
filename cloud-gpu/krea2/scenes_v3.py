#!/usr/bin/env python3
"""v3 场景测试：5 张可爱治愈场景，专攻场景质量与清晰度。

v2 的图角色 IP 已经稳了，问题转到**场景**：
- 背景偏平、缺景深，物件像贴在一个平面上
- 道具密度不够，画面空
- 光照是均光的，没有氛围

这一版的办法：
1. 每个场景明确写出**前/中/后三层**，强迫模型分层布局
2. 加焦点光或窗光，给出明确方向光
3. 道具写"成组"而不是"单件"（一篮橙子、一排罐子）
4. 提示词加"布景丰富、层次分明"类描述
5. 保持角色描述逐字不变（skill 第 1 节定稿）

沿用 v2 已证明的链路：LoRA + 原生尺寸 + VAE 分块解码。
"""

from __future__ import annotations

import os

# ---- 角色设定：与 v2 逐字一致，勿改（改了 LoRA 效果会掉）----
PANDA = (
    "a chubby pure white panda character with dark brown round ears, small black dot eyes, "
    "pink cheek blush, open smiling mouth with tiny pink tongue, short stubby arms and legs"
)
BEAR = (
    "a chubby milk-brown bear character with round brown ears, small black dot eyes, "
    "yellow cheek blush, open smiling mouth with tiny pink tongue, "
    "short stubby arms and legs"
)

STYLE = (
    "flat vector illustration, cute chibi kawaii style, thick dark brown outlines, "
    "macaron pastel palette, soft flat colors, no gradients, no shading, clean lineart, "
    "children's picture book illustration, wholesome cozy mood, vertical composition, "
    "warm bright lighting, rich detailed background, clear depth layers, "
    "foreground middle ground and background, filled composition, lots of cozy props"
)

NO_TEXT = (
    "no text, no letters, no words, no speech bubbles, no captions, "
    "no watermark, no signature"
)

# 编号、slug、尺寸、场景描述、左文案、右文案
V3_SCENES = [
    (
        "201",
        "sunlit bakery morning",
        "848x1264",
        f"{PANDA} holding a warm croissant with both stubby arms and blowing on it, "
        f"{BEAR} standing on tiptoe reaching for a tray of bread on a high wooden shelf, "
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
        f"{PANDA} sitting cross legged on a thick knitted blanket hugging a big picture book, "
        f"{BEAR} leaning on a cushion beside it holding a steaming mug with both arms, "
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
        f"{PANDA} holding a tiny watering can and tipping it over a pot of daisies, "
        f"{BEAR} hugging a huge bouquet of pastel tulips that is taller than it, "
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
        f"{PANDA} sitting inside a round tub of fluffy white bubbles wearing a folded towel "
        f"on its head, {BEAR} standing on a stool pouring from a tiny watering can into the "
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
        f"{PANDA} lying on its back on a picnic blanket pointing up at the sky, {BEAR} sitting "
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


def build_prompts():
    out = []
    for num, slug, size, scene, left, right in V3_SCENES:
        out.append({
            "num": num,
            "slug": slug,
            "size": size,
            "left": left,
            "right": right,
            "prompt": f"{scene}, {STYLE}, {NO_TEXT}",
        })
    return out


if __name__ == "__main__":
    import json
    ps = build_prompts()
    print(json.dumps(ps, ensure_ascii=False, indent=1)[:1500])
    print("\n%d scenes, avg prompt len %d" % (
        len(ps), sum(len(p["prompt"]) for p in ps) // len(ps)))
    for p in ps:
        print(" ", p["num"], p["size"], len(p["prompt"]), "chars")
