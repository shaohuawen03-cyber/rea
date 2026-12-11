#!/usr/bin/env python3
"""探针：验证 VAE 分块解码能否在 T4 上出原生高分辨率。

1024² 之前必 OOM，是因为 qwen_image_utils.load_vae 里 use_tiling 恒为 False，
VAE 一次性把整个 latent 解码成 3 通道大张量。VAE 自带 tiled_decode，打开即可。
这一个探针只跑 1 张，用最小代价确认可行性与耗时，再决定正式批量。
"""
from __future__ import annotations
import json, os, subprocess, sys, time

WORK = "/tmp/krea2"
CKPT = os.path.join(WORK, "models")
REPO = os.path.join(WORK, "musubi-tuner")
OUT = "/kaggle/working"
W = int(os.environ.get("K2_PROBE_W", "848"))
H = int(os.environ.get("K2_PROBE_H", "1264"))
TILE = int(os.environ.get("K2_TILE", "512"))

FILES = {
    "dit": ("Comfy-Org/Krea-2", "diffusion_models/krea2_turbo_bf16.safetensors",
            "krea2_turbo_bf16.safetensors", 26_283_332_608),
    "te": ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_4b_bf16.safetensors",
           "qwen3vl_4b_bf16.safetensors", 8_875_719_384),
    "vae": ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors",
            "qwen_image_vae.safetensors", 253_806_246),
}

# 运行时给 musubi 打补丁：VAE 一律开启分块解码。
PATCH = '''
import qwen_image_utils_patch as _p
'''

def run(cmd, timeout=5400, cwd=None, env=None):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    return {"rc": p.returncode, "seconds": round(time.time()-t0, 1),
            "tail": ((p.stdout or "")[-3000:] + (p.stderr or "")[-3000:]).strip()}

def download(repo, fn, dest, approx):
    import urllib.request
    if os.path.exists(dest) and os.path.getsize(dest) == approx:
        return {"skipped": True}
    url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    hdr = {"User-Agent": "arena-krea2"}
    if have: hdr["Range"] = f"bytes={have}-"
    got = have
    with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r, \
            open(dest, "ab" if have else "wb") as f:
        while True:
            b = r.read(8 << 20)
            if not b: break
            f.write(b); got += len(b)
    return {"gib": round(got/2**30, 2)}

def main():
    os.makedirs(CKPT, exist_ok=True)
    rep = {"started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "probe": {"width": W, "height": H, "tile": TILE}}
    if not os.path.isdir(REPO):
        run(["git","clone","--depth","1","https://github.com/kohya-ss/musubi-tuner.git",REPO], timeout=900)
    run([sys.executable,"-m","pip","install","-q","--no-input","av","einops","toml",
         "voluptuous","easydict","transformers==5.17.0","sentencepiece","ftfy",
         "accelerate","tqdm","rich"], timeout=2400)
    paths = {}
    for k,(repo,fn,name,ap) in FILES.items():
        d = os.path.join(CKPT,name)
        try:
            paths[k]=d; print(k, download(repo,fn,d,ap), flush=True)
        except Exception as e:
            print("fail",k,e, flush=True)
    if len(paths)!=3:
        rep["error"]="weights"; json.dump(rep,open(os.path.join(OUT,"krea2_probe.json"),"w"),indent=2); return 1

    # 打补丁：在 krea2_generate_image 里把 ae.use_tiling 打开
    gen = os.path.join(REPO,"src","musubi_tuner","krea2_generate_image.py")
    src = open(gen,encoding="utf-8").read()
    needle = "ae = ae.to(dtype=dtype).eval().requires_grad_(False)"
    if needle in src and "PATCHED_TILING" not in src:
        src = src.replace(needle, needle + """
    # PATCHED_TILING: VAE defaults to use_tiling=False, so a 848x1264 decode allocates
    # one giant 3-channel tensor and OOMs on a 14.56 GiB card. Enable tiled decode.
    try:
        ae.use_tiling = True
        ae.tile_sample_min_height = %d
        ae.tile_sample_min_width = %d
        ae.tile_sample_stride_height = int(%d * 0.75)
        ae.tile_sample_stride_width = int(%d * 0.75)
        logger.info(f"PATCHED_TILING: tiling on, tile %dx%d")
    except Exception as _e:
        logger.warning(f"PATCHED_TILING failed: {_e}")""" % (TILE,TILE,TILE,TILE,TILE,TILE))
        open(gen,"w",encoding="utf-8").write(src)
        rep["patch"]="applied"
    else:
        rep["patch"]="not-applied" if needle not in src else "already"

    env = dict(os.environ)
    env["PYTHONPATH"]=os.path.join(REPO,"src")
    env["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
    prompt = ("bubu_style illustration, a chubby white panda with a brown bow tie and pink cheeks "
              "holding a ball of lint yarn, a brown bear with yellow cheeks hugging a white quilt, "
              "pastel laundry room, flat vector, thick dark brown outlines, macaron pastel palette, "
              "no text")
    cmd=[sys.executable, gen, prompt,
         "--dit",paths["dit"],"--vae",paths["vae"],"--text_encoder",paths["te"],
         "--steps","8","--guidance_scale","1","--mu","1.15",
         "--width",str(W),"--height",str(H),
         "--attn_mode","torch","--seed","2121",
         "--save_path","/kaggle/working/probe",
         "--fp8_scaled","--blocks_to_swap","26","--text_encoder_cpu",
         "--use_pinned_memory_for_block_swap","--block_swap_h2d_only","--block_swap_ring_size","1"]
    r = run(cmd, timeout=5400, cwd=REPO, env=env)
    rep["run"]=r
    outd="/kaggle/working/probe"
    files=[]
    if os.path.isdir(outd):
        for f in sorted(os.listdir(outd)):
            full=os.path.join(outd,f); sz=os.path.getsize(full)
            files.append({"file":f,"bytes":sz})
            if sz <= 8*1024*1024:
                import shutil; shutil.copy2(full, os.path.join(OUT,f))
    rep["files"]=files
    rep["finished_at_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(rep,open(os.path.join(OUT,"krea2_probe.json"),"w"),indent=2)
    print(json.dumps({"rc":r["rc"],"seconds":r["seconds"],"files":files},indent=1), flush=True)
    return 0 if r["rc"]==0 else 1

if __name__=="__main__":
    sys.exit(main())
