#!/usr/bin/env python3
"""把已训练好的 LoRA 权重切成 relay 能回传的分片。

为什么需要它：rank32 全层 LoRA 是 ~469 MB，而 relay 只 commit <=2 MiB 的文件，
输出目录里没有权重就是因为这个。重训要 2 小时，而权重在 Kaggle 的
/kaggle/working 里已经存在——直接起个新内核把它切块即可。

分片命名 <name>.partNNN，回仓库后：
    cat bubu_lora_r32_448.safetensors.part* > bubu_lora_r32_448.safetensors
    sha256sum -c bubu_lora_r32_448.safetensors.sha256
"""

from __future__ import annotations

import hashlib
import json
import os
import time

OUT = "/kaggle/working"
CHUNK = int(1.9 * 1024 * 1024)          # 每片 < 2 MiB 的 relay 限额
MAX_CHUNKS = int(os.environ.get("K2_MAX_CHUNKS", "600"))  # 安全上限，防意外爆库

# 训练脚本把权重写在 /krea2/lora_out，内核结束后 /tmp 可能已清空，
# 所以按顺序找几个可能的位置。
CANDIDATES = [
    "/tmp/krea2/lora_out",
    "/kaggle/working",
    "/kaggle/working/lora_out",
]


def find_weights() -> list[str]:
    found = []
    for root in CANDIDATES:
        if not os.path.isdir(root):
            continue
        for fn in os.listdir(root):
            if fn.endswith(".safetensors") and fn not in found:
                found.append(os.path.join(root, fn))
    return found


def main() -> int:
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report = {"started_at_utc": started, "candidates": CANDIDATES}
    srcs = find_weights()
    report["found"] = srcs

    if not srcs:
        # 列出实际有什么，方便判断路径
        seen = {}
        for root in ("/kaggle/working", "/tmp"):
            if os.path.isdir(root):
                for dirpath, _dirs, files in os.walk(root):
                    for fn in files:
                        if fn.endswith(".safetensors") or "lora" in fn.lower():
                            full = os.path.join(dirpath, fn)
                            try:
                                seen[full] = os.path.getsize(full)
                            except OSError:
                                pass
                    if len(seen) > 40:
                        break
        report["scan"] = seen
        report["error"] = "no .safetensors found"
        json.dump(report, open(os.path.join(OUT, "lora_chunk.json"), "w"), indent=2)
        print(json.dumps(report, indent=1)[:2500], flush=True)
        return 1

    produced = []
    for src in srcs:
        fn = os.path.basename(src)
        size = os.path.getsize(src)
        if size <= CHUNK:
            import shutil
            shutil.copy2(src, os.path.join(OUT, fn))
            produced.append({"file": fn, "bytes": size, "chunks": 1})
            continue
        if size // CHUNK > MAX_CHUNKS:
            produced.append({"file": fn, "bytes": size, "skipped": "too many chunks"})
            continue
        h = hashlib.sha256()
        parts = 0
        with open(src, "rb") as f:
            idx = 0
            while True:
                buf = f.read(CHUNK)
                if not buf:
                    break
                h.update(buf)
                name = "%s.part%03d" % (fn, idx)
                with open(os.path.join(OUT, name), "wb") as g:
                    g.write(buf)
                parts += 1
                idx += 1
        digest = h.hexdigest()
        with open(os.path.join(OUT, fn + ".sha256"), "w", encoding="utf-8") as g:
            g.write("%s  %s\n" % (digest, fn))
        produced.append({"file": fn, "bytes": size, "chunks": parts, "sha256": digest})
        print("chunked %s -> %d parts, sha256=%s" % (fn, parts, digest[:16]), flush=True)

    report["produced"] = produced
    report["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(report, open(os.path.join(OUT, "lora_chunk.json"), "w"), indent=2)
    print(json.dumps(produced, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
