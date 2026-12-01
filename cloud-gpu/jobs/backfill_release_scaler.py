#!/usr/bin/env python3
"""Backfill biophys_scaler.joblib into an already-published release.

Why this exists: the individual-mode publish in weights-release.yml iterated model/*.pt
only, so features/biophys_scaler.joblib was never uploaded - while the release notes said
it was. The 35 biophysical features are meaningless without the mean/scale they were fitted
with, so that release could not actually be run. This job uploads the scaler that the
training run produced (committed in results/) to the existing tag.

Uploads must happen from a runner: uploads.github.com is not reachable from the Arena
sandbox, only github.com and api.github.com are.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
REPO = "https://github.com/shaohuawen03-cyber/rea.git"
BRANCH = os.environ.get("REA_BRANCH", "arena/85a1409e-rea")
TAG = os.environ.get("RELEASE_TAG", "v6.0-r5-20261130")
RUN_DIR = os.environ.get("RUN_RESULTS_DIR",
                         "cloud-gpu/results/dualamp-v6-r5-20261130-f56")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    rep = {"stage": "backfill_release_scaler", "tag": TAG}
    tmp = Path("/tmp/bf")
    try:
        subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO,
                        str(tmp / "rea")], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        src = tmp / "rea" / RUN_DIR / "features_biophys_scaler.joblib"
        if not src.exists():
            raise RuntimeError(f"scaler not found at {RUN_DIR}")
        rep["scaler_sha256"] = sha(src)
        rep["scaler_bytes"] = src.stat().st_size

        # gh uploads under the asset name given by SRC#NAME; the eval job looks for
        # *scaler*.joblib, so the plain name is what matters.
        cmd = ["gh", "release", "upload", TAG, str(src), "--clobber",
               "--repo", "shaohuawen03-cyber/rea"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        rep["upload_rc"] = p.returncode
        rep["upload_out"] = (p.stdout or p.stderr)[-800:]
        if p.returncode != 0:
            raise RuntimeError(f"upload failed: {(p.stderr or p.stdout)[:300]}")

        v = subprocess.run(["gh", "release", "view", TAG, "--repo",
                            "shaohuawen03-cyber/rea", "--json", "assets"],
                           capture_output=True, text=True, check=True)
        assets = json.loads(v.stdout)["assets"]
        rep["assets"] = {a["name"]: a["size"] for a in assets}
        rep["scaler_present"] = any("scaler" in a["name"] for a in assets)
        if not rep["scaler_present"]:
            raise RuntimeError("scaler absent from the release after upload")
        rep["status"] = "BACKFILLED"
    except Exception as exc:  # noqa: BLE001
        rep["status"] = "FAILED"
        rep["error"] = str(exc)[:500]
    (OUT / "backfill_report.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return 0 if rep["status"] == "BACKFILLED" else 1


if __name__ == "__main__":
    sys.exit(main())
