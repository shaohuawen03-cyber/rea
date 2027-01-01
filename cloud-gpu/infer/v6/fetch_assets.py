#!/usr/bin/env python3
"""Fetch and verify the released v6 weights.

    python fetch_assets.py --out v6_weights --tag v6.1-r5-20261130

Three asset groups are needed before a score can be produced, and the release
splits them across directories that are easy to get half-right:

    model/M{1,2,3}_seed{1,2,3}.pt        the heads
    features/biophys_scaler.joblib       the StandardScaler (1,439 bytes)
    SHA256SUMS.txt, export_manifest.json integrity + provenance

The scaler is the one that gets forgotten. Without it the 35 biophysical features
stay on raw units and M3 - the model that matters - receives inputs it never saw.
The release notes said it shipped; it did not, for the first publication (see
``jobs/backfill_release_scaler.py``), which is why this script treats its absence
as fatal rather than a warning.

Uses the GitHub API, so it works where ``upload/downloads`` blob storage is blocked
(the Arena sandbox reaches api.github.com but not the asset CDN). ``--token`` reads
``GITHUB_TOKEN`` by default; public releases need no auth.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO = "shaohuawen03-cyber/rea"
DEFAULT_TAG = "v6.1-r5-20261130"
NEEDED_PREFIXES = ("model/", "features/")


def api_get(url: str, token: str | None) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as fh:
        return json.load(fh)


def download(url: str, dest: Path, token: str | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"Accept": "application/octet-stream"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=300) as fh, open(tmp, "wb") as out:
        while chunk := fh.read(1 << 20):
            out.write(chunk)
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="v6_weights")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--token", default=os.environ.get("GITHUB_TOKEN"))
    ap.add_argument("--assets-only", action="store_true",
                    help="skip the loose files (manifest, sums) if unavailable")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    release = api_get(f"https://api.github.com/repos/{args.repo}/releases/tags/{args.tag}",
                      args.token)
    assets = release.get("assets", [])
    print(f"release {args.tag}: {len(assets)} assets")

    wanted = [a for a in assets
              if a["name"].startswith(NEEDED_PREFIXES)
              or a["name"] in ("SHA256SUMS.txt", "export_manifest.json")]

    got, failed = 0, []
    for asset in wanted:
        name = asset["name"]
        dest = out / name
        if dest.exists() and dest.stat().st_size == asset["size"]:
            print(f"  skip (present, size matches): {name}")
            continue
        try:
            download(asset["browser_download_url"], dest, args.token)
            size_ok = dest.stat().st_size == asset["size"]
            print(f"  {'ok  ' if size_ok else 'SIZE'} {name} {dest.stat().st_size:,} bytes")
            got += 1
            if not size_ok:
                failed.append(name)
        except Exception as exc:  # noqa: BLE001 - report, do not abort the batch
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
            failed.append(name)

    print(f"\ndownloaded {got}, failed {len(failed)}")
    if failed:
        print("failed:", ", ".join(failed))
        print("\nIf these are the model/*.pt files and the error mentions EOF, the CDN "
              "is unreachable from this host. Run the fetch on a GitHub runner "
              "(.github/workflows/weights-release.yml already has the pattern).")
        return 1

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dualamp_v6.checkpoint import verify_sha256sums

    report = verify_sha256sums(out)
    print(f"\nsha256: {len(report['ok'])} ok, {len(report['mismatch'])} mismatch, "
          f"{len(report['missing'])} missing")
    if report.get("error"):
        print(" ", report["error"])
    if report["mismatch"]:
        for m in report["mismatch"]:
            print(f"  MISMATCH {m}")
        return 1

    pt = sorted(out.glob("model/*.pt"))
    scaler = out / "features/biophys_scaler.joblib"
    print(f"\nmodel files : {len(pt)}")
    print(f"scaler      : {'present' if scaler.exists() else 'MISSING'}")
    if not pt or not scaler.exists():
        return 1
    print("\nready: python predict.py --fasta X --weights "
          f"{out}/model --scaler {scaler} --out-dir scores/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
