#!/usr/bin/env python3
"""Score a candidate FASTA with the published v6 weights - the AD project's stage 2.

What this is for
----------------
Stage 1 is Ma's three-vote filter, which took a 160M-unique sORF set down to
12,665,622 sequences at unanimity. This job adds the heterogeneous arm: M1/M2/M3,
each with 3 seeds, scored on every surviving sequence, so the thesis can ask whether
a fourth, architecturally different model changes the answer.

Why the pilot exists
--------------------
A full pass is estimated at ~3 ms/sequence, i.e. roughly 10-11 GPU-hours against a
16.77 h quota. That estimate has never been measured on this exact data. So the job
runs a 20,000-sequence pilot first and refuses to continue unless the projected time
fits: burning ten hours to discover the projection was 2x optimistic leaves nothing
for the differential analysis, and the failure is silent until the quota is gone.
`--pilot-only` stops after the pilot and reports measured throughput.

Why it can be trusted to score the real thing
---------------------------------------------
The job does not reimplement feature extraction. It uses `cloud-gpu/infer/v6`, which
vendors the architecture and the 35-dim biophysical block from leanrea and is pinned
by `selftest.py` (25 checks, including that a rebuilt M3 checkpoint lands within
0.06% of the released 2,033,511-byte file). Before scoring anything, the job runs
that self-test and refuses to continue if it fails - a weights/architecture mismatch
would otherwise show up as a plausible-looking score distribution.

Env
---
  V6V_INPUT          path to the candidate FASTA (.gz ok). If unset, looks in
                     /kaggle/input for a single *.fasta / *.fa / *.fasta.gz
  V6V_DRIVE_ID       alternative: Google Drive file id to fetch with gdown
  V6V_URL            alternative: any HTTP(S) URL the kernel can reach; fetched with
                     urllib and checked against V6V_SHA256 when that is set
  V6V_RELEASE_TAG    default v6.1-r5-20261130
  V6V_PILOT_N        pilot size (default 20000)
  V6V_PILOT_ONLY     "1" to stop after the pilot
  V6V_BUDGET_HOURS   abort the full pass if the pilot projects beyond this (default 12)
  V6V_LIMIT          cap the full pass at N sequences (for a partial deliverable)
  REA_BRANCH         repo branch holding cloud-gpu/infer/v6
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO = "https://github.com/shaohuawen03-cyber/rea.git"
BRANCH = os.environ.get("REA_BRANCH", "arena/85a1409e-rea")
TAG = os.environ.get("V6V_RELEASE_TAG", "v6.1-r5-20261130")
EXPECTED_PT = 9

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[v6v {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, **kw):
    kw.setdefault("check", True)
    kw.setdefault("text", True)
    kw.setdefault("stdout", subprocess.PIPE)
    kw.setdefault("stderr", subprocess.STDOUT)
    return subprocess.run(cmd, **kw)


def fetch_release(tag: str, dest: Path) -> None:
    """Fetch the release assets without assuming a tool that is not there.

    `gh` is on a workstation, not in a Kaggle image. The unauthenticated GitHub API
    is the path that actually works inside a kernel, and the repo is public, so no
    token is needed. `gh` is still tried first because it is one call when present.
    """
    dest.mkdir(parents=True, exist_ok=True)
    slug = REPO.removesuffix(".git").split("github.com/")[-1]
    if shutil.which("gh"):
        p = run(["gh", "release", "download", tag, "--repo", slug, "--dir", str(dest)],
                check=False)
        if p.returncode == 0 and any(dest.iterdir()):
            log(f"release {tag} fetched with gh")
            return

    import json as _json
    import urllib.request
    api = f"https://api.github.com/repos/{slug}/releases/tags/{tag}"
    req = urllib.request.Request(api, headers={
        "Accept": "application/vnd.github+json", "User-Agent": "v6v-predict"})
    with urllib.request.urlopen(req, timeout=120) as r:
        meta = _json.load(r)
    assets = meta.get("assets") or []
    if not assets:
        raise RuntimeError(f"release {tag} in {slug} has no assets")
    for a in assets:
        name, url = a["name"], a["browser_download_url"]
        out = dest / name
        with urllib.request.urlopen(url, timeout=600) as src, open(out, "wb") as fh:
            shutil.copyfileobj(src, fh, 1 << 20)
        got = out.stat().st_size
        if a.get("size") and got != a["size"]:
            raise RuntimeError(f"{name}: downloaded {got:,} bytes, expected {a['size']:,}")
        log(f"  {name}  {got:,} B")


def python_with_deps(mods: str = "torch,numpy") -> str:
    """Return an interpreter that can import the stack, and say which one it picked.

    A Kaggle image ships more than one Python - /usr/bin and /usr/local both exist and
    they do not share site-packages. `pip` and `sys.executable` therefore need not be
    the same interpreter, which is how the self-test died with a bare "exit status 1"
    on a machine where torch was installed and importable.
    """
    cands = [sys.executable, shutil.which("python3") or "", "/usr/local/bin/python3",
             "/opt/conda/bin/python3", "/usr/bin/python3"]
    seen, tried = [], set()
    for c in cands:
        if not c or c in tried or not Path(c).exists():
            continue
        tried.add(c)
        r = run([c, "-c", f"import {mods}"], check=False)
        seen.append(f"{c}={'ok' if r.returncode == 0 else 'no'}")
        if r.returncode == 0:
            log("interpreters: " + " ".join(seen))
            if c != sys.executable:
                log(f"using {c} instead of {sys.executable}: it has the stack")
            return c
    log("interpreters: " + " ".join(seen) + f" - none imports {mods}")
    return sys.executable


# What the scoring path actually imports. `esm` is fair-esm; `Bio` is biopython, which
# biophys.py needs for the instability index and which no Kaggle image ships by default.
REQUIRED_MODULES = [("torch", "torch"), ("numpy", "numpy"), ("joblib", "joblib"),
                    ("esm", "fair-esm"), ("Bio", "biopython")]


def ensure_modules(py: str) -> list[str]:
    """Install whatever the chosen interpreter cannot import, then say what is still missing."""
    missing = [pkg for mod, pkg in REQUIRED_MODULES
               if run([py, "-c", f"import {mod}"], check=False).returncode != 0]
    if not missing:
        log("dependencies: all present for " + py)
        return []
    log("installing into " + py + ": " + ", ".join(missing))
    r = run([py, "-m", "pip", "install", "-q", "--no-input", *missing], check=False)
    if r.returncode != 0:
        log("pip said: " + (r.stdout or "")[-1200:])
    return [pkg for mod, pkg in REQUIRED_MODULES
            if run([py, "-c", f"import {mod}"], check=False).returncode != 0]


def calibrate(py: str, infer_dir: Path, fasta: Path, rel: Path, scaler: Path,
              n: int, tmp: Path, report: dict) -> int:
    """Time a small sample in each length band instead of extrapolating from the head.

    The pilot scored 20,000 sequences at 3.05 ms each and projected 10.7 h for the file.
    Those were the *first* 20,000 records, and ESM-2 cost grows with length, so that
    projection is a floor. This measures the bands the file actually contains.
    """
    probe = int(os.environ.get("V6V_CALIBRATE_N", "3000"))
    # head twice on purpose: if only the *second* invocation of predict.py fails, the
    # cause is process/cache state, not the offset - and the offset was the first suspect.
    bands = [("head", 0), ("head_again", 0), ("band2", int(n * 0.47)),
             ("band3", int(n * 0.90)), ("tail", int(n * 0.98))]
    rows = {}
    for name, off in bands:
        d = tmp / f"cal_{name}"
        t0 = time.time()
        p = run([py, str(infer_dir / "predict.py"), "--fasta", str(fasta),
                 "--weights", str(rel), "--scaler", str(scaler), "--out-dir", str(d),
                 "--device", "cuda", "--batch-size", "256", "--limit", str(probe),
                 "--offset", str(off), "--compact", "--no-verify-sums"], check=False)
        secs = time.time() - t0
        # publish the child's whole output: the summary is too short to debug from
        (OUT / f"cal_{name}.log").write_text(p.stdout or "")
        if p.returncode != 0:
            rows[name] = {"offset": off, "error": (p.stdout or "")[-4000:]}
            log(f"calibrate {name}: FAILED - full output in cal_{name}.log")
            continue
        import gzip
        import csv
        lens = []
        for f in sorted(d.glob("part-*.csv.gz")):
            with gzip.open(f, "rt") as fh:
                for row in csv.DictReader(fh):
                    lens.append(int(row["length"]))
        lens.sort()
        k = max(len(lens), 1)
        med = lens[len(lens) // 2] if lens else 0
        ms = secs * 1000.0 / k
        # predict.py prints its own throughput, which excludes model load; prefer it,
        # because a 1,200-sequence wall clock is mostly startup and says nothing useful
        import re
        m = re.search(r"(\d+) seq/s", p.stdout or "")
        inner_ms = round(1000.0 / int(m.group(1)), 3) if m else None
        rows[name] = {"offset": off, "n": len(lens), "seconds": round(secs, 1),
                      "seq_per_s_reported": int(m.group(1)) if m else None,
                      "ms_per_sequence_warm": inner_ms,
                      "median_length": med, "max_length": lens[-1] if lens else 0,
                      "ms_per_sequence": round(ms, 3),
                      "projected_hours_for_this_band":
                          round(ms * int(n / len(bands)) / 3.6e6, 2)}
        log(f"calibrate {name}: off {off:,} | median len {med} | wall {ms:.2f} ms/seq"
            f" | warm {inner_ms} ms/seq")
    report["calibration"] = rows
    total = sum(v.get("projected_hours_for_this_band", 0) for v in rows.values())
    report["calibration_projected_full_hours"] = round(total, 2)
    log(f"calibration: full pass ~{total:.1f} h (bands equally weighted)")
    report["status"] = "CALIBRATED"
    return 0


def run_shard(py: str, infer_dir: Path, fasta: Path, rel: Path, scaler: Path,
              n: int, tmp: Path, report: dict, index: int) -> int:
    """Score one contiguous slice on its own, so a 12 h kernel cap cannot swallow the run."""
    size = int(os.environ.get("V6V_SHARD_SIZE", "0") or "0")
    if size <= 0:
        raise RuntimeError("V6V_SHARD_INDEX needs V6V_SHARD_SIZE to know the slice")
    offset = index * size
    limit = max(0, min(size, n - offset))
    report["shard"] = {"index": index, "offset": offset, "limit": limit, "of": n}
    if limit == 0:
        report["status"] = "SHARD_EMPTY"
        log(f"shard {index}: offset {offset:,} is past the end of {n:,}")
        return 0
    log(f"shard {index}: records {offset:,}..{offset + limit:,} of {n:,}")
    out_dir = tmp / f"scores_s{index}"
    t0 = time.time()
    p = run([py, str(infer_dir / "predict.py"), "--fasta", str(fasta),
             "--weights", str(rel), "--scaler", str(scaler), "--out-dir", str(out_dir),
             "--device", "cuda", "--batch-size", "256", "--offset", str(offset),
             "--limit", str(limit), "--no-verify-sums"], check=False)
    secs = time.time() - t0
    if p.returncode != 0:
        report["error"] = (p.stdout or "")[-3000:]
        raise RuntimeError(f"shard {index} failed:\n{(p.stdout or '')[-3000:]}")
    wrote, inventory, total = 0, [], 0
    for part in sorted(out_dir.glob("part-*.csv.gz")):
        dst = OUT / f"part-s{index:02d}-{part.name.split('-', 1)[-1]}"
        shutil.copy2(part, dst)
        digest = hashlib.sha256(dst.read_bytes()).hexdigest()
        inventory.append({"file": dst.name, "bytes": dst.stat().st_size,
                          "sha256": digest})
        total += dst.stat().st_size
        wrote += 1
    if wrote == 0:
        raise RuntimeError(f"shard {index} scored but produced no part files in {out_dir}")
    man = json.loads((out_dir / "run_manifest.json").read_text())
    shutil.copy2(out_dir / "run_manifest.json", OUT / f"run_manifest_s{index:02d}.json")
    report["shard"].update({"seconds": round(secs, 1), "parts": wrote,
                            "parts_bytes": total, "part_files": inventory,
                            "totals": man["totals"],
                            "ms_per_sequence": round(secs * 1000 / max(limit, 1), 3)})
    report["status"] = "OK"
    log(f"shard {index} done: {man['totals']} in {secs/3600:.2f} h ({wrote} part(s))")
    return 0


def find_input() -> Path | None:
    explicit = os.environ.get("V6V_INPUT")
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    roots = [Path("/kaggle/input"), Path("/kaggle/working/input")]
    for root in roots:
        if not root.exists():
            continue
        for pattern in ("**/*.fasta.gz", "**/*.fasta", "**/*.fa.gz", "**/*.fa"):
            hits = sorted(root.glob(pattern))
            if hits:
                return hits[0]
    return None


def count_records(path: Path) -> int:
    opener = (lambda: __import__("gzip").open(path, "rt", errors="replace")) \
        if path.suffix == ".gz" else (lambda: open(path, "r", errors="replace"))
    n = 0
    with opener() as fh:
        for line in fh:
            if line.startswith(">"):
                n += 1
    return n


def main() -> int:
    started = time.time()
    report: dict = {"stage": "v6_predict_three_vote", "status": "RUNNING",
                    "release_tag": TAG, "started_utc":
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = Path(tempfile.mkdtemp(prefix="v6v-", dir="/tmp"))
    try:
        # ------------------------------------------------------------- code
        repo = tmp / "rea"
        run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(repo)],
            stdout=subprocess.DEVNULL)
        report["code_commit"] = run(["git", "-C", str(repo), "rev-parse", "HEAD"]
                                    ).stdout.strip()
        infer_dir = repo / "cloud-gpu/infer/v6"
        if not (infer_dir / "predict.py").exists():
            raise RuntimeError(f"inference package missing at {infer_dir}")
        log(f"code at {report['code_commit'][:12]}")

        # ---------------------------------------------------------- weights
        rel = tmp / "rel"
        fetch_release(TAG, rel)
        pts = sorted(rel.glob("*.pt"))
        if len(pts) != EXPECTED_PT:
            raise RuntimeError(f"expected {EXPECTED_PT} checkpoints in {TAG}, "
                               f"found {len(pts)}: {[p.name for p in pts]}")
        scaler = next(iter(rel.glob("*biophys_scaler*.joblib")), None)
        if scaler is None:
            raise RuntimeError(
                "biophys_scaler.joblib missing from the release; M3 cannot be scored "
                "without it (see jobs/backfill_release_scaler.py)")
        report["weights"] = [{"file": p.name, "bytes": p.stat().st_size} for p in pts]
        report["scaler_bytes"] = scaler.stat().st_size
        log(f"{len(pts)} checkpoints + scaler ({scaler.stat().st_size} B)")

        # ------------------------------------------------------- self-test
        # Pick the interpreter that actually holds the stack before asking it to work.
        py = python_with_deps("torch,numpy")
        still = ensure_modules(py)
        if still:
            raise RuntimeError(f"{py} cannot import {', '.join(still)} even after pip; "
                               f"the image may block installs")
        report["python"] = py

        st = run([py, str(infer_dir / "selftest.py")], check=False)
        out = (st.stdout or "") + (st.stderr or "")
        if st.returncode != 0:
            # Keep the child's own words. "returned non-zero exit status 1" with the
            # output thrown away is a failure that cannot be acted on.
            report["selftest_output_tail"] = out[-3000:]
            raise RuntimeError("inference self-test failed:\n" + out[-3000:])
        tail = [ln for ln in out.strip().splitlines() if ln.strip()]
        report["selftest_tail"] = tail[-1] if tail else ""
        log(f"self-test: {report['selftest_tail']}")
        report["esm_present"] = True
        if not report["esm_present"]:
            raise RuntimeError("fair-esm unavailable: cannot compute ESM-2 features")

        # ----------------------------------------------------------- input
        fasta = find_input()
        drive_id = os.environ.get("V6V_DRIVE_ID")
        url = os.environ.get("V6V_URL")
        if fasta is None and url:
            # last resort and the most general: anything the kernel can reach over
            # HTTP. The checksum is optional but verified when supplied, because a
            # truncated 168 MB download would otherwise surface as a short file
            # count twenty minutes later.
            import urllib.request
            target = tmp / "input.fasta.gz"
            log(f"fetching {url}")
            with urllib.request.urlopen(url, timeout=600) as resp, open(target, "wb") as out:
                shutil.copyfileobj(resp, out)
            want = os.environ.get("V6V_SHA256")
            if want:
                got = hashlib.sha256()
                with open(target, "rb") as fh:
                    for block in iter(lambda: fh.read(1 << 20), b""):
                        got.update(block)
                if got.hexdigest().lower() != want.lower():
                    raise RuntimeError(f"sha256 mismatch: {got.hexdigest()} != {want}")
                report["input_sha256"] = got.hexdigest()
                log(f"sha256 OK ({got.hexdigest()[:16]}...)")
            fasta = target
        if fasta is None and drive_id:
            run([py, "-m", "pip", "install", "-q", "gdown"], check=False)
            target = tmp / "input.fasta.gz"
            run([py, "-m", "gdown", "--id", drive_id, "-O", str(target)], check=False)
            fasta = target
        if fasta is None or not fasta.exists():
            raise RuntimeError(
                "no input FASTA. Put it in /kaggle/input as a Kaggle dataset (preferred), "
                "or set V6V_INPUT / V6V_DRIVE_ID / V6V_URL.")
        n_records = count_records(fasta)
        report["input"] = {"path": str(fasta), "bytes": fasta.stat().st_size,
                           "records": n_records}
        log(f"input: {fasta.name}, {fasta.stat().st_size/1e6:.1f} MB, {n_records:,} records")
        if n_records == 0:
            raise RuntimeError("input FASTA has no records")

        # ------------------------------------------------- calibration / shard
        if os.environ.get("V6V_CALIBRATE") == "1":
            return calibrate(py, infer_dir, fasta, rel, scaler, n_records, tmp, report)
        if os.environ.get("V6V_SHARD_INDEX") is not None:
            return run_shard(py, infer_dir, fasta, rel, scaler, n_records, tmp, report,
                             int(os.environ["V6V_SHARD_INDEX"]))

        # ----------------------------------------------------------- pilot
        pilot_n = int(os.environ.get("V6V_PILOT_N", "20000"))
        pilot_dir = tmp / "scores_pilot"
        cmd = [py, str(infer_dir / "predict.py"),
               "--fasta", str(fasta), "--weights", str(rel), "--scaler", str(scaler),
               "--out-dir", str(pilot_dir), "--device", "cuda", "--batch-size", "256",
               "--limit", str(min(pilot_n, n_records)), "--compact",
               "--no-verify-sums"]
        t0 = time.time()
        p = run(cmd)
        pilot_secs = time.time() - t0
        report["pilot"] = {"n": min(pilot_n, n_records), "seconds": round(pilot_secs, 1),
                           "tail": p.stdout.strip().splitlines()[-3:]}
        if p.returncode != 0:
            raise RuntimeError(f"pilot failed:\n{p.stdout[-3000:]}")
        man = json.loads((pilot_dir / "run_manifest.json").read_text())
        kept = man["totals"]["kept"]
        per_seq = pilot_secs / max(kept, 1)
        projected_h = per_seq * (n_records * kept / max(man["totals"]["total"], 1)) / 3600
        report["pilot"]["kept"] = kept
        report["pilot"]["seconds_per_sequence"] = round(per_seq, 5)
        report["pilot"]["projected_full_hours"] = round(projected_h, 2)
        log(f"pilot: {kept:,} scored in {pilot_secs:.0f}s "
            f"({per_seq*1000:.2f} ms/seq) -> full pass ~{projected_h:.1f} h")

        # ship the pilot scores regardless: they are a real, if partial, deliverable
        shutil.copytree(pilot_dir, OUT / "scores_pilot", dirs_exist_ok=True)

        budget = float(os.environ.get("V6V_BUDGET_HOURS", "12"))
        if projected_h > budget:
            report["status"] = "PILOT_ONLY_BUDGET"
            report["error"] = (f"projected {projected_h:.1f} h exceeds budget {budget} h; "
                               f"raise V6V_BUDGET_HOURS or lower V6V_LIMIT")
            log(report["error"])
            return 2
        if os.environ.get("V6V_PILOT_ONLY") == "1" or n_records <= pilot_n:
            report["status"] = "PILOT_ONLY"
            log("stopping after pilot (V6V_PILOT_ONLY)")
            return 0

        # ------------------------------------------------------------ full
        out_dir = tmp / "scores"
        cmd = [py, str(infer_dir / "predict.py"),
               "--fasta", str(fasta), "--weights", str(rel), "--scaler", str(scaler),
               "--out-dir", str(out_dir), "--device", "cuda", "--batch-size", "256",
               "--no-verify-sums"]
        limit = os.environ.get("V6V_LIMIT")
        if limit:
            cmd += ["--limit", limit]
        t0 = time.time()
        p = run(cmd)
        report["full"] = {"seconds": round(time.time() - t0, 1),
                          "tail": p.stdout.strip().splitlines()[-5:]}
        if p.returncode != 0:
            raise RuntimeError(f"full pass failed:\n{p.stdout[-3000:]}")

        for part in sorted(out_dir.glob("part-*.csv.gz")):
            shutil.copy2(part, OUT / part.name)
        shutil.copy2(out_dir / "run_manifest.json", OUT / "run_manifest.json")
        man = json.loads((out_dir / "run_manifest.json").read_text())
        report["totals"] = man["totals"]
        report["n_parts"] = len(man["shards"])

        # score distribution: the first thing that tells you whether the domain
        # shift broke the model (a bimodal collapse to 0 or 1 is the usual symptom)
        run([py, "-c", f"""
import gzip, glob, csv, statistics
vals = []
for f in sorted(glob.glob('{OUT}/part-*.csv.gz')):
    with gzip.open(f, 'rt') as fh:
        for row in csv.DictReader(fh):
            vals.append(float(row['M3_mean']))
vals.sort()
n = len(vals)
qs = {{q: round(vals[min(n-1, int(q*n))], 4) for q in (0.01, 0.1, 0.5, 0.9, 0.99)}}
import json; print(json.dumps({{'n': n, 'quantiles': qs,
    'frac_ge_0.5': round(sum(v >= 0.5 for v in vals)/n, 4),
    'frac_ge_0.9': round(sum(v >= 0.9 for v in vals)/n, 4)}}))
"""], stdout=subprocess.PIPE)

        report["status"] = "OK"
        log(f"done: {report['totals']}")
        return 0

    except Exception as exc:  # noqa: BLE001
        report["status"] = "FAILED"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()[-4000:]
        log(f"FAILED: {report['error']}")
        return 1
    finally:
        report["elapsed_seconds"] = round(time.time() - started, 1)
        (OUT / "v6v_report.json").write_text(json.dumps(report, indent=2))
        log(f"report: {OUT/'v6v_report.json'} ({report['status']})")


if __name__ == "__main__":
    raise SystemExit(main())
