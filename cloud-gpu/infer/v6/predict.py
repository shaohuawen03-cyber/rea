#!/usr/bin/env python3
"""Score a FASTA against the released DualAMP v6 weights.

    python predict.py \
        --fasta three_vote.fasta.gz \
        --weights v6_weights/model \
        --scaler v6_weights/features/biophys_scaler.joblib \
        --out-dir scores/ \
        --device cuda --batch-size 256

Output is sharded: ``scores/part-00000.csv.gz``, ``part-00001.csv.gz``, ... plus
``scores/run_manifest.json``. A part is written with a rename at the end, so a part
whose name exists is a part that finished; re-running the same command skips them.
On a 12.6M-sequence set over a flaky preemptible GPU that resumability is the
difference between a 90-minute job and a job that never finishes.

Columns are wide by default (every seed, every model). ``--compact`` writes only the
three ensemble means, which is 8x smaller and is what the differential analysis
actually consumes.

Exit codes: 0 ok, 2 bad input, 3 environment problem (missing scaler / mock backend),
4 checkpoint integrity failure.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dualamp_v6 import api, checkpoint as ckpt  # noqa: E402


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _part_path(out_dir: Path, index: int) -> Path:
    return out_dir / f"part-{index:05d}.csv.gz"


def _write_part(path: Path, rows: list[dict], header: list[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def build_rows(ids: list[str], seqs: list[str], probs: dict, compact: bool) -> list[dict]:
    import numpy as np

    names = sorted({k[0] for k in probs})
    seeds = sorted({k[1] for k in probs})
    ens = {n: np.vstack([probs[(n, s)] for s in seeds if (n, s) in probs]).mean(axis=0)
           for n in names}
    rows = []
    for i, sid in enumerate(ids):
        row = {"seq_id": sid, "length": len(seqs[i])}
        if not compact:
            for (name, seed), arr in probs.items():
                row[f"{name}_s{seed}"] = f"{arr[i]:.5f}"
        for n in names:
            row[f"{n}_mean"] = f"{ens[n][i]:.5f}"
        votes = sum(1 for n in names if ens[n][i] >= 0.5)
        row["votes_ge_0.5"] = votes
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="DualAMP v6 inference")
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--weights", required=True, help="directory containing M*.pt")
    ap.add_argument("--scaler", required=True, help="features/biophys_scaler.joblib")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto", choices=("auto", "fair-esm", "transformers", "mock"))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--block", type=int, default=200_000, help="sequences per output shard")
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N records")
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first N records: how a FASTA larger than one kernel "
                         "session gets split into shards that each stand alone")
    ap.add_argument("--compact", action="store_true", help="ensembles only, no per-seed columns")
    ap.add_argument("--threshold-mode", default="checkpoint",
                    choices=("checkpoint", "raw", "quantile"))
    ap.add_argument("--allow-mock", action="store_true")
    ap.add_argument("--no-verify-sums", action="store_true")
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "run_manifest.json"

    if not Path(args.fasta).exists():
        _log(f"ERROR: fasta not found: {args.fasta}")
        return 2

    try:
        bundle = api.load_bundle(
            args.weights, args.scaler, backend=args.backend, device=args.device,
            batch_size=args.batch_size, max_residues=max(args.max_len, 64),
            allow_mock=args.allow_mock, threshold_mode=args.threshold_mode,
            verify_sums=not args.no_verify_sums, log=_log,
        )
    except FileNotFoundError as exc:
        _log(f"ERROR: {exc}")
        return 3
    except RuntimeError as exc:
        _log(f"ERROR: {exc}")
        return 4

    done_parts = sorted(out_dir.glob("part-*.csv.gz"))
    if done_parts and args.resume:
        _log(f"resuming: {len(done_parts)} shard(s) already complete, skipping them")

    manifest = {
        "fasta": str(Path(args.fasta).resolve()),
        "fasta_bytes": Path(args.fasta).stat().st_size,
        "offset": args.offset,
        "limit": args.limit,
        "weights": [
            {"file": m["file"], "model": m["model_name"], "seed": m.get("seed"),
             "threshold": m.get("threshold"), "sha256": m["sha256"],
             "n_parameters": m["n_parameters"]}
            for m in bundle.meta
        ],
        "scaler": str(Path(args.scaler).resolve()),
        "scaler_sha256": ckpt.sha256_file(args.scaler),
        "encoder": bundle.encoder.name,
        "device": str(bundle.device),
        "batch_size": args.batch_size,
        "threshold_mode": args.threshold_mode,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "shards": [],
    }

    header: list[str] | None = None
    totals = {"total": 0, "kept": 0, "non_standard": 0, "too_short": 0, "too_long": 0}
    processed = 0
    part_index = 0
    t0 = time.time()

    seen = 0
    for records in api.iter_fasta_blocks(args.fasta, block=args.block):
        if args.offset and seen < args.offset:
            drop = min(args.offset - seen, len(records))
            seen += drop
            records = records[drop:]
            if not records:
                continue
        elif not args.offset:
            seen += len(records)
        if args.limit is not None and processed >= args.limit:
            break
        if args.limit is not None:
            records = records[: args.limit - processed]
        processed += len(records)

        kept, stats = api.validate_sequences(records, args.min_len, args.max_len)
        for k in totals:
            totals[k] += stats[k]

        path = _part_path(out_dir, part_index)
        part_index += 1
        if path.exists() and args.resume:
            continue
        if not kept:
            continue

        ids = [i for i, _ in kept]
        seqs = [s for _, s in kept]
        scored = bundle.score(seqs, batch_size=args.batch_size, log=_log)
        rows = build_rows(ids, seqs, scored["probs"], args.compact)
        if header is None:
            header = list(rows[0].keys())
        _write_part(path, rows, header)
        manifest["shards"].append({"file": path.name, "n": len(rows)})
        elapsed = time.time() - t0
        rate = totals["kept"] / elapsed if elapsed > 0 else 0.0
        _log(f"  wrote {path.name} ({len(rows)} rows) | kept {totals['kept']:,} | "
             f"{rate:,.0f} seq/s | elapsed {elapsed/60:.1f} min")

    manifest["totals"] = totals
    manifest["elapsed_seconds"] = round(time.time() - t0, 1)
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _log(f"done: kept {totals['kept']:,}/{totals['total']:,} "
         f"(non-standard {totals['non_standard']:,}, too short {totals['too_short']:,}, "
         f"too long {totals['too_long']:,})")
    _log(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
