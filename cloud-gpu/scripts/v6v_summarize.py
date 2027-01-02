#!/usr/bin/env python3
"""Summarize v6 three-vote scoring shards into one JSON, and optionally a filtered CSV.

The scoring job writes `part-sNN-MMMMM.csv.gz` files, one shard of kernels at a time, so
"how did the run go" is a question about a directory, not a single file. This reads them
all and answers it: how many sequences, what the per-model score distribution looks like,
how many clear each model's checkpoint threshold, and how the votes fall.

The vote count is the number that matters here. The FASTA held 12,665,622 sequences that
two earlier models both liked; this run is a third opinion on the same sequences, so the
interesting output is how many of them all three agree on.

    python cloud-gpu/scripts/v6v_summarize.py --results cloud-gpu/results
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
import sys
from collections import Counter

# Checkpoint thresholds from the release manifest (v6.1-r5-20261130): the operating point
# each model was fit to, not a number chosen here.
DEFAULT_THRESHOLDS = {"M1": 0.7835, "M2": 0.9103, "M3": 0.9224}

QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def part_files(roots: list[str]) -> list[str]:
    """Every shard part under the given roots, de-duplicated by file name.

    A recovered kernel output and the original publish can both be present (that is what
    happened to shard 0: one part arrived by the normal path, all twenty-two by the
    recovery path). Counting the same 200,000 rows twice would quietly inflate every
    number below, so the name decides and the first copy wins.
    """
    seen: dict[str, str] = {}
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "part-s*.csv.gz"),
                                    recursive=True)):
            seen.setdefault(os.path.basename(path), path)
    return [seen[k] for k in sorted(seen)]


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    values.sort()
    n = len(values)
    out = {}
    for q in QUANTILES:
        out[f"p{int(q * 100):02d}"] = round(values[min(n - 1, int(q * n))], 4)
    out["mean"] = round(sum(values) / n, 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize v6 three-vote scoring parts")
    ap.add_argument("--results", nargs="+", default=["cloud-gpu/results"],
                    help="directories to search recursively for part-s*.csv.gz")
    ap.add_argument("--out", default="cloud-gpu/results/v6v_summary.json")
    ap.add_argument("--keep-out", default="",
                    help="optional CSV of sequences at or above --keep-votes")
    ap.add_argument("--keep-votes", type=int, default=3,
                    help="minimum votes_ge_0.5 to write into --keep-out (default 3 = unanimous)")
    ap.add_argument("--strict-out", default="",
                    help="optional CSV of sequences clearing all three checkpoint thresholds; "
                         "a stricter set than three votes at 0.5, and the one to quote")
    ap.add_argument("--thresholds", default="",
                    help='JSON overrides, e.g. \'{"M1":0.78,"M2":0.91,"M3":0.92}\'')
    args = ap.parse_args()

    thresholds = dict(DEFAULT_THRESHOLDS)
    if args.thresholds:
        thresholds.update(json.loads(args.thresholds))

    files = part_files(args.results)
    if not files:
        print("no part-s*.csv.gz found under: " + ", ".join(args.results), file=sys.stderr)
        return 2

    n = 0
    per_model: dict[str, list[float]] = {m: [] for m in thresholds}
    above = {m: 0 for m in thresholds}
    votes_hist: Counter[int] = Counter()
    lengths: list[int] = []
    strict_n = 0
    strict_fh = None
    strict_writer = None
    keep_fh = None
    keep_writer = None
    kept = 0

    if args.strict_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.strict_out)), exist_ok=True)
        strict_fh = gzip.open(args.strict_out, "wt", newline="") \
            if args.strict_out.endswith(".gz") else open(args.strict_out, "w", newline="")

    if args.keep_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.keep_out)), exist_ok=True)
        keep_fh = gzip.open(args.keep_out, "wt", newline="") if args.keep_out.endswith(".gz") \
            else open(args.keep_out, "w", newline="")

    for path in files:
        with gzip.open(path, "rt", newline="") as fh:
            reader = csv.DictReader(fh)
            need = [f"{m}_mean" for m in thresholds] + ["votes_ge_0.5", "length", "seq_id"]
            missing = [c for c in need if c not in (reader.fieldnames or [])]
            if missing:
                print(f"{os.path.basename(path)}: missing columns {missing}", file=sys.stderr)
                return 3
            for row in reader:
                n += 1
                lengths.append(int(row["length"]))
                vote = int(row["votes_ge_0.5"])
                votes_hist[vote] += 1
                vals = {}
                for m in thresholds:
                    v = float(row[f"{m}_mean"])
                    vals[m] = v
                    per_model[m].append(v)
                    if v >= thresholds[m]:
                        above[m] += 1
                if keep_fh is not None and vote >= args.keep_votes:
                    if keep_writer is None:
                        keep_writer = csv.writer(keep_fh)
                        keep_writer.writerow(["seq_id", "length"] + [f"{m}_mean" for m in thresholds]
                                             + ["votes_ge_0.5"])
                    keep_writer.writerow([row["seq_id"], row["length"]]
                                         + [f"{vals[m]:.5f}" for m in thresholds] + [vote])
                    kept += 1
                if all(vals[m] >= thresholds[m] for m in thresholds):
                    strict_n += 1
                    if strict_fh is not None:
                        if strict_writer is None:
                            strict_writer = csv.writer(strict_fh)
                            strict_writer.writerow(["seq_id", "length"]
                                                   + [f"{m}_mean" for m in thresholds])
                        strict_writer.writerow([row["seq_id"], row["length"]]
                                               + [f"{vals[m]:.5f}" for m in thresholds])
        print(f"  {os.path.basename(path)}: running total {n:,}", flush=True)

    if keep_fh is not None:
        keep_fh.close()
    if strict_fh is not None:
        strict_fh.close()

    summary = {
        "parts": len(files),
        "part_names": [os.path.basename(p) for p in files],
        "sequences": n,
        "lengths": {"min": min(lengths), "max": max(lengths), **quantiles([float(x) for x in lengths])},
        "thresholds": thresholds,
        "per_model": {
            m: {
                "ge_threshold": above[m],
                "frac_ge_threshold": round(above[m] / n, 6) if n else 0.0,
                "quantiles": quantiles(per_model[m]),
            }
            for m in thresholds
        },
        "votes_ge_0.5": {str(k): votes_hist.get(k, 0) for k in range(len(thresholds) + 1)},
        "unanimous_frac": round(votes_hist.get(len(thresholds), 0) / n, 6) if n else 0.0,
        "all_three_ge_threshold": strict_n,
        "all_three_ge_threshold_frac": round(strict_n / n, 6) if n else 0.0,
    }
    if args.strict_out:
        summary["strict_out"] = {"path": args.strict_out, "rows": strict_n}
    if args.keep_out:
        summary["keep_out"] = {"path": args.keep_out, "min_votes": args.keep_votes, "rows": kept}

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(f"\n{summary['sequences']:,} sequences from {summary['parts']} parts")
    for m in thresholds:
        pm = summary["per_model"][m]
        print(f"  {m}: {pm['ge_threshold']:,} >= {thresholds[m]} "
              f"({pm['frac_ge_threshold'] * 100:.2f}%)  median {pm['quantiles'].get('p50')}")
    print("  votes: " + "  ".join(f"{k}={v:,}" for k, v in summary["votes_ge_0.5"].items()))
    print(f"  all three >= threshold: {strict_n:,} ({summary['all_three_ge_threshold_frac'] * 100:.2f}%)")
    if args.keep_out:
        print(f"  wrote {kept:,} unanimous rows to {args.keep_out}")
    print(f"  summary: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
