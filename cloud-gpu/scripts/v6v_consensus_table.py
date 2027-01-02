#!/usr/bin/env python3
"""Turn the three-model strict set into a candidate table ranked within length bands.

The pipeline is Ma Yue's three-model vote (already applied: the 12,665,622 input
sequences all cleared it at 0.5) followed by this model's three checkpoints. What that
produces is a *consensus candidate list*, not a validated set: the models share the
ESM-2 representation and the same physicochemical features, so agreement between them is
6-16x more common than independence would predict and the three-way agreement 141x.

Ranking inside a length band rather than globally is deliberate. Score falls with length
in this set (M3 mean 0.431 at <=9 aa, 0.124 above 30), so a single global ranking would
return short fragments first, and a 6-residue fragment is not a synthesizable candidate
peptide in the sense a wet-lab collaborator means.

    python cloud-gpu/scripts/v6v_consensus_table.py \
        --strict cloud-gpu/results/v6v_strict.csv.gz \
        --out cloud-gpu/results/v6v_four_model_consensus.csv.gz
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys

BANDS = [(1, 9, "1-9"), (10, 12, "10-12"), (13, 30, "13-30"), (31, 10**9, "31+")]


def band_of(length: int) -> str:
    for lo, hi, name in BANDS:
        if lo <= length <= hi:
            return name
    return "?"


def open_maybe_gz(path: str, mode: str):
    """gzip needs an explicit 't' in the mode; 'r' would mean binary and reject newline."""
    if path.endswith(".gz"):
        return gzip.open(path, mode if "t" in mode else mode + "t", newline="")
    return open(path, mode, newline="")


def main() -> int:
    ap = argparse.ArgumentParser(description="Rank the four-gate consensus candidates")
    ap.add_argument("--strict", default="cloud-gpu/results/v6v_strict.csv.gz",
                    help="rows that cleared all three checkpoints (v6v_summarize --strict-out)")
    ap.add_argument("--out", default="cloud-gpu/results/v6v_four_model_consensus.csv.gz")
    ap.add_argument("--summary", default="cloud-gpu/results/v6v_four_model_consensus.json")
    ap.add_argument("--top-per-band", type=int, default=2000,
                    help="also write a short list of the best N per band")
    args = ap.parse_args()

    rows = []
    with open_maybe_gz(args.strict, "r") as fh:
        reader = csv.DictReader(fh)
        need = ["seq_id", "length", "M1_mean", "M2_mean", "M3_mean"]
        missing = [c for c in need if c not in (reader.fieldnames or [])]
        if missing:
            print(f"{args.strict}: missing columns {missing}", file=sys.stderr)
            return 3
        for row in reader:
            m = [float(row["M1_mean"]), float(row["M2_mean"]), float(row["M3_mean"])]
            rows.append({
                "seq_id": row["seq_id"],
                "length": int(row["length"]),
                "band": band_of(int(row["length"])),
                "M1_mean": m[0], "M2_mean": m[1], "M3_mean": m[2],
                # The weakest of the three decides the rank. A sequence that is 0.99 on two
                # models and just under the third is a better candidate than one that barely
                # clears all three, and a mean would hide exactly that difference.
                "min_score": min(m),
                "mean_score": sum(m) / 3.0,
            })

    if not rows:
        print("no rows in " + args.strict, file=sys.stderr)
        return 2

    rows.sort(key=lambda r: (r["band"], -r["min_score"], -r["mean_score"], r["seq_id"]))
    band_counts: dict[str, int] = {}
    rank_in_band: dict[str, int] = {}
    for r in rows:
        b = r["band"]
        rank_in_band[b] = rank_in_band.get(b, 0) + 1
        r["rank_in_band"] = rank_in_band[b]
        band_counts[b] = band_counts.get(b, 0) + 1

    rows.sort(key=lambda r: (BANDS.index(next(x for x in BANDS if x[2] == r["band"])),
                             r["rank_in_band"]))
    fields = ["seq_id", "length", "band", "M1_mean", "M2_mean", "M3_mean",
              "min_score", "mean_score", "rank_in_band"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open_maybe_gz(args.out, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**r,
                        "M1_mean": f"{r['M1_mean']:.5f}",
                        "M2_mean": f"{r['M2_mean']:.5f}",
                        "M3_mean": f"{r['M3_mean']:.5f}",
                        "min_score": f"{r['min_score']:.5f}",
                        "mean_score": f"{r['mean_score']:.5f}"})

    top = [r for r in rows if r["rank_in_band"] <= args.top_per_band]
    top_path = args.out.replace(".csv.gz", f"_top{args.top_per_band}.csv")
    with open(top_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in top:
            w.writerow({**r,
                        "M1_mean": f"{r['M1_mean']:.5f}",
                        "M2_mean": f"{r['M2_mean']:.5f}",
                        "M3_mean": f"{r['M3_mean']:.5f}",
                        "min_score": f"{r['min_score']:.5f}",
                        "mean_score": f"{r['mean_score']:.5f}"})

    summary = {
        "input_rows": len(rows),
        "gates": {
            "ma_yue": "three models, all > 0.5 (applied upstream; the input set is that intersection)",
            "this_model": {"M1": 0.7835, "M2": 0.9103, "M3": 0.9224},
        },
        "per_band": {b: {"n": band_counts.get(b, 0),
                         "share": round(band_counts.get(b, 0) / len(rows), 4)}
                     for _, _, b in BANDS},
        "min_score": {"max": round(max(r["min_score"] for r in rows), 4),
                      "median": round(sorted(r["min_score"] for r in rows)[len(rows) // 2], 4),
                      "min": round(min(r["min_score"] for r in rows), 4)},
        "top_per_band": {"path": top_path, "rows": len(top), "per_band": args.top_per_band},
        "table": args.out,
        "framing": "consensus candidates, not validated peptides: the gates are correlated "
                   "(three-way agreement is 141x the independent expectation), and no "
                   "experimental activity was measured for any row here.",
    }
    with open(args.summary, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(f"{len(rows):,} consensus candidates")
    for _, _, b in BANDS:
        share = band_counts.get(b, 0) / len(rows) * 100
        print(f"  band {b:>6}: {band_counts.get(b, 0):>7,}  ({share:4.1f}%)")
    print(f"  weakest-of-three score: median {summary['min_score']['median']}, "
          f"max {summary['min_score']['max']}")
    print(f"  wrote {args.out} and {top_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
