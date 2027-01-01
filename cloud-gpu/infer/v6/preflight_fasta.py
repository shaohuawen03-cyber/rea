#!/usr/bin/env python3
"""Pre-flight check for a candidate FASTA, meant to run on the server that holds it.

Why this exists
---------------
Uploading 12.6M sequences to Kaggle, mounting them, and scoring them costs most of a
day and most of the GPU quota. Every mistake this script catches - a header that ate
the sequence, a duplicated file, a stray set of non-standard residues, the wrong
cohort - would otherwise be discovered *after* that. Ten minutes of counting here is
the cheapest step in the whole pipeline.

It counts, it does not trust:

  * record count and unique-sequence count (they differ when the same peptide is
    called from several contigs, which is normal but must be known)
  * length distribution at the percentiles that matter (median / P90 / P99 / max)
  * non-standard residues, with the offending alphabet listed
  * duplicate headers, empty records, NCBI-style wrapped lines

Two kinds of finding are reported, and the difference is deliberate:

  **blocking** - the file would waste a GPU pass. Empty records, a record set that is
  mostly non-standard residues, or nothing parseable at all.

  **warning**  - the file differs from expectation but is still usable. Record count,
  length percentiles, or a few short peptides. These are descriptive facts, not
  defects, and rejecting on them means rejecting valid data.

That distinction exists because it was got wrong once. The first version of this
script hard-failed on a median-length mismatch against 11/27/46, a figure taken from
the 160M-sequence deduplicated set. The actual three-vote export measured median 13,
P90 30, P99 48 - a legitimate, longer distribution, because longer peptides are more
likely to satisfy three models at once. The script would have rejected a good file.
Percentile drift is reported, never fatal, unless --strict is passed.

Established values for the three-vote set (2026-12-05 export, Slurm 127787):
    12,665,622 records, all unique, ~168 MB gzipped
    median 13 aa, P90 30, P99 48

Exit 0 when usable (warnings allowed), 1 when blocking, 2 on a bad path.
Standard library only, because the server may be bare.

    python preflight_fasta.py three_vote.fasta.gz
    python preflight_fasta.py candidate.fa.gz --expect-records 5000000 --strict
"""

from __future__ import annotations

import argparse
import gzip
import sys
from collections import Counter
from pathlib import Path

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[idx]


def scan(path: Path, max_records: int | None, keep_unique: bool) -> dict:
    stats = {
        "records": 0, "empty": 0, "with_stop": 0, "with_lowercase": 0,
        "non_standard": 0, "non_standard_chars": Counter(),
        "duplicate_headers": 0, "wrapped_records": 0,
        "lengths": [], "unique": None, "seq_hash_sum": 0,
    }
    seen_headers: set[str] = set()
    unique: set[str] = set()
    name: str | None = None
    buf: list[str] = []
    line_count = 0

    def flush() -> None:
        nonlocal name, buf, line_count
        if name is None:
            return
        stats["records"] += 1
        raw = "".join(buf)
        if buf and len([x for x in buf if x]) > 1:
            stats["wrapped_records"] += 1
        if "*" in raw:
            stats["with_stop"] += 1
            raw = raw.rstrip("*")
        if raw and raw != raw.upper():
            stats["with_lowercase"] += 1
        seq = raw.upper()
        if not seq:
            stats["empty"] += 1
        else:
            bad = set(seq) - STANDARD
            if bad:
                stats["non_standard"] += 1
                stats["non_standard_chars"].update(bad)
            stats["lengths"].append(len(seq))
            stats["seq_hash_sum"] += hash(seq) & 0xFFFFFFFF
            if keep_unique:
                unique.add(seq)
        if name in seen_headers:
            stats["duplicate_headers"] += 1
        seen_headers.add(name)
        name, buf, line_count = None, [], 0

    with open_text(path) as fh:
        for line in fh:
            line = line.rstrip("\n").rstrip("\r")
            if not line:
                continue
            if line.startswith(">"):
                flush()
                header = line[1:].strip()
                name = header.split()[0] if header else f"seq{stats['records']}"
                if max_records is not None and stats["records"] >= max_records:
                    break
            else:
                buf.append(line.strip())

    flush()
    if keep_unique:
        stats["unique"] = len(unique)
    stats["non_standard_chars"] = dict(stats["non_standard_chars"].most_common(10))
    stats["lengths"].sort()
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fasta")
    ap.add_argument("--expect-records", type=int, default=12_665_622)
    ap.add_argument("--expect-median", type=int, default=13)
    ap.add_argument("--expect-p90", type=int, default=30)
    ap.add_argument("--expect-p99", type=int, default=48)
    ap.add_argument("--strict", action="store_true",
                    help="treat every warning as blocking (use when re-running the "
                         "same cohort and the counts must match exactly)")
    ap.add_argument("--max-records", type=int, default=None,
                    help="stop after N records (a quick sample of a huge file)")
    ap.add_argument("--no-unique", action="store_true",
                    help="skip the unique-sequence set (needs RAM ~= records x 60 B)")
    ap.add_argument("--max-nonstandard-pct", type=float, default=0.01,
                    help="fail above this percentage of records with odd residues")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    path = Path(args.fasta)
    if not path.exists():
        print(f"ERROR: not found: {path}")
        return 2

    size = path.stat().st_size
    stats = scan(path, args.max_records, keep_unique=not args.no_unique)
    lens = stats["lengths"]
    n = stats["records"]
    if n == 0:
        print("ERROR: no records parsed - is this actually FASTA?")
        return 2

    report = {
        "file": str(path), "bytes": size, "records": n,
        "unique": stats["unique"],
        "length": {
            "min": lens[0], "median": percentile(lens, 0.5),
            "p90": percentile(lens, 0.90), "p99": percentile(lens, 0.99),
            "max": lens[-1], "mean": round(sum(lens) / n, 2),
        },
        "problem_counts": {
            "empty": stats["empty"],
            "non_standard": stats["non_standard"],
            "duplicate_headers": stats["duplicate_headers"],
            "with_stop_codon": stats["with_stop"],
            "with_lowercase": stats["with_lowercase"],
            "wrapped_lines": stats["wrapped_records"],
        },
        "non_standard_chars": stats["non_standard_chars"],
    }

    if args.json:
        import json
        print(json.dumps(report, indent=2))
    else:
        print(f"file      : {path}  ({size/1e6:.1f} MB)")
        print(f"records   : {n:,}")
        if stats["unique"] is not None:
            dup = n - stats["unique"]
            print(f"unique    : {stats['unique']:,}  ({dup:,} duplicates, "
                  f"{100*dup/n:.2f}%)")
        L = report["length"]
        print(f"length    : min {L['min']} | median {L['median']} | P90 {L['p90']} | "
              f"P99 {L['p99']} | max {L['max']} | mean {L['mean']}")
        flagged = ", ".join(f"{k}={v}" for k, v in report["problem_counts"].items() if v)
        print("problems  : " + (flagged or "none"))
        if report["non_standard_chars"]:
            print(f"  odd residues: {report['non_standard_chars']}")

    L = report["length"]
    blocking: list[str] = []
    warnings: list[str] = []

    # --- blocking: the file would waste the GPU pass
    pct = 100.0 * stats["non_standard"] / n
    if pct > args.max_nonstandard_pct:
        blocking.append(f"{pct:.2f}% of records contain non-standard residues "
                        f"(limit {args.max_nonstandard_pct}%)")
    if stats["empty"]:
        blocking.append(f"{stats['empty']:,} empty records")

    # --- warnings: different from expectation, but not broken
    if args.expect_records is not None and n != args.expect_records:
        warnings.append(f"record count {n:,} != expectation {args.expect_records:,}")
    for key, want in (("median", args.expect_median), ("p90", args.expect_p90),
                      ("p99", args.expect_p99)):
        if want is not None and abs(L[key] - want) > max(1, 0.1 * want):
            warnings.append(f"{key} length is {L[key]} (expectation {want}) - "
                            f"descriptive, not a defect")
    if L["min"] < 5:
        warnings.append(f"shortest sequence is {L['min']} aa; those records are "
                        f"dropped upstream by predict.py, not here")
    if stats["duplicate_headers"]:
        warnings.append(f"{stats['duplicate_headers']:,} duplicate headers "
                        f"(sequence content may still be unique)")
    if stats["unique"] is not None and stats["unique"] < n:
        warnings.append(f"{n - stats['unique']:,} duplicate sequences; predict.py "
                        f"will score them twice unless deduplicated first")

    if args.strict:
        blocking += [f"(strict) {w}" for w in warnings]
        warnings = []

    print()
    for w in warnings:
        print(f"WARN: {w}")
    if blocking:
        print("NOT READY:")
        for b in blocking:
            print(f"  - {b}")
        return 1
    print("READY: file is usable. Next: upload it to a Kaggle dataset "
          "(see upload_to_kaggle.sh).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
