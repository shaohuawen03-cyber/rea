#!/usr/bin/env python3
"""Paired bootstrap between v8 arms, from the per-sequence score CSVs.

Why this exists: v7 could not run a paired test between arms because it never persisted
per-sequence scores, only aggregate sensitivities. The thesis has had to carry "this test
could not be run" as a limitation ever since. v8 writes ``v8_scores_<ARM>.csv.gz``, so
the comparison the protocol promises can actually be made.

Everything here is descriptive of a paired difference on one fixed test fold. It is not a
significance claim about a population of datasets, and nothing here may be reported as
"outperforms <published method>" - BATTLE-AMP's point is that cross-paper comparison is
invalid when the negative pool differs.

Usage
-----
  v8_arm_compare.py <arm_csv> [<arm_csv> ...] [--out report.json] [--n-boot 2000]

Each CSV needs columns: seq_id,label,layer,length, and one score column per model.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np

#: The pools every number in the thesis is reported under. Adding a fourth here would
#: change what "three denominators" means, so it is a constant, not a flag.
POOLS = {
    "mixed": lambda label, layer: label == 0,
    "matched_only": lambda label, layer: (label == 0) & (layer == "hard_negative"),
    "weak_only": lambda label, layer: (label == 0) & (layer == "negative_background"),
}
TARGET_FPR = 0.01


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split(",")
        meta_cols = {"seq_id", "label", "layer", "length"}
        models = [c for c in header if c not in meta_cols]
        rows = [line.rstrip("\n").split(",") for line in fh if line.strip()]
    col = {name: i for i, name in enumerate(header)}
    data = {
        "seq_id": np.array([r[col["seq_id"]] for r in rows]),
        "label": np.array([int(r[col["label"]]) for r in rows]),
        "layer": np.array([r[col["layer"]] for r in rows]),
        "length": np.array([int(r[col["length"]]) for r in rows]),
    }
    for m in models:
        data[m] = np.array([float(r[col[m]]) for r in rows], dtype=float)
    return models, data


def sensitivity_at_fpr(y, s, target_fpr=TARGET_FPR):
    """Highest sensitivity whose empirical FPR stays within budget. Mirrors headmetrics."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    neg, pos = s[y == 0], s[y == 1]
    if neg.size == 0 or pos.size == 0:
        return np.nan
    allowed_fp = int(np.floor(target_fpr * neg.size))
    if allowed_fp <= 0:
        return float((pos >= np.nextafter(neg.max(), np.inf)).mean())
    if allowed_fp >= neg.size:
        return 1.0
    thr = np.nextafter(np.sort(neg)[::-1][allowed_fp], np.inf)
    if float((neg >= thr).mean()) > target_fpr + 1e-12:
        return np.nan
    return float((pos >= thr).mean())


def auroc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks across ties, otherwise ties bias AUROC
    uniq, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.bincount(inv, weights=ranks)
        ranks = (sums / counts)[inv]
    n_pos, n_neg = pos.size, neg.size
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def paired_bootstrap(y, s_a, s_b, metric, n_boot, seed=20261202):
    """Bootstrap the *difference* on the same resampled peptides.

    Resampling once and scoring both arms on that resample is the whole point: an
    unpaired interval would be several times too wide and would hide a real gain.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    point = metric(y, s_a) - metric(y, s_b)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        va, vb = metric(yy, s_a[idx]), metric(yy, s_b[idx])
        if np.isfinite(va) and np.isfinite(vb):
            diffs.append(va - vb)
    if not diffs:
        return {"delta": None, "ci": None, "p_two_sided": None, "n_ok": 0}
    diffs = np.array(diffs)
    # Two-sided bootstrap p: share of resamples on the wrong side of zero, doubled.
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    # A bootstrap cannot resolve below 1/(n_boot+1). Reporting p = 0.000 asserts more
    # precision than the resampling has, so floor it and say so.
    floor = 1.0 / (len(diffs) + 1)
    return {
        "delta": round(float(point), 4),
        "ci": [round(float(x), 4) for x in np.percentile(diffs, [2.5, 97.5])],
        "p_two_sided": round(float(min(1.0, max(p, floor))), 4),
        "p_resolution": round(float(floor), 4),
        "n_ok": int(len(diffs)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    if len(args.csvs) < 2:
        print("need at least two arm CSVs to compare", file=sys.stderr)
        return 2

    loaded = []
    for path in args.csvs:
        models, data = load(path)
        loaded.append((path, models, data))

    # The arms are only comparable if they scored the same peptides. A mismatch here is
    # not a warning: silently intersecting would produce a real-looking number for an
    # experiment that did not happen.
    base_path, base_models, base = loaded[0]
    for path, models, data in loaded[1:]:
        if set(data["seq_id"]) != set(base["seq_id"]):
            print(f"{path} scored a different peptide set than {base_path}", file=sys.stderr)
            return 3
        order = np.argsort(data["seq_id"])
        ref_order = np.argsort(base["seq_id"])
        if not np.array_equal(data["label"][order], base["label"][ref_order]):
            print(f"{path} disagrees with {base_path} on labels", file=sys.stderr)
            return 3
        if not np.array_equal(data["layer"][order], base["layer"][ref_order]):
            print(f"{path} disagrees with {base_path} on which pool each negative came from",
                  file=sys.stderr)
            return 3

    # Align every arm to the same row order before resampling.
    ref_order = np.argsort(base["seq_id"])
    ref_ids = base["seq_id"][ref_order]
    aligned = []
    for path, models, data in loaded:
        idx = np.argsort(data["seq_id"])
        aligned.append((path, models, {k: v[idx] for k, v in data.items()}))

    _, _, ref = aligned[0]
    y, layer = ref["label"], ref["layer"]
    out = {
        "stage": "v8_arm_compare",
        "target_fpr": TARGET_FPR,
        "n_boot": args.n_boot,
        "n": {"total": int(len(y)), "pos": int((y == 1).sum()),
              **{p: int(f(y, layer).sum()) for p, f in POOLS.items()}},
        "arms": {p.split("/")[-1]: m for p, m, _ in aligned},
        "comparisons": [],
    }

    common_models = [m for m in aligned[0][1] if all(m in a[1] for a in aligned)]
    for i in range(len(aligned)):
        for j in range(i + 1, len(aligned)):
            pa, ma, da = aligned[i]
            pb, mb, db = aligned[j]
            name = f"{pa.split('/')[-1]} vs {pb.split('/')[-1]}"
            for model in common_models:
                entry = {"comparison": name, "model": model, "metrics": {}}
                for pool, fn in POOLS.items():
                    m = fn(y, layer)
                    keep = (y == 1) | m
                    entry["metrics"][f"sens_at_{TARGET_FPR}_fpr__{pool}"] = paired_bootstrap(
                        y[keep], da[model][keep], db[model][keep],
                        sensitivity_at_fpr, args.n_boot)
                entry["metrics"]["auroc"] = paired_bootstrap(
                    y, da[model], db[model], auroc, args.n_boot)
                out["comparisons"].append(entry)

    # Plain point estimates too, so the report can be read without the deltas.
    out["point_estimates"] = {}
    for path, models, data in aligned:
        arm = path.split("/")[-1].replace("v8_scores_", "").replace(".csv.gz", "")
        out["point_estimates"][arm] = {}
        for model in models:
            e = {"auroc": round(auroc(y, data[model]), 4)}
            for pool, fn in POOLS.items():
                m = fn(y, layer)
                keep = (y == 1) | m
                e[pool] = round(sensitivity_at_fpr(y[keep], data[model][keep]), 4)
            out["point_estimates"][arm][model] = e

    text = json.dumps(out, indent=1, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
