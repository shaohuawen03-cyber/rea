#!/usr/bin/env python3
"""Test whether each checkpoint's selection statistic trends upward with epoch index.

Why this is needed. v7 is described in the thesis as a *pre-registered* experiment, and it
reports a small, CI-straddling difference between the two selection rules. That difference
is only interpretable if the two arms' checkpoints were drawn from the same optimisation
trajectory. They were not: the head-select arm stopped early far more often, so its
checkpoints came from earlier epochs. This script quantifies that with a test rather than an
impression, and is deliberately conservative about what a non-significant result means:

  * a significant negative trend in the head-select arm, next to no trend in the AUROC arm,
    means the two arms did not sample the same part of training, so their comparison is
    confounded and must be reported as such;
  * a non-significant result does NOT establish that the arms are comparable. It only fails
    to establish the opposite. The smaller arm is also the noisier one, so a null here is
    weak evidence and is written that way.

Input: the per-epoch history from an arm report (``history`` entries with ``epoch`` and
``val_sens_at_target_fpr`` / ``val_auroc``), or a JSON list of those records.

Usage
-----
  trend_test.py <arm_report_or_history.json> [--metric val_sens_at_target_fpr]
                [--json out.json]
"""
from __future__ import annotations

import argparse
import json


def load_history(path: str) -> tuple[list[dict], dict]:
    with open(path, encoding="utf-8") as fh:
        blob = json.load(fh)
    if isinstance(blob, list):
        return blob, {}
    # an arm report keeps the trajectory per seed/fold result; accept both shapes rather
    # than silently returning an empty list
    meta = {"stage": blob.get("stage"), "arm": blob.get("arm"),
            "select_metric": blob.get("select_metric")}
    for key in ("history", "selection", "trajectory"):
        if isinstance(blob.get(key), list) and blob[key]:
            return blob[key], meta
    records: list[dict] = []
    for model in (blob.get("models") or {}).values():
        for res in (model.get("per_seed") or model.get("folds") or []):
            recs = res.get("history") if isinstance(res, dict) else None
            if recs:
                records.extend(recs)
    return records, meta


def spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    """Spearman rho with a two-sided permutation p-value.

    Permutation rather than a t-approximation because the tie structure in these curves is
    heavy (sensitivity at a fixed FPR jumps in steps of a few peptides) and n is small.
    """
    n = len(x)
    if n < 4:
        return float("nan"), float("nan")

    def rank(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        ranks = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    if den == 0:
        return float("nan"), float("nan")
    rho = num / den

    import itertools
    import math

    hits = 0
    total = 0
    # exact enumeration for small n, sampled permutations above 8 points
    if n <= 8:
        for perm in itertools.permutations(range(n)):
            ry_p = [ry[i] for i in perm]
            my_p = sum(ry_p) / n
            num_p = sum((a - mx) * (b - my_p) for a, b in zip(rx, ry_p))
            den_p = (sum((a - mx) ** 2 for a in rx)
                     * sum((b - my_p) ** 2 for b in ry_p)) ** 0.5
            if den_p == 0:
                continue
            total += 1
            if abs(num_p / den_p) >= abs(rho) - 1e-12:
                hits += 1
    else:
        import random
        rng = random.Random(11)
        for _ in range(5000):
            idx = list(range(n))
            rng.shuffle(idx)
            ry_p = [ry[i] for i in idx]
            my_p = sum(ry_p) / n
            num_p = sum((a - mx) * (b - my_p) for a, b in zip(rx, ry_p))
            den_p = (sum((a - mx) ** 2 for a in rx)
                     * sum((b - my_p) ** 2 for b in ry_p)) ** 0.5
            if den_p == 0:
                continue
            total += 1
            if abs(num_p / den_p) >= abs(rho) - 1e-12:
                hits += 1
    p = hits / total if total else float("nan")
    return rho, p


def analyse(records: list[dict], metric: str) -> dict:
    eps = [float(r["epoch"]) for r in records if metric in r and r[metric] is not None]
    vals = [float(r[metric]) for r in records if metric in r and r[metric] is not None]
    if len(eps) < 4:
        return {"n": len(eps), "note": "too few points for a trend test"}
    rho, p = spearman(eps, vals)
    return {"metric": metric, "n": len(eps), "spearman_rho": round(rho, 4),
            "p_two_sided": round(p, 4) if p == p else None,
            "epoch_range": [min(eps), max(eps)], "values": vals}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--metric", default="val_sens_at_target_fpr")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    out: dict = {"metric": args.metric, "arms": {}}
    for path in args.paths:
        records, meta = load_history(path)
        if not records:
            print(f"{path}: no per-epoch history found - the trajectory was not persisted")
            out["arms"][path] = {"note": "no history"}
            continue
        base = analyse(records, args.metric)
        auroc = analyse(records, "val_auroc")
        out["arms"][path] = {**meta, "sensitivity": base, "auroc": auroc}
        print(f"{path} ({meta.get('arm') or '?'}, select_metric={meta.get('select_metric')})")
        print(f"  {args.metric}: rho={base.get('spearman_rho')} p={base.get('p_two_sided')} "
              f"n={base.get('n')}")
        print(f"  val_auroc:     rho={auroc.get('spearman_rho')} p={auroc.get('p_two_sided')} "
              f"n={auroc.get('n')}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
