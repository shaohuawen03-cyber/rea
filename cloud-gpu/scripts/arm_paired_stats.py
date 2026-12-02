#!/usr/bin/env python3
"""Paired statistics for the v7 arms, and Wilson intervals for the point sensitivities.

Why this exists
---------------
The v7 report gives a bootstrap CI per arm, and those intervals overlap almost
entirely. Overlapping intervals are not a test: they are computed independently and
ignore that both arms share the same data, the same seeds and the same folds. This
script does the comparison the intervals cannot do.

Two units of analysis are available, and they answer different questions:

  fold x seed  (15 units per model)  - the validation AUROC that each arm actually
      selected on. Paired, because seed s fold f is the same data in both arms.
      Answers: "does the selection rule change what the run converges to?"

  test set  (14,478 sequences)  - the quantity the thesis reports. A paired bootstrap
      over sequences would be the right test for the sensitivity difference, but the
      per-sequence test scores were not persisted by v7_arm_run.py (only aggregates),
      so that test cannot be computed from what is on disk. This is stated rather
      than papered over: the omission cannot flatter arm B, because the endpoint it
      would test is the one where arm B did not improve.

Wilson intervals are given for the point sensitivities because they are the honest
statement of how precisely 0.4018 is known: with 4,423 positives, +-0.014 is noise,
and the observed arm difference is smaller than that.

Output: cloud-gpu/results/v7_arm_paired_stats.json

    python cloud-gpu/scripts/arm_paired_stats.py
"""

from __future__ import annotations

import itertools
import json
import math
import random
from pathlib import Path

ROOT = Path("/home/user/rea")
RUN = ROOT / "cloud-gpu" / "results" / "v7-train-ab5-20261201-f65"
OUT = ROOT / "cloud-gpu" / "results" / "v7_arm_paired_stats.json"
MODELS = ("M1", "M2", "M3")


def wilson(k: int, n: int, z: float = 1.959963985) -> list[float]:
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(centre - half, 4), round(centre + half, 4)]


def load_fold_aurocs(arm: str, model: str) -> dict[tuple[int, int], float]:
    blob = json.loads((RUN / f"arm_{arm}_work_model_{model}_results.json").read_text())
    out = {}
    for ps in blob["per_seed"]:
        for fold in ps["folds"]:
            out[(ps["seed"], fold["fold"])] = fold["val_auroc"]
    return out


def exact_signflip_p(diffs: list[float]) -> float:
    """Two-sided sign-flip permutation test. 15 pairs = 32,768 sign patterns, so
    the null distribution is enumerated exactly rather than sampled."""
    obs = abs(sum(diffs) / len(diffs))
    hits = 0
    total = 0
    for signs in itertools.product((1, -1), repeat=len(diffs)):
        m = abs(sum(s * d for s, d in zip(signs, diffs)) / len(diffs))
        total += 1
        if m >= obs - 1e-12:
            hits += 1
    return hits / total


def boot_mean_ci(diffs: list[float], iters: int = 20000, seed: int = 20261202) -> list[float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(iters):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * iters)]
    hi = means[int(0.975 * iters) - 1]
    return [round(lo, 6), round(hi, 6)]


def main() -> int:
    arm_a = json.loads((RUN / "arm_A_v7_arm_A_report.json").read_text())
    arm_b = json.loads((RUN / "arm_B_v7_arm_B_report.json").read_text())
    n_pos = arm_a["n"]["pos"]
    n_mixed = arm_a["n"]["mixed"]

    stats: dict = {
        "source": "cloud-gpu/results/v7-train-ab5-20261201-f65",
        "n_pos": n_pos,
        "n_neg_mixed": n_mixed,
        "note": (
            "fold-level paired test on validation AUROC; test-set sensitivities carry "
            "Wilson intervals but no paired test, because per-sequence scores were not "
            "persisted"
        ),
        "models": {},
    }

    for model in MODELS:
        a = load_fold_aurocs("A", model)
        b = load_fold_aurocs("B", model)
        keys = sorted(set(a) & set(b))
        diffs = [b[k] - a[k] for k in keys]
        mean_diff = sum(diffs) / len(diffs)

        sens_a = arm_a["models"][model]["sensitivity"]["mixed"]
        sens_b = arm_b["models"][model]["sensitivity"]["mixed"]
        stats["models"][model] = {
            "paired_units": len(keys),
            "unit": "seed x fold",
            "val_auroc_mean_arm_A": round(sum(a[k] for k in keys) / len(keys), 6),
            "val_auroc_mean_arm_B": round(sum(b[k] for k in keys) / len(keys), 6),
            "mean_diff_B_minus_A": round(mean_diff, 6),
            "diff_bootstrap_ci95": boot_mean_ci(diffs),
            "signflip_p_two_sided_exact": round(exact_signflip_p(diffs), 4),
            "units_favouring_B": sum(1 for d in diffs if d > 0),
            "units_favouring_A": sum(1 for d in diffs if d < 0),
            "test_sensitivity_mixed_A": sens_a,
            "test_sensitivity_mixed_B": sens_b,
            "test_sensitivity_delta_B_minus_A": round(sens_b - sens_a, 4),
            "wilson_arm_A": wilson(round(sens_a * n_pos), n_pos),
            "wilson_arm_B": wilson(round(sens_b * n_pos), n_pos),
            "delta_vs_wilson_halfwidth": round(
                abs(sens_b - sens_a) / ((wilson(round(sens_a * n_pos), n_pos)[1]
                                         - wilson(round(sens_a * n_pos), n_pos)[0]) / 2), 3),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats["models"], indent=1, ensure_ascii=False))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
