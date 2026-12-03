#!/usr/bin/env python3
"""Decide what the v10 trainable-backbone arm is allowed to say, before anyone writes it up.

Why this exists
---------------
v10 is the last link in the exclusion chain. Everything before it held the 35M backbone
frozen and changed something downstream of it: the fusion (M3 -> M6, M6_CONCAT), the
representation (35M -> 650M), the operating rule (threshold selection). None of those moved
the strict number off ~0.37. The one explanation none of them can rule out is that the
backbone is frozen and would learn if it were allowed to.

So this arm lets q_proj/v_proj carry a rank-8 adapter and asks the same gate. The answer
has to be read off the report under rules fixed in advance, because both outcomes are
publishable and they say opposite things:

  PASS  the boundary WAS a trainability problem. The thesis stops attributing the ceiling
        to the representation and reopens questions it had closed.
  FAIL  the boundary is not trainability either. Combined with v6-v9 the exclusion chain
        closes, and "the ceiling is not any single downstream component" becomes a claim
        the thesis can defend - but only that one. It cannot say the ceiling is inherent to
        the data, to the task, or to AMP recognition in general: no run in this thesis
        tests those.

Usage
-----
  v10_verdict.py cloud-gpu/results/v10-lora-20261203/report.json \
                 [--scores LORA=cloud-gpu/results/v10-lora-20261203/v10_scores_LORA.csv.gz] \
                 [--reference C1=...csv.gz] [--json cloud-gpu/results/v10_verdict.json]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

#: THESIS_STANDARD_MASTER_2026-12-01.md section 1. Not tunable here.
GATE_B_MASTER = 0.55
GATE_B_SCI = 0.70
PRIMARY = "matched_only"
#: The number the arm has to be judged against: v7 arm A, strict denominator. v6's 0.4018
#: is a mixed-denominator number and cannot serve as the strict baseline.
V7A_MATCHED = 0.3746
BACKBONE = {"model_name": "esm2_t12_35M_UR50D", "repr_layer": 12, "embed_dim": 480}


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_scores(path: str) -> dict:
    """Read a per-peptide score file into {seq_id: (label, layer, score)}."""
    opener = gzip.open if path.endswith(".gz") else open
    out = {}
    with opener(path, "rt", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sid = str(row.get("seq_id", ""))
            # A score file without identifiers cannot be paired with anything, and a
            # positional join would silently mis-pair if two pools were ever reordered.
            if not sid:
                raise SystemExit(f"{path}: no seq_id column - refusing to pair by position")
            # Reference arms name the column after their model (M3, M6, C1...), so accept
            # any of those rather than demanding one fixed header.
            score = (row.get("LORA_M3") or row.get("score") or row.get("probs")
                     or row.get("M3") or row.get("M6") or row.get("C1"))
            if score in (None, ""):
                raise SystemExit(f"{path}: no score column found in {list(row)}")
            out[sid] = (int(float(row["label"])), row.get("layer", ""), float(score))
    return out


def sensitivity_at_fpr(y, s, target_fpr: float = 0.01) -> float:
    """Highest sensitivity whose empirical FPR stays within budget.

    Copied from v8_arm_compare.py rather than imported so this script runs without the
    other scripts on the path. It must stay bit-identical to that one: two different
    definitions of "sensitivity at 1% FPR" in one thesis would be indefensible.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    neg, pos = s[y == 0], s[y == 1]
    if neg.size == 0 or pos.size == 0:
        return float("nan")
    allowed_fp = int(np.floor(target_fpr * neg.size))
    if allowed_fp <= 0:
        return float((pos >= np.nextafter(neg.max(), np.inf)).mean())
    if allowed_fp >= neg.size:
        return 1.0
    thr = np.nextafter(np.sort(neg)[::-1][allowed_fp], np.inf)
    if float((neg >= thr).mean()) > target_fpr + 1e-12:
        return float("nan")
    return float((pos >= thr).mean())


def paired_bootstrap(a: dict, b: dict, n_boot: int = 2000, seed: int = 20261203) -> dict:
    """Paired bootstrap on the strict-denominator sensitivity difference.

    The unit is the peptide: the same peptide is scored by both models, so resampling
    peptides (not models, not folds) is the test that matches the question. Computing two
    independent intervals instead would answer a question nobody asked, which is exactly
    the mistake the v7 write-up had to carry as a limitation.
    """
    shared = sorted(set(a) & set(b))
    if not shared:
        return {"error": "no shared seq_id between the two score files"}
    lab = np.array([a[s][0] for s in shared])
    keep = np.ones(len(shared), dtype=bool)
    for i, s in enumerate(shared):
        layer = a[s][1]
        # strict denominator: positives, plus negatives from the hard/matched pool only
        keep[i] = lab[i] == 1 or ("matched" in str(layer) or "hard" in str(layer))
    sa = np.array([a[s][2] for s in shared])[keep]
    sb = np.array([b[s][2] for s in shared])[keep]
    lb = lab[keep]
    if lb.sum() == 0 or (lb == 0).sum() == 0:
        return {"error": "strict denominator empty after filtering", "n": int(keep.sum())}

    def sens(scores: np.ndarray) -> float:
        """Sensitivity at 1% FPR, using the paper's operating rule.

        The threshold is the (k+1)-th largest negative score with k = floor(0.01 * n_neg),
        not a numpy quantile: the quantile interpolates between negatives and lands on a
        different threshold whenever the allowed false-positive count is small, which is
        every strict-denominator subset. Using it here would make the paired delta disagree
        with the point estimates the rest of the thesis reports.
        """
        return sensitivity_at_fpr(lb, scores)

    obs = sens(sa) - sens(sb)
    rng = np.random.default_rng(seed)
    idx_pos = np.flatnonzero(lb == 1)
    idx_neg = np.flatnonzero(lb == 0)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        p = rng.choice(idx_pos, idx_pos.size, replace=True)
        n = rng.choice(idx_neg, idx_neg.size, replace=True)
        pick = np.concatenate([p, n])
        lab_b = lb[pick]
        sa_b, sb_b = sa[pick], sb[pick]
        deltas[i] = sensitivity_at_fpr(lab_b, sa_b) - sensitivity_at_fpr(lab_b, sb_b)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "n_paired": int(len(sa)),
        "n_pos": int(lb.sum()),
        "n_neg": int((lb == 0).sum()),
        "delta_matched": round(float(obs), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided": round(float(2 * min((deltas <= 0).mean(), (deltas >= 0).mean())), 4),
        "n_boot": n_boot,
        "seed": seed,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--scores", action="append", default=[],
                    help="NAME=path for per-peptide scores (LORA=..., C1=..., V7A=...)")
    ap.add_argument("--json")
    args = ap.parse_args()

    rep = load(args.report)
    result = rep.get("result") or {}
    models = rep.get("models") or result.get("models") or {}
    # The report nests per-arm numbers under result["models"]; a flat lookup would return
    # an empty dict and read as "no data" rather than "wrong path".
    if not models and "result" in models:
        models = models["result"].get("models", {})

    rows = {}
    for name, blob in models.items():
        rows[name] = {
            "auroc": blob.get("auroc"),
            "matched_only": (blob.get("sensitivity") or {}).get("matched_only"),
            "mixed": (blob.get("sensitivity") or {}).get("mixed"),
            "weak_only": (blob.get("sensitivity") or {}).get("weak_only"),
        }

    primary_name = "LORA_M3" if "LORA_M3" in rows else (next(iter(rows), None))
    primary = rows.get(primary_name, {})
    value = primary.get("matched_only")

    problems = []
    if value is None:
        problems.append("no matched_only sensitivity in the report")
    if not result.get("scores_csv"):
        problems.append("per-peptide scores were not persisted - the arm cannot be paired")
    if rep.get("status") != "OK":
        problems.append(f"report status is {rep.get('status')}")

    out = {
        "criterion": "B: v10 LoRA sensitivity at 1% FPR, matched_only denominator",
        "threshold_master": GATE_B_MASTER,
        "threshold_sci": GATE_B_SCI,
        "baseline": {"arm": "v7-A", "matched_only": V7A_MATCHED,
                     "note": "the strict-denominator reference; v6 mixed 0.4018 is not "
                             "comparable and is not used"},
        "backbone": BACKBONE,
        "rows": rows,
        "problems": problems,
        "smoke": bool((rep.get("schedule") or {}).get("smoke")),
    }

    if out["smoke"]:
        out["verdict"] = "SMOKE_ONLY"
        out["reading"] = "plumbing run - the numbers validate the path, nothing else"
        out["may_claim"] = ["that the trainable-backbone path runs end to end"]
        out["may_not_claim"] = ["any statement about the ceiling", "any comparison to v6-v9"]
    elif value is None:
        out["verdict"] = "NOT_EVALUABLE"
        out["reading"] = "the report does not contain the endpoint the criterion names"
        out["may_claim"] = []
        out["may_not_claim"] = ["anything about whether a trainable backbone closes the gap"]
    else:
        margin = round(float(value) - GATE_B_MASTER, 4)
        delta_vs_v7a = round(float(value) - V7A_MATCHED, 4)
        out["margin_master"] = margin
        out["margin_sci"] = round(float(value) - GATE_B_SCI, 4)
        out["delta_vs_v7a"] = delta_vs_v7a
        if value >= GATE_B_MASTER:
            out["verdict"] = "PASS"
            out["reading"] = (
                "a trainable backbone clears the gate the frozen arms could not - the "
                "boundary was a trainability problem after all")
            out["may_claim"] = [
                f"with LoRA on the 35M backbone, sensitivity at 1% FPR is {value:.4f} on the "
                f"strict denominator, clearing the 0.55 master line",
                "the frozen arms' ceiling was attributable, at least in part, to the "
                "backbone being held fixed",
            ]
            out["may_not_claim"] = [
                "that full fine-tuning would do better - untested",
                "that the gain transfers to other negative pools - untested",
            ]
        else:
            out["verdict"] = "FAIL"
            out["reading"] = (
                "letting the backbone train did not move the strict number to the gate, so "
                "the ceiling is not a frozen-backbone artefact either; with v6-v9 the "
                "exclusion chain over downstream components is closed")
            out["may_claim"] = [
                f"with LoRA (rank 8, alpha 16) on the 35M backbone, sensitivity at 1% FPR is "
                f"{value:.4f} on the strict denominator"
                + (f", a change of {delta_vs_v7a:+.4f} against v7-A" if abs(delta_vs_v7a) < 1e-9
                   else f", {delta_vs_v7a:+.4f} against v7-A's {V7A_MATCHED:.4f}"),
                "the ceiling is not explained by the backbone being frozen, by the fusion "
                "path, by the representation scale, or by the operating rule",
            ]
            out["may_not_claim"] = [
                "that the ceiling is inherent to the task or to AMP recognition in general - "
                "no run here tests that",
                "that the backbone cannot learn - only that adapting it did not reach the gate",
                "that full fine-tuning would fail - it was never run",
            ]

    # Optional paired test against a reference arm, if both score files were supplied.
    score_paths = dict(p.split("=", 1) for p in args.scores if "=" in p)
    if "LORA" in score_paths:
        lora = read_scores(score_paths["LORA"])
        for ref_name, ref_path in score_paths.items():
            if ref_name == "LORA":
                continue
            ref = read_scores(ref_path)
            out.setdefault("paired", {})[ref_name] = paired_bootstrap(lora, ref)

    text = [f"verdict: {out['verdict']}  (reading {out['reading']})"]
    if "margin_master" in out:
        text.append(f"primary matched_only: {value:.4f}  margin to 0.55: {out['margin_master']:+.4f}")
    if problems:
        text.append("problems: " + "; ".join(problems))
    for line in out.get("may_claim", []):
        text.append(f"  may claim: {line}")
    for line in out.get("may_not_claim", []):
        text.append(f"  must not claim: {line}")
    print("\n".join(text))

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
        print(f"written: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
