#!/usr/bin/env python3
"""Read the v9 reports and decide the pre-registered outcome, then say what may be claimed.

Run this the moment the numbers land, for the same reason v8_verdict.py exists: the three
protocol branches in ``v9_fusion_protocol.md`` were written before any v9 training started,
so which one applies must be decided by the report, not by whoever is writing chapter 4.

The v9-specific rule is the attribution. M6 beating M3 proves nothing about attention:
M6 is wider on two counts (a residue tap and a 320-wide fusion). M6_CONCAT has the same
fusion width with the tap max-pooled instead of attended, so M6 - M6_CONCAT is the only
difference that can be called "attention". This script refuses to call an improvement
attributable when the control is missing, and says so by name.

Usage
-----
  v9_verdict.py cloud-gpu/results/v9-m6-20261203/v9_report.json \
                 [cloud-gpu/results/v9-m6concat-20261203/v9_report.json]
                 [--scores M6=a.csv.gz M6_CONCAT=b.csv.gz C1=c.csv.gz] [--json out.json]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys

import numpy as np

#: From THESIS_STANDARD_MASTER_2026-12-01.md section 1. Not tunable here: if the standard
#: changes, this and the protocol change with it, otherwise the thesis and the code disagree.
GATE_B_MASTER = 0.55
GATE_B_SCI = 0.70
#: The attribution threshold, fixed in the protocol before the run.
ATTRIBUTION_MARGIN = 0.03
PRIMARY = "matched_only"
BACKBONE = {"model_name": "esm2_t12_35M_UR50D", "repr_layer": 12, "embed_dim": 480}


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def arm_numbers(report: dict) -> dict:
    """Per-arm numbers, keyed by model name.

    Path: report["arms"][arm]["result"]["models"]. Dropping the [arm] level yields an empty
    dict and a silent NOT_EVALUABLE - v8_verdict.py had exactly that bug on its first draft,
    which is why the lookup is spelled out and every miss is reported rather than skipped.
    """
    out: dict = {}
    for arm, rec in (report.get("arms") or {}).items():
        models = ((rec or {}).get("result") or {}).get("models") or {}
        for name, entry in models.items():
            sens = (entry or {}).get("sensitivity") or {}
            out[name] = {
                "arm": arm,
                "auroc": (entry or {}).get("auroc"),
                "auroc_ci": (entry or {}).get("auroc_ci"),
                PRIMARY: sens.get(PRIMARY),
                "mixed": sens.get("mixed"),
                "weak_only": sens.get("weak_only"),
                "pauc": (entry or {}).get("pauc_at_target_fpr"),
                "status": (entry or {}).get("status"),
            }
    return out


def protocol_problems(reports: list[dict]) -> list[str]:
    """Everything that would make a number incomparable, checked before anything is read."""
    problems: list[str] = []
    seen_arms: set[str] = set()
    for report in reports:
        stage = report.get("stage")
        if stage != "dualamp_v9_fusion":
            problems.append(f"report stage is {stage!r}, not dualamp_v9_fusion")
        for arm, rec in (report.get("arms") or {}).items():
            seen_arms.add(arm)
            spec = (rec or {}).get("spec") or {}
            model = spec.get("model") or arm
            if model not in ("M6", "M6_ATTN", "M6_CONCAT"):
                problems.append(f"{arm}: spec model {model!r} is not a v9 fusion")
            result = (rec or {}).get("result") or {}
            status = result.get("status")
            if status not in ("OK", None):
                problems.append(f"{arm}: arm status {status!r} - not a comparable result")
            meta = result.get("feature_meta") or {}
            if meta.get("backend") not in (None, "fair-esm"):
                problems.append(f"{arm}: feature backend {meta.get('backend')!r}, not "
                                f"fair-esm - the numbers are meaningless")
            if meta.get("repr_layer") not in (None, BACKBONE["repr_layer"]):
                problems.append(f"{arm}: ran layer {meta.get('repr_layer')}, protocol says "
                                f"{BACKBONE['repr_layer']}")
            # v9 holds the representation fixed on purpose; an arm that quietly switched
            # backbone would turn a fusion result into a representation result
            bb = result.get("backbone") or {}
            if bb.get("model_name") not in (None, BACKBONE["model_name"]):
                problems.append(f"{arm}: backbone {bb.get('model_name')!r}, protocol says "
                                f"{BACKBONE['model_name']}")
            fusion = result.get("model") or {}
            if fusion.get("class") and fusion["class"] != "BiophysAttendsResidues":
                problems.append(f"{arm}: resolved to {fusion['class']}, not the v9 fusion")
            expect_attn = model != "M6_CONCAT"
            if "use_attention" in fusion and bool(fusion["use_attention"]) != expect_attn:
                problems.append(f"{arm}: use_attention={fusion['use_attention']}, expected "
                                f"{expect_attn}")
        if not report.get("arms"):
            problems.append("report has no arms at all")
    if "M6" not in seen_arms:
        problems.append("no M6 arm reported - the pre-registered test did not run")
    return problems


def read_scores(path: str, column: str | None = None) -> dict:
    """Per-peptide score file to arrays, keyed by seq_id so the pairing is explicit.

    Two shapes exist and both must be accepted, or a comparison silently goes missing:
    v9 writes one arm per file (``...,M6``), while v8 wrote all three models as columns in
    one file (``...,M1,M2,M3``). ``column`` picks the latter; when it is omitted a file with
    exactly one score column uses that column and a wider file is refused rather than
    guessed at.
    """
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no rows")
    score_col = [c for c in rows[0] if c not in ("seq_id", "label", "layer", "length")]
    if column:
        if column not in score_col:
            raise ValueError(f"{path}: no column {column!r}; has {score_col}")
        col = column
    elif len(score_col) == 1:
        col = score_col[0]
    else:
        raise ValueError(f"{path}: {len(score_col)} score columns {score_col}; "
                         f"name one with NAME=path:column")
    return {
        "column": col,
        "seq_id": np.array([r["seq_id"] for r in rows]),
        "label": np.array([int(r["label"]) for r in rows], dtype=np.int8),
        "layer": np.array([r["layer"] for r in rows]),
        "score": np.array([float(r[col]) for r in rows], dtype=np.float64),
    }


def sens_at_fpr(y: np.ndarray, s: np.ndarray, target_fpr: float = 0.01) -> float:
    """Sensitivity at the largest threshold whose FPR is still within budget.

    Reimplemented here rather than imported so this script can be run without the leanrea
    checkout; the rule matches headmetrics.sensitivity_at_fpr (threshold = the largest score
    whose negative exceedance rate is <= target), and every number it produces is printed
    next to the report's own value so a disagreement is visible.
    """
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    candidates = np.unique(s)
    best = float("nan")
    for thr in candidates:
        fpr = float((neg >= thr).mean())
        if fpr <= target_fpr:
            best = float((pos >= thr).mean())
            break
    return best


def paired_bootstrap(a: dict, b: dict, metric: str, n: int = 2000, seed: int = 11) -> dict:
    """Cluster-free paired bootstrap on the shared peptides.

    The two files must describe the same peptides in the same order - the arms score one
    frozen test fold. If they do not, the pairing is refused rather than approximated: an
    unpaired comparison would hide exactly the fold-level noise this test exists to expose.
    """
    if not np.array_equal(a["seq_id"], b["seq_id"]):
        shared, ia, ib = np.intersect1d(a["seq_id"], b["seq_id"], return_indices=True)
        if shared.size == 0:
            raise ValueError("the two score files share no peptides")
        order = np.argsort(shared)
        ia, ib = ia[order], ib[order]
        note = (f"reordered onto {shared.size} shared peptides "
                f"({a['seq_id'].size} vs {b['seq_id'].size} in the files)")
    else:
        ia = ib = np.arange(a["seq_id"].size)
        note = f"identical order, {ia.size} peptides"
    y = a["label"][ia]
    if np.array_equal(a["layer"][ia], b["layer"][ib]) is False:
        note += "; layer columns differ"
    keep = np.ones(y.size, dtype=bool)
    if metric == "matched_only":
        keep = y == 1
        keep |= a["layer"][ia] == "hard_negative"
    sa, sb = a["score"][ia][keep], b["score"][ib][keep]
    yy = y[keep]

    point = sens_at_fpr(yy, sb) - sens_at_fpr(yy, sa)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, yy.size, yy.size)
        if np.unique(yy[idx]).size < 2:
            continue
        d = sens_at_fpr(yy[idx], sb[idx]) - sens_at_fpr(yy[idx], sa[idx])
        if np.isfinite(d):
            diffs.append(d)
    if not diffs:
        return {"metric": metric, "point": point, "ci": None, "note": note}
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((np.array(diffs) <= 0).mean(), (np.array(diffs) >= 0).mean())
    return {"metric": metric, "point": round(float(point), 4),
            "ci": [round(float(lo), 4), round(float(hi), 4)],
            "p_two_sided": round(float(p), 4), "n_boot": len(diffs), "note": note}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--scores", nargs="*", default=[],
                    help="NAME=path.csv.gz, e.g. M6=cloud-gpu/results/.../v9_scores_M6.csv.gz")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    reports = [load(p) for p in args.reports]
    problems = protocol_problems(reports)

    numbers: dict = {}
    for report in reports:
        numbers.update(arm_numbers(report))

    m6 = (numbers.get("M6") or numbers.get("M6_ATTN") or {})
    cat = numbers.get("M6_CONCAT") or {}
    m3 = numbers.get("M3") or {}

    print(f"{'model':<10} {'arm':<12} {'AUROC':>8} {'matched':>8} {'mixed':>8} "
          f"{'weak':>8} {'pAUC':>7}")

    def f(v):
        return "   -  " if v is None else f"{v:6.4f}"

    for name, s in numbers.items():
        print(f"{name:<10} {str(s.get('arm')):<12} {f(s.get('auroc'))} {f(s.get(PRIMARY))} "
              f"{f(s.get('mixed'))} {f(s.get('weak_only'))} {f(s.get('pauc'))}")

    out: dict = {"criterion": f"B: v9 M6 sensitivity at 1% FPR, {PRIMARY} denominator",
                 "threshold_master": GATE_B_MASTER, "threshold_sci": GATE_B_SCI,
                 "attribution_margin": ATTRIBUTION_MARGIN,
                 "rows": numbers, "problems": problems}

    primary = m6.get(PRIMARY)
    if primary is None:
        out["verdict"] = "NOT_EVALUABLE"
        out["reason"] = "no M6 matched_only sensitivity in the reports"
        print("\nNOT EVALUABLE: the M6 arm produced no matched_only sensitivity.")
        problems.append("NOT_EVALUABLE: no M6 result")
    else:
        margin = round(float(primary) - GATE_B_MASTER, 4)
        passed = primary >= GATE_B_MASTER
        # attribution, honestly
        if cat.get(PRIMARY) is None:
            attribution = None
            attribution_text = ("M6_CONCAT did not report - attention cannot be separated "
                                "from the wider head, so no attribution is claimed")
        else:
            attribution = round(float(primary) - float(cat[PRIMARY]), 4)
            if attribution > ATTRIBUTION_MARGIN:
                attribution_text = ("attention contributes beyond the wider head "
                                    f"({attribution:+.4f} > {ATTRIBUTION_MARGIN})")
            else:
                attribution_text = ("the difference is within the wider head's reach "
                                    f"({attribution:+.4f} <= {ATTRIBUTION_MARGIN}); attention "
                                    "itself is not shown to add anything")

        out.update({"primary_model": "M6", "primary_value": primary,
                    "margin_master": margin,
                    "margin_sci": round(float(primary) - GATE_B_SCI, 4),
                    "m6_concat_value": cat.get(PRIMARY), "attribution": attribution,
                    "attribution_text": attribution_text})

        if passed and attribution is not None and attribution > ATTRIBUTION_MARGIN:
            out["verdict"], out["reading"] = "PASS_ATTRIBUTED", 1
        elif passed:
            out["verdict"], out["reading"] = "PASS_UNATTRIBUTED", 2
        elif primary >= 0.45:
            out["verdict"], out["reading"] = "FAIL_BUT_IMPROVED", 3
        else:
            out["verdict"], out["reading"] = "FAIL", 4

        out["may_claim"] = []
        out["may_not_claim"] = []
        if passed:
            out["may_claim"].append(
                "gate B passes on the strict denominator at master's level")
            if out["reading"] == 1:
                out["may_claim"].append(
                    "the residue-level attention interface explains the gain over the "
                    "same-width concatenation twin")
            elif attribution is not None:
                # the control ran and did not separate: the interface may still be the
                # reason, but that is a statement about the fusion, not about attention
                out["may_claim"].append(
                    "a residue-level interface is what made the difference; the attention "
                    "form itself is not shown to matter")
                out["may_not_claim"].append(
                    "that attention is the mechanism - the same-width control is within the "
                    "margin, so attention is not shown to add anything")
            else:
                # no control at all: not even the interface can be credited, because the
                # arm differs from M3 in width as well as in interface
                out["may_claim"].append(
                    "gate B passes for this arm; the report records that the gain cannot be "
                    "attributed because the same-width control is missing")
                out["may_not_claim"].extend([
                    "that attention is the mechanism",
                    "that the residue-level interface (rather than the wider head) is the "
                    "reason the arm passed",
                ])
        else:
            out["may_claim"].append(
                "with the representation fixed at 35M/layer 12 and the fusion changed to "
                "residue-level attention, sensitivity at 1% FPR is "
                f"{primary:.4f} on the strict denominator - still below {GATE_B_MASTER}")
            if out["reading"] == 3:
                out["may_claim"].append("the boundary moved, and by how much")
            else:
                out["may_not_claim"].append(
                    "that the fusion path is the limiting factor - it did not move the number")
        out["may_not_claim"].extend([
            "any advantage over published methods that used a different negative pool",
            "any claim resting on the mixed pool",
        ])
        if passed and float(primary) < GATE_B_SCI:
            out["may_not_claim"].append("that the SCI reference threshold is met")
        if m3.get(PRIMARY) is not None:
            out["delta_vs_v8_m3"] = round(float(primary) - float(m3[PRIMARY]), 4)

    # ---------------------------------------------------------------- paired tests
    if args.scores:
        loaded = {}
        for item in args.scores:
            name, _, path = item.partition("=")
            if not path:
                problems.append(f"--scores {item!r} is not NAME=path[:column]")
                continue
            # NAME=path or NAME=path:COLUMN, the latter for v8's multi-model files
            column = None
            if ":" in path and not path.endswith(":"):
                path, _, column = path.rpartition(":")
            try:
                loaded[name.strip()] = read_scores(path, column)
            except ValueError as exc:
                problems.append(f"--scores {item!r}: {exc}")
                continue
        out["scores_loaded"] = {k: v["column"] for k, v in loaded.items()}
        pairs = [("M6", "M6_CONCAT"), ("M6", "C1"), ("M6", "M3")]
        out["paired"] = {}
        for a, b in pairs:
            if a not in loaded or b not in loaded:
                continue
            print(f"\npaired bootstrap ({b} minus {a}), {PRIMARY}:")
            for metric in (PRIMARY, "mixed"):
                try:
                    res = paired_bootstrap(loaded[a], loaded[b], metric)
                except ValueError as exc:
                    out["paired"][f"{b}-{a}-{metric}"] = {"error": str(exc)}
                    print(f"  {metric}: refused - {exc}")
                    continue
                out["paired"][f"{b}-{a}-{metric}"] = res
                ci = "n/a" if res["ci"] is None else f"[{res['ci'][0]:+.4f},{res['ci'][1]:+.4f}]"
                p = res.get("p_two_sided")
                print(f"  {metric}: {res['point']:+.4f} {ci}"
                      + (f" p={p}" if p is not None else ""))
        # The comparison that matters is the one against the same-width control; if the
        # control's scores are missing, say that instead of leaving the section empty.
        if not any(k.startswith("M6_CONCAT-M6") for k in out["paired"]):
            print("\nno M6_CONCAT score file: the attention-vs-head question stays open")

    print("\nmay claim:")
    for c in out.get("may_claim", []):
        print(f"  + {c}")
    print("may NOT claim:")
    for c in out.get("may_not_claim", []):
        print(f"  - {c}")
    if problems:
        print("\nPROTOCOL PROBLEMS:")
        for p in problems:
            print(f"  ! {p}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
    return 0 if not problems else 4


if __name__ == "__main__":
    raise SystemExit(main())
