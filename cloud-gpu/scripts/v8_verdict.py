#!/usr/bin/env python3
"""Read the v8 report, check it against the pre-registered protocol, print the verdict.

Run this the moment the results land. It exists so the verdict is computed from the
report rather than read off it by eye - the whole point of pre-registering three
outcomes is that the one you get is decided by the numbers, not by the writing.

What it checks, in order:

1. the arms actually ran with the backbone and layer the protocol specifies
2. the pass criterion is applied on ``matched_only``, the strict denominator
3. thresholds come from THESIS_STANDARD_MASTER (0.55 master's, 0.70 SCI reference)
4. if both arms are present, whether the mid-layer arm differs from the last-layer arm
5. every claim the thesis may make, and the ones it may not

Usage
-----
  v8_verdict.py cloud-gpu/results/v8-e1-20261202/v8_report.json \
                 [cloud-gpu/results/v8-e2-20261202/v8_report.json] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys

#: From THESIS_STANDARD_MASTER_2026-12-01.md section 1. Do not edit these here; edit the
#: standard and the protocol together, or the thesis and the code disagree.
GATE_B_MASTER = 0.55
GATE_B_SCI = 0.70
PROTOCOL_ARMS = {"E1": {"repr_layer": 33, "embed_dim": 1280},
                 "E2": {"repr_layer": 24, "embed_dim": 1280}}


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def summarise(report, arm):
    """Per-model numbers for one arm.

    The path is report["arms"][arm]["result"]["models"]: v8_train.py stores a dict of
    per-arm records, so dropping the [arm] level yields None for every arm and the verdict
    collapses to NOT_EVALUABLE without any error. That is what happened on the first draft.
    """
    models = (((report.get("arms") or {}).get(arm) or {}).get("result") or {}).get("models") or {}
    out = {}
    for name, entry in models.items():
        if not entry or entry.get("status") == "no_checkpoints":
            out[name] = None
            continue
        out[name] = {
            "auroc": entry.get("auroc"),
            "auroc_ci": entry.get("auroc_ci"),
            "matched_only": (entry.get("sensitivity") or {}).get("matched_only"),
            "mixed": (entry.get("sensitivity") or {}).get("mixed"),
            "weak_only": (entry.get("sensitivity") or {}).get("weak_only"),
            "pauc": entry.get("pauc_at_target_fpr"),
        }
    return out


def check_arm(name, report, problems):
    """Confirm the arm ran the backbone and layer the protocol fixed."""
    spec = PROTOCOL_ARMS.get(name)
    arm = (report.get("arms") or {}).get(name) or {}
    got = (arm.get("spec") or {})
    if not spec:
        problems.append(f"{name}: not a pre-registered arm")
        return
    if got.get("repr_layer") not in (None, spec["repr_layer"]):
        problems.append(f"{name}: ran layer {got.get('repr_layer')}, "
                        f"protocol says {spec['repr_layer']}")
    if got.get("embed_dim") not in (None, spec["embed_dim"]):
        problems.append(f"{name}: embed_dim {got.get('embed_dim')}, "
                        f"protocol says {spec['embed_dim']}")
    meta = ((arm.get("result") or {}).get("feature_meta") or {})
    if meta.get("backend") not in (None, "fair-esm"):
        problems.append(f"{name}: feature backend was {meta.get('backend')!r}, "
                        "not fair-esm - numbers are meaningless")
    if meta.get("embed_dim") not in (None, spec["embed_dim"]):
        problems.append(f"{name}: stored features are {meta.get('embed_dim')}-dim, "
                        f"not {spec['embed_dim']}")
    status = (arm.get("result") or {}).get("status")
    if status not in ("OK", None):
        problems.append(f"{name}: arm status {status!r} - not a comparable result")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    problems: list[str] = []
    arms: dict[str, dict] = {}
    for path in args.reports:
        report = load(path)
        ran = ((report.get("protocol") or {}).get("ran") or [])
        for arm in ran:
            check_arm(arm, report, problems)
            arms[arm] = summarise(report, arm)
        if not ran:
            problems.append(f"{path}: no arm recorded as having run")

    if problems:
        print("PROTOCOL VIOLATIONS - the numbers below may not be used as stated:\n")
        for p in problems:
            print(f"  - {p}")
        print()

    rows = {}
    for arm, models in arms.items():
        for model in ("M1", "M2", "M3"):
            s = models.get(model)
            if not s:
                continue
            rows[f"{arm}/{model}"] = s

    print(f"{'arm/model':<10} {'AUROC':>8} {'matched':>8} {'mixed':>8} {'weak':>8} "
          f"{'pAUC':>7}")
    for key, s in rows.items():
        def f(v):
            return "   -  " if v is None else f"{v:6.4f}"
        print(f"{key:<10} {f(s['auroc'])} {f(s['matched_only'])} {f(s['mixed'])} "
              f"{f(s['weak_only'])} {f(s['pauc'])}")

    # Gate B is M3 on the strict denominator. Judging it on any other cell is the exact
    # self-flattery the three-denominator rule exists to prevent.
    best_arm, best = None, None
    for arm in arms:
        v = (arms[arm].get("M3") or {}).get("matched_only")
        if v is not None and (best is None or v > best):
            best_arm, best = arm, v

    out = {"criterion": "B: M3 sensitivity at 1% FPR, matched_only denominator",
           "threshold_master": GATE_B_MASTER, "threshold_sci": GATE_B_SCI,
           "rows": rows, "problems": problems}

    if best is None:
        out["verdict"] = "NOT_EVALUABLE"
        print("\nNOT EVALUABLE: no arm produced an M3 matched_only sensitivity.")
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1, ensure_ascii=False)
        return 1

    out.update({"best_arm": best_arm, "best_matched_only": best,
                "margin_master": round(best - GATE_B_MASTER, 4),
                "margin_sci": round(best - GATE_B_SCI, 4)})

    print(f"\nbest arm: {best_arm}, M3 matched_only = {best:.4f}")
    print(f"  vs master's threshold {GATE_B_MASTER}: "
          f"{'PASS' if best >= GATE_B_MASTER else 'FAIL'} "
          f"({best - GATE_B_MASTER:+.4f})")
    print(f"  vs SCI threshold      {GATE_B_SCI}: "
          f"{'PASS' if best >= GATE_B_SCI else 'FAIL'} ({best - GATE_B_SCI:+.4f})")

    if best >= GATE_B_MASTER:
        out["verdict"] = "PASS"
        out["reading"] = 1
        out["may_claim"] = [
            "gate B passes on the strict denominator at master's level",
            "the 35M frozen representation was the binding constraint on this task",
        ]
        out["may_not_claim"] = [
            f"any advantage over published methods using a different negative pool",
            f"that the SCI threshold is met" if best < GATE_B_SCI else "",
        ]
    elif best >= 0.45:
        out["verdict"] = "FAIL_BUT_IMPROVED"
        out["reading"] = 2
        out["may_claim"] = ["the boundary moved; the gain over 35M is quantified",
                            "gate B is still not met, reported as not met"]
        out["may_not_claim"] = ["that representation size is sufficient",
                                "any claim resting on the mixed pool"]
    else:
        out["verdict"] = "FAIL"
        out["reading"] = 3
        # The excluded explanations depend on how many arms actually reported. Claiming
        # "two layers" when only one arm finished is the kind of quiet over-claim this
        # whole file exists to prevent, so build the sentence from what is present.
        layers_tested = sorted({str(PROTOCOL_ARMS[a]["repr_layer"]) for a in arms
                                if a in PROTOCOL_ARMS})
        parts = ["at the representation scales tested"]
        if len(layers_tested) > 1:
            parts.append(f"at layers {', '.join(layers_tested)}")
        else:
            parts.append(f"at layer {layers_tested[0]} only" if layers_tested
                         else "at one layer")
        parts.append("with two pre-registered selection rules")
        out["may_claim"] = [
            " ".join(parts) + ", sensitivity at 1% FPR stays below 0.45 on the strict "
            "denominator",
        ]
        out["layers_evaluated"] = layers_tested
        out["may_not_claim"] = [
            "that representation scale has been excluded as a factor",
            "that a trainable backbone would not help - it was never tested",
        ]
    out["may_not_claim"] = [c for c in out["may_not_claim"] if c]

    if len(arms) == 2 and all((arms[a].get("M3") or {}).get("matched_only") is not None
                              for a in arms):
        e1 = arms["E1"]["M3"]["matched_only"]
        e2 = arms["E2"]["M3"]["matched_only"]
        out["layer_effect_E2_minus_E1"] = round(e2 - e1, 4)
        print(f"\nlayer effect (E2 layer 24 minus E1 layer 33): {e2 - e1:+.4f}")
        if abs(e2 - e1) < 0.02:
            out["layer_reading"] = ("no material difference between the last layer and "
                                    "layer 24 on this task")
        elif e2 > e1:
            out["layer_reading"] = ("layer 24 is better, consistent with Rives 2021 "
                                    "reporting mid-layer structure")
        else:
            out["layer_reading"] = ("the last layer is better here; the mid-layer claim "
                                    "does not transfer to AMP activity")

    print("\nmay claim:")
    for c in out["may_claim"]:
        print(f"  + {c}")
    print("may NOT claim:")
    for c in out["may_not_claim"]:
        print(f"  - {c}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
    return 0 if not problems else 4


if __name__ == "__main__":
    raise SystemExit(main())
