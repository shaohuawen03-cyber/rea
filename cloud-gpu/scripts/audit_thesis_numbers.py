"""Audit thesis numbers against the report JSONs they claim to come from.

Written after the same mistake was found in four places: v6's mixed-pool sensitivity
(0.4018) had been quoted as if it were the strict-denominator baseline, and in one table it
sat in the same row as a genuine ``matched_only`` value from a different run. Nothing in the
pipeline could have caught that - the number was real, it was just answering a different
question.

This script does not try to parse prose. It holds an explicit registry of claims: a value,
the exact denominator it belongs to, the JSON path it must equal, and the markdown files
that are allowed to contain it. For every claim it checks

  * the value still matches the report (catches a re-run or a transcription slip), and
  * each file that the claim says should quote it actually does.

Claims are keyed by denominator, so ``v6/mixed`` and ``v7/matched_only`` cannot be silently
swapped: they are separate entries pointing at separate files.

Run: python cloud-gpu/scripts/audit_thesis_numbers.py [--quiet]
Exit code 0 = every claim verified, 1 = at least one mismatch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "cloud-gpu" / "results"
THESIS = REPO / "cloud-gpu" / "thesis"

V7_A = RES / "v7-train-ab5-20261201-f73" / "arm_A_v7_arm_A_report.json"
V7_B = RES / "v7-train-ab5-20261201-f73" / "arm_B_v7_arm_B_report.json"
V8_E1 = RES / "v8-e1-20261202-o2" / "arm_E1_v8_arm_E1_report.json"
V8_E2 = RES / "v8-e2-20261202-eo2" / "arm_E2_v8_arm_E2_report.json"
V6 = RES / "dualamp-v6-r5-20261130-f55" / "v6_report.json"
V9_M6 = RES / "v9-m6-20261203-out" / "arm_M6_v9_arm_M6_report.json"
V9_CAT = RES / "v9-m6concat-20261203-r3-out" / "arm_M6_CONCAT_v9_arm_M6_CONCAT_report.json"
C1 = RES / "v8-c1b-20261203-out2" / "arm_C1_v8_arm_C1_report.json"

# (claim id, file, json path, expected value, tolerance, files allowed to quote it)
# The "allowed to quote" list is deliberately short: a value that shows up in a chapter it
# is not listed for is either new text that needs review or a stale copy.
CLAIMS: list[tuple[str, Path, tuple[str, ...], float, float, tuple[str, ...]]] = [
    # --- v7 arm A: the 35M reference. This is the ONLY 35M run with all three denominators.
    ("35M M3 auroc", V7_A, ("models", "M3", "auroc"), 0.903773, 5e-6,
     ("ch4_results.md",)),
    ("35M M3 matched_only", V7_A, ("models", "M3", "sensitivity", "matched_only"), 0.3746, 5e-5,
     ("ch4_results.md", "ch5_discussion.md", "ch6_conclusion.md")),
    ("35M M3 mixed", V7_A, ("models", "M3", "sensitivity", "mixed"), 0.4072, 5e-5,
     ("ch4_results.md", "ch5_discussion.md", "ch6_conclusion.md")),
    ("35M M3 weak_only", V7_A, ("models", "M3", "sensitivity", "weak_only"), 0.5566, 5e-5,
     ("ch4_results.md", "ch5_discussion.md", "ch6_conclusion.md")),
    ("35M M1 matched_only", V7_A, ("models", "M1", "sensitivity", "matched_only"), 0.2964, 5e-5,
     ("ch4_results.md",)),
    ("35M M2 matched_only", V7_A, ("models", "M2", "sensitivity", "matched_only"), 0.3758, 5e-5,
     ("ch4_results.md",)),
    # --- v7 arm B: the selection-metric control.
    ("arm B M3 mixed", V7_B, ("models", "M3", "sensitivity", "mixed"), 0.4018, 5e-5,
     ("ch4_results.md", "ch6_conclusion.md")),
    ("arm B M3 matched_only", V7_B, ("models", "M3", "sensitivity", "matched_only"), 0.3715, 5e-5,
     ("ch4_results.md", "ch3_method.md")),
    ("arm A M1 matched_only", V7_A, ("models", "M1", "sensitivity", "matched_only"), 0.2964, 5e-5,
     ("ch4_results.md",)),
    ("arm B M1 matched_only", V7_B, ("models", "M1", "sensitivity", "matched_only"), 0.2991, 5e-5,
     ("ch4_results.md",)),
    ("arm A M2 matched_only", V7_A, ("models", "M2", "sensitivity", "matched_only"), 0.3758, 5e-5,
     ("ch4_results.md",)),
    ("arm B M2 matched_only", V7_B, ("models", "M2", "sensitivity", "matched_only"), 0.3688, 5e-5,
     ("ch4_results.md",)),
    ("arm B M3 weak_only", V7_B, ("models", "M3", "sensitivity", "weak_only"), 0.5912, 5e-5,
     ("ch4_results.md",)),
    # --- v6: mixed denominator ONLY. v6 never computed matched_only; see the guard below.
    # v6 predates the three-denominator schema: it has a single scalar
    # sensitivity_at_1pct_fpr, which is the MIXED denominator. Do not "fix" this path to
    # match v7/v8 - the absence of the dict is the historical fact being asserted.
    ("v6 M3 mixed", V6, ("heldout", "models", "M3", "sensitivity_at_1pct_fpr"), 0.4018, 5e-5,
     ("ch3_method.md", "ch4_results.md", "ch6_conclusion.md")),
    # --- v8: 650M, same fold.
    ("650M E1 M3 auroc", V8_E1, ("models", "M3", "auroc"), 0.90791, 5e-5,
     ("ch4_results.md", "ch5_discussion.md", "ch6_conclusion.md")),
    ("650M E1 M3 matched_only", V8_E1, ("models", "M3", "sensitivity", "matched_only"),
     0.3819, 5e-5, ("ch4_results.md", "ch5_discussion.md", "ch6_conclusion.md")),
    ("650M E1 M3 mixed", V8_E1, ("models", "M3", "sensitivity", "mixed"), 0.4067, 5e-5,
     ("ch4_results.md", "ch6_conclusion.md")),
    ("650M E2 M3 matched_only", V8_E2, ("models", "M3", "sensitivity", "matched_only"),
     0.3498, 5e-5, ("ch4_results.md",)),
    # --- v9 M6: the fusion arm. One model per arm, so the paths are one level shallower.
    ("M6 auroc", V9_M6, ("models", "M6", "auroc"), 0.900998, 5e-5, ("ch4_results.md",)),
    ("M6 matched_only", V9_M6, ("models", "M6", "sensitivity", "matched_only"), 0.3697, 5e-5,
     ("ch4_results.md", "ch6_conclusion.md")),
    ("M6 mixed", V9_M6, ("models", "M6", "sensitivity", "mixed"), 0.4027, 5e-5,
     ("ch4_results.md",)),
    ("M6 pauc", V9_M6, ("models", "M6", "pauc_at_target_fpr"), 0.6756, 5e-5,
     ("ch4_results.md",)),
    ("M6 attention max weight", V9_M6, ("attention_dump", "max_weight_mean"), 0.3969, 5e-5,
     ("ch4_results.md",)),
    ("M6 attention effective pos", V9_M6, ("attention_dump", "effective_positions_mean"),
     4.64, 5e-3, ("ch4_results.md",)),
    # --- the same-width twin. Its matched_only is deliberately almost identical to M6's:
    # that equality IS the result, so it gets its own claim rather than being folded in.
    ("M6_CONCAT auroc", V9_CAT, ("models", "M6_CONCAT", "auroc"), 0.903699, 5e-5,
     ("ch4_results.md",)),
    ("M6_CONCAT matched_only", V9_CAT,
     ("models", "M6_CONCAT", "sensitivity", "matched_only"), 0.3694, 5e-5, ("ch4_results.md",)),
    ("M6_CONCAT params", V9_CAT, ("model", "n_params"), 537927, 0.5, ("ch4_results.md",)),
    # --- C1: the paired 35M control, and the proof that two runs are bit-identical.
    ("C1 M3 auroc", C1, ("models", "M3", "auroc"), 0.903773, 5e-6, ("ch4_results.md",)),
    ("C1 M3 matched_only", C1, ("models", "M3", "sensitivity", "matched_only"), 0.3746, 5e-5,
     ("ch4_results.md",)),
    ("C1 M1 matched_only", C1, ("models", "M1", "sensitivity", "matched_only"), 0.2964, 5e-5,
     ("ch4_results.md",)),
]


def dig(obj, path: tuple[str, ...]):
    cur = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def load(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def check_v6_has_no_matched_only(problems: list[str]) -> None:
    """v6 must not gain a matched_only field without this audit being revisited.

    If a later v6 re-run does compute it, the four chapters that explain its absence would
    become wrong, and the audit should fail loudly rather than stay silent.
    """
    rep = load(V6)
    if rep is None:
        return
    sens = dig(rep, ("heldout", "models", "M3", "sensitivity"))
    if isinstance(sens, dict) and "matched_only" in sens:
        problems.append("v6 now reports matched_only - chapters 3/4/6 justify its absence")


def run() -> tuple[list[str], int]:
    """Check every claim. Returns (problems, number of claims verified).

    Separate from main() so tests can call it without argparse reading pytest's argv -
    the first version of the test suite failed on exactly that.
    """
    problems: list[str] = []
    checked = 0

    for claim, path, jpath, expected, tol, quoters in CLAIMS:
        rep = load(path)
        if rep is None:
            problems.append(f"{claim}: report missing or unreadable ({path.name})")
            continue
        got = dig(rep, jpath)
        if got is None:
            problems.append(f"{claim}: {'/'.join(jpath)} absent")
            continue
        checked += 1
        if abs(float(got) - expected) > tol:
            problems.append(f"{claim}: report says {got}, audit expects {expected}")
            continue
        # Integers (parameter counts) are written with a thousands separator in the
        # thesis, so the plain %d form would never match. Both spellings are accepted.
        text = f"{expected:.4f}".rstrip("0").rstrip(".")
        if float(expected).is_integer():
            text = f"{int(round(expected)):,}"
        for name in quoters:
            md = THESIS / name
            if not md.exists():
                problems.append(f"{claim}: cannot check {name} (missing)")
                continue
            body = md.read_text(encoding="utf-8")
            if text not in body:
                problems.append(f"{claim}: {name} never quotes {text}")

    check_v6_has_no_matched_only(problems)
    check_c1_reproduces_v7(problems)
    return problems, checked


def check_c1_reproduces_v7(problems: list[str]) -> None:
    """C1 and v7 arm A are the same configuration run two days apart.

    Chapter 4.12 states they agree bit for bit and uses that to argue the training is
    deterministic and arm comparisons are not polluted by run-to-run noise. If a future
    rerun makes them disagree, that paragraph becomes a false claim, so assert it here.
    """
    a, b = load(C1), load(V7_A)
    if a is None or b is None:
        return
    for model in ("M1", "M2", "M3"):
        x = dig(a, ("models", model, "auroc"))
        y = dig(b, ("models", model, "auroc"))
        if x is None or y is None:
            problems.append(f"C1/v7 reproducibility: {model} auroc missing")
            continue
        if abs(float(x) - float(y)) > 1e-9:
            problems.append(
                f"C1/v7 reproducibility broken for {model}: {x} vs {y} - 4.12 claims "
                f"they are identical, so either the run is no longer deterministic or the "
                f"paragraph must be rewritten")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quiet", action="store_true", help="only print failures")
    args = ap.parse_args(argv)
    problems, checked = run()
    if problems:
        print("AUDIT FAILED", file=sys.stderr)
        for p in problems:
            print(f"  ! {p}", file=sys.stderr)
        return 1
    if not args.quiet:
        print(f"all {checked} claims match their reports and appear where expected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
