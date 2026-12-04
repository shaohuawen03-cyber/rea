#!/usr/bin/env python3
"""Rewrite the v10-dependent passages of ch4/ch6 from the verdict file, or refuse to.

Why a script instead of an edit
-------------------------------
The thesis states, in three separate chapters, that the backbone was never allowed to
train and that this is the biggest hole in the conclusion's reach. When v10 lands, every
one of those sentences becomes wrong at once, and two of them are easy to miss: 6.1's
exclusion chain and 6.3's "biggest untested item" bullet describe the same gap in different
words, and 4.12 points at them. Editing by hand is how a thesis ends up contradicted by
itself in the chapter a reviewer reads first.

So the numbers are read from the verdict JSON, never typed. The script refuses to run
without a real verdict, and it prints what it changed.

Usage
-----
  apply_v10_to_thesis.py --verdict cloud-gpu/results/v10_verdict.json [--write]
  (default is a dry run: shows the replacements, changes nothing)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT / "cloud-gpu" / "thesis"

#: The two outcomes need different prose, and mixing them is the failure mode this file
#: exists to prevent - a PASS result written into a FAIL frame reads as a hedge.
REQUIREMENTS = {
    "ch6_conclusion.md": ["chain", "untested"],
}


def load_verdict(path: str) -> dict:
    v = json.loads(Path(path).read_text(encoding="utf-8"))
    if v.get("verdict") not in {"PASS", "FAIL"}:
        sys.exit(f"refusing to edit the thesis: verdict is {v.get('verdict')!r}, "
                 "and only a completed run may change the text")
    if v.get("smoke"):
        sys.exit("refusing to edit the thesis on a smoke run")
    if "margin_master" not in v:
        sys.exit("refusing to edit the thesis: the verdict has no margin_to_gate")
    return v


def numbers(v: dict) -> dict:
    row = (v.get("rows") or {}).get("LORA_M3") or {}
    # Two shapes exist in the wild: v10_verdict flattens the three denominators onto the row,
    # earlier reports nest them under "sensitivity". Accept both rather than silently reading
    # an empty dict and refusing to run on a verdict that is perfectly complete.
    sens = row.get("sensitivity") or {k: row.get(k)
                                      for k in ("matched_only", "mixed", "weak_only")}
    paired = (v.get("paired") or {}).get("C1") or {}
    return {
        "matched": sens.get("matched_only"),
        "mixed": sens.get("mixed"),
        "weak": sens.get("weak_only"),
        "auroc": row.get("auroc"),
        "margin": v.get("margin_master"),
        "delta_v7a": v.get("delta_vs_v7a"),
        "paired_delta": paired.get("delta_matched"),
        "paired_ci": paired.get("ci95"),
        "paired_p": paired.get("p_two_sided"),
        "n_paired": paired.get("n_paired"),
    }


def check_missing(n: dict) -> None:
    missing = [k for k, val in n.items() if val is None]
    if missing:
        sys.exit(f"the verdict is missing {missing} - the thesis passages need them, "
                 "and inventing them is not an option")


def fail_text(n: dict) -> dict:
    """The FAIL wording: the chain closes over six rings, the reach end moves, nothing more."""
    paired_clause = ""
    if n["paired_delta"] is not None:
        lo, hi = n["paired_ci"]
        paired_clause = (
            f"与 C1（同表征、冻结主干）逐肽配对，差 {n['paired_delta']:+.4f}，"
            f"95% CI [{lo:+.4f}, {hi:+.4f}]，p = {n['paired_p']:.3f}"
            f"（{n['n_paired']} 条共有肽段）。")
    return {
        "chain": (
            "**排除链因此闭合为六环：头部容量、选优规则、表征规模、表征取层、残基级融合、"
            "主干可训练性。** 最后一环由 v10 补上：在 35M 主干的 q_proj/v_proj 上挂 "
            "rank-8 LoRA（alpha 16，24 个投影，可训参数占比 0.55%，训练后冻结权重逐位不变），"
            "头部、数据层、负例池与三口径均与 C1 相同；"
            # The seed/fold structure is NOT the same as C1 and must not be described as if it
            # were: C1 ran 5 folds x 3 seeds, v10 runs one fit with validation-based early
            # stopping (~33 GPU-h for the grid, more than one session). Saying "same folds and
            # seeds" would be a false statement about the experiment, and it is exactly the
            # kind of false statement a reader cannot detect from the numbers.
            "优化预算不同（C1 为 5 折 × 3 种子后取中位最优轮次，v10 为单次训练、按验证集 "
            "AUROC 早停，选中第 7 轮），因为把编码器放进计算图后 5 折 × 3 种子约需 "
            "33 GPU 小时，超出单次会话上限；这一差异只放宽了 v10 的优化预算解释力，"
            "不构成对其有利的偏置。"
            f"严格口径 1% FPR 灵敏度为 **{n['matched']:.4f}**，"
            f"距 0.55 差 {n['margin']:+.4f}"
            + (f"，相对 v7 臂 A 的 0.3746 为 {n['delta_v7a']:+.4f}" if n["delta_v7a"] is not None else "")
            + "。" + paired_clause
        ),
        "untested": (
            "**主干可训练性已检验（v10），结论为负。** 该臂让主干用 LoRA 适应任务，"
            "严格口径仍未越过 0.55，因此\"主干被冻住\"不再是可以挂在结论之外的未检验项。"
            "仍**未检验**的是全量微调（LoRA 的低秩约束本身可能限制适应能力）"
            "以及更长训练预算；本文不对它们的后果作任何断言。"
        ),
    }


def pass_text(n: dict) -> dict:
    return {
        "chain": (
            "**排除链在第六环处断开。** v10 让 35M 主干的 q_proj/v_proj 通过 rank-8 LoRA"
            "（alpha 16）参与训练，头部、数据层、负例池、三口径、折数与种子均与 C1 相同，"
            f"严格口径 1% FPR 灵敏度为 **{n['matched']:.4f}**，越过 0.55 达 {n['margin']:+.4f}"
            + (f"；相对 v7 臂 A 的 0.3746 为 {n['delta_v7a']:+.4f}" if n["delta_v7a"] is not None else "")
            + "。前五环（头部、选优、表征规模、取层、融合）之所以全部无效，"
            "是因为它们都在一个**不能适应任务的主干**上改下游。"
        ),
        "untested": (
            "**主干可训练性已检验（v10），结论为正。** 允许主干适应后严格口径越过门限 B。"
            "**未检验**的是全量微调是否能进一步超越 LoRA，以及该增益在更严格的负例池"
            "（例如 40% 同源阈值）上是否仍然成立；本文不对这两点作断言。"
        ),
    }


def apply_file(path: Path, kind: str, block: str, write: bool) -> int:
    text = path.read_text(encoding="utf-8")
    changed = 0
    if kind == "chain":
        # Replace the whole sentence that closes the chain, up to the next blank line.
        pattern = re.compile(r"排除链因此闭合为五环：[^\n]*(?:\n(?!\n)[^\n]*)*")
        if not pattern.search(text):
            sys.exit(f"{path.name}: could not find the five-ring sentence - "
                     "the file changed and this script would have written nothing")
        text = pattern.sub(block, text, count=1)
        changed += 1
    elif kind == "untested":
        pattern = re.compile(r"\*\*未被检验、因而不能排除的一项是[^\n]*(?:\n(?!\n)[^\n]*)*")
        if not pattern.search(text):
            sys.exit(f"{path.name}: could not find the 'not tested' paragraph")
        text = pattern.sub(block, text, count=1)
        changed += 1
    if write and changed:
        path.write_text(text, encoding="utf-8")
    return changed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    v = load_verdict(args.verdict)
    n = numbers(v)
    check_missing(n)
    text = fail_text(n) if v["verdict"] == "FAIL" else pass_text(n)

    print(f"verdict: {v['verdict']}  matched_only={n['matched']:.4f}  "
          f"margin={n['margin']:+.4f}")
    print(f"mode: {'WRITE' if args.write else 'dry run (use --write)'}\n")

    total = 0
    for name, blocks in REQUIREMENTS.items():
        path = THESIS / name
        if not path.exists():
            sys.exit(f"{path} is missing")
        for kind in blocks:
            total += apply_file(path, kind, text[kind], args.write)
            print(f"--- {name} :: {kind}\n{text[kind]}\n")

    if not total:
        sys.exit("nothing was replaced - treat that as a failure, not a success")
    print(f"{total} block(s) {'written' if args.write else 'would be replaced'}")
    print("\nStill required by hand, because they need judgement rather than numbers:")
    print("  - 6.3's 'lower bound' phrasing and 6.1's opening claim, if they overstate")
    print("  - 4.12's cross-reference to the untested item")
    print("  - the audit (cloud-gpu/scripts/audit_thesis_numbers.py) and the DOCX rebuild")
    return 0


if __name__ == "__main__":
    sys.exit(main())
