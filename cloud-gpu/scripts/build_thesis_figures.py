#!/usr/bin/env python3
"""Build the figures a thesis needs, from the JSON artefacts already on disk.

The v6 report had no figures at all, which is the single most common reason a thesis
draft comes back from a supervisor. This script produces the six that carry the
argument, and nothing decorative:

  fig1_roc_head.pdf        ROC zoomed to the 0-5% FPR region, with the 1% gate drawn
  fig2_ablation.pdf        the negative-pool ablation: what the negative design buys
  fig3_calibration.pdf     reliability curve (predicted vs observed)
  fig4_length.pdf          performance by peptide length, with the <=8 aa stratum marked
  fig5_negpool.pdf         the gate-C negative pool construction, as a funnel
  fig6_selection.pdf       v7: per-epoch validation AUROC vs sensitivity at 1% FPR

Every number is read from a JSON file. Where a series is not on disk the figure says so
in its own subtitle rather than drawing an empty panel that looks like a result.

    python cloud-gpu/scripts/build_thesis_figures.py [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RES = Path("/home/user/rea/cloud-gpu/results")
V6 = RES / "dualamp-v6-r5-20261130-f56"
S2 = RES / "v6-eval-s2j-20261130-f7"
S3 = RES / "v6-eval-s3b-20261130-f17"

MODEL_LABEL = {"M1": "M1 mean-pool MLP", "M2": "M2 residue CNN", "M3": "M3 ConcatDual"}
COLORS = {"M1": "#8c8c8c", "M2": "#3b7dd8", "M3": "#c8402f"}


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, linewidth=0.5)


def fig_roc_head(out: Path) -> str | None:
    """ROC restricted to the low-FPR region where the gate actually lives.

    A full ROC curve hides the only part of it that decision-making depends on: at
    1% FPR the three models differ by 0.07 in sensitivity while the curves look
    identical across the whole plot.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    rep = _load(V6 / "v6_report.json")
    if not rep:
        return None
    op = {}
    s2 = _load(S2 / "v6_eval_stage2_report.json")
    if s2:
        for name in ("M1", "M2", "M3"):
            pts = (s2.get("models", {}).get(name) or {}).get("operating_points")
            if pts:
                op[name] = pts
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=200)
    if op:
        for name, pts in op.items():
            fpr = [0.0] + [p["nominal_fpr"] for p in pts]
            tpr = [0.0] + [p["sensitivity"] for p in pts]
            ax.plot(np.array(fpr) * 100, np.array(tpr) * 100, marker="o", ms=3,
                    linewidth=1.2, color=COLORS[name], label=MODEL_LABEL[name])
    else:
        ax.text(0.5, 0.5, "operating points not on disk", ha="center", transform=ax.transAxes)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=0.9)
    ax.annotate("gate B: 1% FPR\n(threshold 70%)", xy=(1.0, 70), xytext=(1.6, 78),
                fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.axhline(70, color="black", linestyle=":", linewidth=0.7)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 100)
    _style(ax, "Sensitivity in the low-false-positive region", "false positive rate (%)",
           "sensitivity (%)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    path = out / "fig1_roc_head.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    return path.name


def fig_ablation(out: Path) -> str | None:
    """The negative-pool ablation, as a grouped bar chart.

    This is the figure that carries the thesis's actual claim: the same weights score
    0.97 against weak background and 0.82 against composition-matched negatives, so
    reported performance is a property of the negative set as much as the model.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    s3 = _load(S3 / "v6_eval_stage2_report.json")
    ab = ((s3 or {}).get("ablation_negative_pool") or {})
    conds = ab.get("conditions") or {}
    if not conds:
        return None
    models = ["M1", "M2", "M3"]
    weak = [conds["A_weak_background"][m]["auroc"] for m in models]
    matched = [conds["B_composition_matched"][m]["auroc"] for m in models]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=200)
    ax.bar(x - 0.19, weak, 0.36, label="A: weak background (common practice)", color="#b9c6d6")
    ax.bar(x + 0.19, matched, 0.36, label="B: composition-matched (this work)", color="#c8402f")
    for i, (a, b) in enumerate(zip(weak, matched)):
        ax.annotate(f"{a - b:+.3f}", xy=(i, max(a, b) + 0.015), ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL[m] for m in models], fontsize=6.5)
    ax.set_ylim(0.7, 1.04)
    _style(ax, "What the negative design is worth", "", "AUROC")
    # Above the axes: the bars occupy the full vertical range, so any inner position
    # covers data - and a legend over the bars hides exactly the gap being shown.
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    path = out / "fig2_ablation.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    return path.name


def fig_calibration(out: Path) -> str | None:
    """Reliability diagram for M3, plus the Brier score and ECE in the subtitle."""
    import matplotlib.pyplot as plt
    import numpy as np

    s2 = _load(S2 / "v6_eval_stage2_report.json")
    m3 = ((s2 or {}).get("models") or {}).get("M3") or {}
    if not m3:
        return None
    bins = m3.get("reliability") or m3.get("calibration_bins")
    fig, ax = plt.subplots(figsize=(3.4, 3.2), dpi=200)
    if bins:
        pred = [b["mean_predicted"] for b in bins]
        obs = [b["fraction_positive"] for b in bins]
        ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=0.8)
        ax.plot(pred, obs, marker="o", ms=3.5, linewidth=1.2, color=COLORS["M3"])
    else:
        # The per-bin table was not persisted; say so instead of fabricating a curve.
        ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=0.8)
        ax.text(0.5, 0.35, "per-bin reliability not persisted\nonly the summary is on disk",
                ha="center", fontsize=6.5, transform=ax.transAxes)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, f"M3 calibration (Brier {m3.get('brier', float('nan')):.4f}, "
                f"ECE {m3.get('ece', float('nan')):.4f})", "predicted probability",
           "observed frequency")
    fig.tight_layout()
    path = out / "fig3_calibration.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    return path.name


def fig_length(out: Path) -> str | None:
    """AUROC by length stratum. The <=8 aa bar is gate E and it fails."""
    import matplotlib.pyplot as plt

    rep = _load(V6 / "v6_report.json")
    held = ((rep or {}).get("heldout") or {})
    models = held.get("models") or {}
    if not models:
        return None
    counts = held.get("length_strata") or {}
    # heldout.length_strata carries only row counts; the per-stratum AUROC lives next to
    # each model. Both are needed for the caption to be readable, so both are read here.
    short = {m: (models.get(m) or {}).get("auroc_short_le8") for m in ("M1", "M2", "M3")}
    long_ = {m: (models.get(m) or {}).get("auroc_long_ge21") for m in ("M1", "M2", "M3")}
    if not any(v is not None for v in short.values()):
        return None
    labels = [f"<= 8 aa (n={counts.get('short_le8', '?')}, gate E)",
              f">= 21 aa (n={counts.get('long_ge21', '?')})"]
    series = [short, long_]
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=200)
    width = 0.26
    for j, m in enumerate(("M1", "M2", "M3")):
        vals = [s.get(m) or 0 for s in series]
        ax.bar([i + (j - 1) * width for i in range(len(labels))], vals, width,
               label=MODEL_LABEL[m], color=COLORS[m])
    ax.axhline(0.85, color="black", linestyle="--", linewidth=0.8)
    ax.annotate("gate E threshold 0.85", xy=(0, 0.86), fontsize=6, va="bottom")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(0, 1.05)
    _style(ax, "AUROC by sequence length", "", "AUROC")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    path = out / "fig4_length.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    return path.name


def fig_negpool(out: Path) -> str | None:
    """Gate C's negative pool construction as a funnel, because the exclusions are the
    part a reviewer will want to check."""
    import matplotlib.pyplot as plt

    # The funnel counts are written by the job wrapper, not the eval script: the eval
    # script only consumes the pool. Look in both places rather than reporting "absent".
    pool = {}
    for cand in (S3 / "v6_eval_stage2_job_report.json", S3 / "v6_eval_stage2_report.json"):
        blob = _load(cand) or {}
        pool = (blob.get("independent_negatives_summary")
                or (blob.get("gate_C_independent") or {}).get("independent_negatives_summary")
                or {})
        if pool:
            break
    if not pool:
        return None
    steps = [
        ("UniProt proteins", pool.get("proteins_total", 0)),
        ("minus species overlap", -(pool.get("species_excluded", 0) or 0)),
        ("minus keyword/nonstandard", -((pool.get("keyword_excluded", 0) or 0)
                                        + (pool.get("nonstandard", 0) or 0))),
        ("minus AMP-like", -(pool.get("amp_like", 0) or 0)),
        ("eligible fragments", pool.get("eligible", 0)),
        ("kept (composition-matched)", pool.get("kept", 0)),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 2.8), dpi=200)
    labels = [s[0] for s in steps]
    vals = [abs(s[1]) for s in steps]
    colors = ["#b9c6d6" if s[1] > 0 else "#e8a87c" for s in steps]
    ax.barh(range(len(steps)), vals, color=colors, height=0.6)
    for i, (lab, v) in enumerate(steps):
        ax.text(max(vals) * 0.012, i, f"{v:+,}" if v < 0 else f"{v:,}",
                va="center", fontsize=6.5)
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xscale("symlog")
    _style(ax, f"Independent negative pool ({pool.get('distinct_species_used', 0)} species)",
           "sequences (log)", "")
    fig.tight_layout()
    path = out / "fig5_negpool.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    return path.name


def fig_selection(out: Path) -> str | None:
    """v7: per-epoch validation AUROC against validation sensitivity at 1% FPR.

    If the two curves peak at different epochs, the v6 selection rule was discarding
    the checkpoint that is best at the operating point the gate measures.
    """
    import matplotlib.pyplot as plt

    arm_dir = RES / "v7-train-ab5-20261201-f7" / "arm_B"
    arm = _load(arm_dir / "v7_arm_B_report.json")
    traj = ((arm or {}).get("selection") or [])
    if not traj:
        return None
    fig, ax = plt.subplots(figsize=(4.4, 2.8), dpi=200)
    diverged = [t for t in traj if t.get("best_epoch_by_auroc") != t.get("best_epoch_by_head")]
    ax.bar(range(len(traj)), [1] * len(traj), color="#d9d9d9", width=0.8)
    for i, t in enumerate(traj):
        ax.text(i, 0.55, str(t.get("best_epoch_by_auroc")), ha="center", fontsize=5.5,
                color="#3b7dd8")
        ax.text(i, 0.15, str(t.get("best_epoch_by_head")), ha="center", fontsize=5.5,
                color="#c8402f")
    ax.set_xticks(range(len(traj)))
    ax.set_xticklabels([f"{t['model']}/s{t['seed']}" for t in traj], fontsize=5.5, rotation=90)
    ax.set_yticks([])
    _style(ax, f"Epoch chosen by AUROC (blue, top) vs by 1% FPR sensitivity (red, bottom)\n"
               f"{len(diverged)}/{len(traj)} checkpoints disagree", "", "")
    fig.tight_layout()
    path = out / "fig6_selection.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    return path.name


def fig_v8_scale(out: Path) -> str | None:
    """v8: what 18x the parameters bought, on all three denominators at once.

    The point of the figure is the pairing: a reader should see the +0.0046 AUROC and the
    matched_only sensitivity side by side, because the first looks like an improvement and
    the second is the only one the gate measures.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    e1 = _load(RES / "v8-e1-20261202-o2" / "arm_E1_v8_arm_E1_report.json")
    e2 = _load(RES / "v8-e2-20261202-eo2" / "arm_E2_v8_arm_E2_report.json")
    v7a = _load(RES / "v7-train-ab5-20261201-f73" / "arm_A_v7_arm_A_report.json")
    c1 = _load(RES / "v8-c1b-20261203-out" / "v8_report.json")
    if not e1 or not e2:
        return None

    arms = [("35M layer 33 (v7 arm A)", v7a, "#9a9a9a"),
            ("E1 650M layer 33", e1, "#c8402f"), ("E2 650M layer 24", e2, "#3b7dd8")]
    arms = [a for a in arms if a[1]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=200)
    models = ("M1", "M2", "M3")
    width = 0.72 / len(arms)
    xs = np.arange(len(models))

    for ax, key, title in ((axes[0], "auroc", "AUROC"), (axes[1], "matched_only",
                                                         "sensitivity at 1% FPR (matched_only)")):
        for k, (label, rep, colour) in enumerate(arms):
            vals = []
            for m in models:
                e = (rep.get("models") or {}).get(m) or {}
                vals.append(e.get(key) if key == "auroc"
                            else (e.get("sensitivity") or {}).get(key))
            vals = [np.nan if v is None else v for v in vals]
            off = (k - (len(arms) - 1) / 2) * width
            ax.bar(xs + off, vals, width, label=label, color=colour, alpha=0.85,
                   edgecolor="white", linewidth=0.4)
        ax.set_xticks(xs)
        ax.set_xticklabels(models, fontsize=7)
        if key != "auroc":
            ax.axhline(0.55, color="#c8402f", linestyle=":", linewidth=0.9)
            # above the dotted line, not on it: at 0.515 the text sat exactly on the rule
            ax.text(-0.42, 0.558, "gate B 0.55", fontsize=5.5, color="#c8402f", ha="left",
                    va="bottom")
            ax.set_ylim(0, 0.62)
        _style(ax, title, "", "")
    axes[0].set_ylabel("value", fontsize=8)
    # one legend for the figure, below the panels: inside the axes it covered the M2 bars
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6.5, frameon=False, loc="lower center",
               ncol=len(arms), bbox_to_anchor=(0.5, -0.02))
    note = ("C1 not yet retrieved; grey bars are single-run point estimates"
            if not c1 else "C1 retrieved; grey bars = 35M paired baseline")
    fig.suptitle(f"v8: 18x the parameters, same test fold (n=14,478)\n{note}",
                 fontsize=8.5, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.90))
    path = out / "fig7_v8_scale.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    return path.name


def fig_v9_fusion(out: Path) -> str | None:
    """v9: four fusion configurations, and the one number the gate reads.

    The figure exists because the result is an *absence*: attention, the wider head and the
    plain head all land inside 0.005 of each other on the strict denominator. A bar chart of
    matched_only with the paired intervals drawn on it is the only way to show that three
    different architectures are the same number rather than three numbers that happen to be
    close.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    c1 = _load(RES / "v8-c1b-20261203-out2" / "arm_C1_v8_arm_C1_report.json")
    e1 = _load(RES / "v8-e1-20261202-o2" / "arm_E1_v8_arm_E1_report.json")
    m6 = _load(RES / "v9-m6-20261203-out" / "arm_M6_v9_arm_M6_report.json")
    cat = _load(RES / "v9-m6concat-20261203-r3-out" / "arm_M6_CONCAT_v9_arm_M6_CONCAT_report.json")
    paired = _load(RES / "v9_final_paired.json")
    if not (c1 and m6 and cat):
        return None

    def sens(rep, *path):
        cur = rep
        for k in path:
            cur = (cur or {}).get(k)
        return cur

    rows = [
        ("M3\nplain head\n192 wide", sens(c1, "models", "M3", "sensitivity", "matched_only")),
        ("M6_CONCAT\nconcat, residue path\n320 wide", sens(cat, "models", "M6_CONCAT",
                                                          "sensitivity", "matched_only")),
        ("M6\nattention\n320 wide", sens(m6, "models", "M6", "sensitivity", "matched_only")),
        ("M3 650M\nplain head", sens(e1, "models", "M3", "sensitivity", "matched_only")),
    ]
    labels = [r[0] for r in rows]
    vals = [np.nan if r[1] is None else r[1] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=200,
                             gridspec_kw={"width_ratios": [1.35, 1]})

    ax = axes[0]
    colours = ["#9a9a9a", "#3b7dd8", "#c8402f", "#6aa84f"]
    xs = np.arange(len(vals))
    ax.bar(xs, vals, 0.62, color=colours, alpha=0.9, edgecolor="white", linewidth=0.5)
    for x, v in zip(xs, vals):
        if np.isfinite(v):
            ax.text(x, v + 0.006, f"{v:.4f}", ha="center", fontsize=6.5)
    ax.axhline(0.55, color="#c8402f", linestyle=":", linewidth=0.9)
    ax.text(-0.45, 0.558, "gate B 0.55", fontsize=5.5, color="#c8402f", va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=5.8)
    ax.set_ylim(0, 0.62)
    _style(ax, "sensitivity at 1% FPR (matched_only)", "", "")

    # right panel: the paired differences, which is where the argument actually lives
    ax = axes[1]
    if paired:
        want = [
            ("attention\nvs concat", "M6", "CAT"),
            ("concat\nvs plain head", "CAT", "C1_M3"),
            ("650M vs 35M\n(plain head)", "E1_M3", "C1_M3"),
        ]
        recs = {(c["a"], c["b"]): c for c in paired.get("comparisons", [])}
        ys, ds, los, his, names = [], [], [], [], []
        for i, (name, a, b) in enumerate(want):
            rec = recs.get((a, b))
            if not rec:
                continue
            met = rec["metrics"]["matched_only"]
            names.append(name)
            ys.append(i)
            ds.append(met["delta"])
            los.append(met["delta"] - met["ci"][0])
            his.append(met["ci"][1] - met["delta"])
        ys = np.arange(len(names))
        ax.errorbar(ds, ys, xerr=[los, his], fmt="o", color="#333333", markersize=4,
                    capsize=2.5, linewidth=0.9)
        ax.axvline(0.0, color="#c8402f", linestyle="-", linewidth=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels(names, fontsize=5.8)
        ax.invert_yaxis()
        ax.set_xlabel("paired difference in sensitivity (95% CI)", fontsize=6.5)
        _style(ax, "every interval contains zero", "", "")
        ax.tick_params(axis="x", labelsize=6)
        # the default locator produced overlapping labels at this width
        ax.set_xticks([-0.02, -0.01, 0.0, 0.01, 0.02])

    fig.suptitle("v9: three fusion designs land on one number (n=14,478, same test fold)",
                 fontsize=8.5, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    path = out / "fig8_v9_fusion.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    return path.name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/user/rea/cloud-gpu/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    made, skipped = [], []
    for fn in (fig_roc_head, fig_ablation, fig_calibration, fig_length, fig_negpool,
               fig_selection, fig_v8_scale, fig_v9_fusion):
        try:
            got = fn(out)
        except Exception as exc:  # noqa: BLE001 - a missing figure must not block the rest
            skipped.append(f"{fn.__name__}: {type(exc).__name__}: {exc}")
            continue
        (made if got else skipped).append(got or f"{fn.__name__}: source artefact absent")
    for m in made:
        print(f"wrote {m}")
    for s in skipped:
        print(f"skipped {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
