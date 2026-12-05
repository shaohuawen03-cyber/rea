#!/usr/bin/env python3
"""v11: the CPU pre-screen - a fast first stage for a 10^10-sequence funnel.

Why this exists. The ESM-based arms (v6-v10) answer "does this peptide look
antimicrobial" well by literature standards (AUROC 0.96-0.97 on random backgrounds),
but they cannot be applied to the user's real workload: hundreds of millions of
sORFs. At ~3 ms per sequence on a T4 that is thousands of GPU-hours for a job that
would need to finish in one.

So the funnel needs a stage that costs almost nothing per sequence. This is it:
amino-acid composition, k-mer counts and physicochemical descriptors into a gradient
boosting model. No embedding, no GPU, no network call. Throughput is roughly 10^5
sequences per second per core, which turns the screening step from the bottleneck
into a rounding error.

What this model is NOT: it is not a replacement for the ESM stage, and its numbers
are not comparable to the v6-v10 strict-denominator results. Composition features
are exactly the "composition shortcut" the thesis spends five chapters measuring -
a model built on them is expected to be strong on random backgrounds and weak on
composition-matched ones. Both denominators are reported, and the strict one is the
one that goes in the thesis.

Usage:
    python v11_screen_fast.py --data-dir DIR --out DIR [--smoke]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}

# Kyte-Doolittle hydropathy, used for the sliding-window descriptors.
HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGE = {"D": -1, "E": -1, "K": 1, "R": 1, "H": 0.1}


def read_fasta(path: Path) -> list[str]:
    seqs, cur = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            else:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def featurize_one(seq: str, kmers: dict[str, int], k: int = 2) -> list[float]:
    """Composition + k-mer + physicochemical features for one sequence.

    Deliberately cheap: one pass over the string, integer counters, no numpy
    allocation per sequence. This is the code path that runs 10^5 times a second.
    """
    n = len(seq) or 1
    counts = [0] * 20
    for ch in seq:
        idx = AA_INDEX.get(ch)
        if idx is not None:
            counts[idx] += 1
    feats = [c / n for c in counts]

    # k-mer frequencies over the alphabet, in a fixed order so train and inference agree.
    counts_k = [0] * (20 ** k)
    for i in range(len(seq) - k + 1):
        a, b = AA_INDEX.get(seq[i]), AA_INDEX.get(seq[i + 1])
        if a is not None and b is not None:
            counts_k[a * 20 + b] += 1
    total_k = sum(counts_k) or 1
    feats.extend(c / total_k for c in counts_k)

    feats.append(float(len(seq)))
    feats.append(min(len(seq), 50) / 50.0)

    hyd = [HYDROPATHY.get(c, 0.0) for c in seq]
    feats.append(sum(hyd) / n)
    feats.append(max(hyd) if hyd else 0.0)
    feats.append(min(hyd) if hyd else 0.0)
    # Longest hydrophobic stretch: the single most AMP-relevant shape descriptor.
    run = best = 0
    for h in hyd:
        run = run + 1 if h > 0 else 0
        best = max(best, run)
    feats.append(float(best))
    feats.append(best / n)

    charge = sum(CHARGE.get(c, 0.0) for c in seq)
    feats.append(charge)
    feats.append(charge / n)
    feats.append(sum(1 for c in seq if c in "KR") / n)
    feats.append(sum(1 for c in seq if c in "DE") / n)

    aromatic = sum(c in "FWY" for c in seq)
    feats.append(aromatic / n)
    feats.append(sum(c == "C" for c in seq) / n)
    feats.append(sum(c in "GP" for c in seq) / n)
    # Shannon entropy of the composition: flat peptides score high, repeated motifs low.
    ent = 0.0
    for c in counts:
        if c:
            p = c / n
            ent -= p * np.log2(p)
    feats.append(ent)
    return feats


def featurize(seqs: list[str], k: int = 2) -> np.ndarray:
    return np.asarray([featurize_one(s, {}, k) for s in seqs], dtype=np.float32)


def load_split(data_dir: Path, split: str) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Return sequences with their layer labels, so denominators can be separated.

    Every earlier arm distinguishes matched and background negatives; a screen that
    reports one blended number would repeat exactly the error the thesis documents.
    """
    pos = read_fasta(data_dir / f"v6data_positives_{split}.fasta")
    matched = read_fasta(data_dir / f"v6data_matched_{split}.fasta")
    weak = read_fasta(data_dir / f"v6data_negatives_{split}.fasta")

    # Layer names matter: `negatives_*` is the weak background and `matched_*` is the
    # composition-matched (hard) pool - the opposite of what the names suggest at a
    # glance. Keeping them as separate layers is what makes the three denominators
    # computable; blending them into one "negative" would reproduce, inside a new
    # model, exactly the reporting error chapters 4 and 5 exist to measure.
    seqs = pos + matched + weak
    labels = np.array([1] * len(pos) + [0] * (len(matched) + len(weak)), dtype=np.int8)
    layers = np.array(["positive"] * len(pos) + ["hard_negative"] * len(matched)
                      + ["negative_background"] * len(weak))
    return seqs, list(layers), labels, layers


def sens_at_fpr(labels: np.ndarray, scores: np.ndarray, layers: np.ndarray,
                keep: np.ndarray, target: float = 0.01) -> dict:
    """Sensitivity at a fixed false-positive rate, on an explicit denominator."""
    y, s = labels[keep], scores[keep]
    neg, pos = s[y == 0], s[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return {"n_neg": int(len(neg)), "n_pos": int(len(pos)), "threshold": None,
                "sensitivity": None}
    allowed = int(np.floor(target * len(neg)))
    srt = np.sort(neg)[::-1]
    thr = float(np.nextafter(srt[allowed], np.inf)) if allowed < len(srt) else float(srt[-1])
    return {"n_neg": int(len(neg)), "n_pos": int(len(pos)), "threshold": thr,
            "sensitivity": float((pos >= thr).mean())}


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    y = labels[order]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = np.arange(1, len(y) + 1, dtype=float)
    # average ranks over ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[i:j + 1] = ranks[i:j + 1].mean()
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    data_dir, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    report: dict = {"stage": "v11_screen_fast", "smoke": args.smoke}

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        import joblib
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit(f"scikit-learn required: {exc}")

    train_seqs, _, train_y, _ = load_split(data_dir, "train")
    test_seqs, _, test_y, test_layers = load_split(data_dir, "test")
    if args.smoke:
        # Stratified, not head-sliced: load_split puts every positive before every
        # negative, so taking the first N drops the negative class entirely and the
        # AUROC comes back NaN - a smoke test that cannot fail is not a smoke test.
        def _strat(seqs, y, n_pos=600, n_neg=600):
            idx = np.concatenate([np.where(y == 1)[0][:n_pos],
                                  np.where(y == 0)[0][:n_neg]])
            idx.sort()
            return [seqs[i] for i in idx], y[idx], idx

        train_seqs, train_y, _ = _strat(train_seqs, train_y)
        test_seqs, test_y, keep = _strat(test_seqs, test_y)
        test_layers = test_layers[keep]

    t0 = time.time()
    X_train = featurize(train_seqs)
    X_test = featurize(test_seqs)
    feat_seconds = time.time() - t0
    report["features"] = {"dim": int(X_train.shape[1]), "seconds": round(feat_seconds, 1),
                          "train": int(len(train_seqs)), "test": int(len(test_seqs)),
                          "per_second": int((len(train_seqs) + len(test_seqs)) / max(feat_seconds, 1e-6))}

    clf = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.08, max_depth=None, max_leaf_nodes=63,
        min_samples_leaf=20, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.12, n_iter_no_change=25, random_state=20261204)
    t1 = time.time()
    clf.fit(X_train, train_y)
    fit_seconds = time.time() - t1

    scores = clf.predict_proba(X_test)[:, 1]

    # Throughput: the entire reason this model exists.
    t2 = time.time()
    _ = featurize(test_seqs[:2000])
    bench = time.time() - t2
    report["throughput"] = {"sequences": 2000, "seconds": round(bench, 3),
                            "per_second": int(2000 / max(bench, 1e-6)),
                            "gpu_used": False}

    # Three denominators, same rule as every earlier arm (v6-v10).
    is_pos = test_layers == "positive"
    is_hard = test_layers == "hard_negative"
    is_weak = test_layers == "negative_background"
    denoms = {"mixed": is_pos | is_hard | is_weak,
              "matched_only": is_pos | is_hard,
              "weak_only": is_pos | is_weak}
    report["sens_at_1pct"] = {d: sens_at_fpr(test_y, scores, test_layers, keep)
                              for d, keep in denoms.items()}
    report["auroc"] = {d: auroc(test_y[keep], scores[keep]) for d, keep in denoms.items()}

    report["fit"] = {"seconds": round(fit_seconds, 1),
                     "n_iter": int(getattr(clf, "n_iter_", -1)),
                     "train_seconds_total": round(time.time() - started, 1)}

    # Save the model. This is the artifact the user needs; a report without it is
    # exactly the mistake v10 made on its first complete run.
    import joblib as _joblib
    model_path = out / "screen_fast.joblib"
    _joblib.dump({"model": clf, "feature_dim": int(X_train.shape[1]),
                  "kmer": 2, "alphabet": AA,
                  "labels": ["AMP", "non-AMP"],
                  "note": "CPU pre-screen; composition features, not for strict-denominator claims"},
                 model_path)
    report["model"] = {"file": model_path.name, "bytes": model_path.stat().st_size}
    report["status"] = "OK"
    report["seconds"] = round(time.time() - started, 1)

    (out / "v11_screen_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "auroc", "fit", "throughput")},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
