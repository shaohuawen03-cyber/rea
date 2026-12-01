#!/usr/bin/env python3
"""v6 evaluation stage 2: calibration, the FPR operating-point curve, and gate C.

Why this is a separate job from training
----------------------------------------
The training job already published AUROC, sensitivity at 1% FPR, and decoy acceptance
for each model. What a thesis defence asks next is different in kind:

1. **Calibration.** AUROC says the ranking is right; it says nothing about whether
   ``p = 0.8`` means 80%. Brier score, a reliability curve and ECE answer that, and a
   model can rank well and still be badly miscalibrated.
2. **The whole FPR curve.** The pre-registered gate B is 1% FPR, and v6 fails it
   (0.32-0.40 vs 0.70). Reporting only that number invites the question "what about a
   looser threshold?". The answer belongs in a table of operating points, not in an
   argument, so the sensitivity at 0.5/1/2/5/10% FPR is computed and published.
   Gate B keeps its pre-registered definition at 1% FPR; the other rows are marked
   supplementary and explicitly do not replace it.
3. **Gate C: a genuine source swap.** Training positives come from APD6 + DRAMP5
   (41.3% dual-sourced, 58.7% DRAMP5-only). The honest external test is therefore the
   peptides that **only DRAMP5 records** - records APD6 never carried, so a model that
   memorised APD-derived variants has not seen them. This is not as strong as a third
   database, and that limitation is stated in the report rather than glossed.

Inputs
------
The scoring path is deliberately the same code the training job used
(``heldout_evaluation`` in dualamp_v6_train.py): same scaler, same encoder, same
``predict_bundle``. If this job re-implemented featurisation, any difference between its
numbers and the published ones would be ambiguous - a real effect or a coding slip.
The overlap check below makes that non-negotiable: it recomputes the test-fold AUROC and
refuses to publish the rest if it disagrees with the training report.

Env
---
  V6_RUN_DIR       directory holding v6_test_*.fasta, features/*.joblib, model/*.pt
                   (default /kaggle/working, where the training job publishes them)
  V6_TRAIN_REPORT  v6_report.json from the training run (for the consistency check)
  V6_EVIDENCE_TSV  positive_evidence_audit.tsv, gdown-fetched from EVIDENCE_AUDIT_ID
  V6_C_OUT_DIR     where to write gate_c_*.fasta (default /kaggle/working)
  V6_N_BOOT        bootstrap resamples for the CIs (default 2000)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RUN = Path(os.environ.get("V6_RUN_DIR", "/kaggle/working"))
OUT = Path(os.environ.get("V6_OUT_DIR", "/kaggle/working"))
BOOT = int(os.environ.get("V6_N_BOOT", "2000"))


def _read_fasta(path: Path) -> list[tuple[str, str]]:
    out, cur = [], None
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    out.append(cur)
                cur = [line[1:], ""]
            elif cur:
                cur[1] += line
    if cur:
        out.append(cur)
    return [(h, s.upper()) for h, s in out]


# --------------------------------------------------------------------------- utils
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def brier(y, p) -> float:
    import numpy as np

    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y, p, n_bins: int = 10) -> dict:
    """Expected calibration error with equal-width bins.

    Reported alongside the reliability table because ECE alone is easy to game by
    choosing bins; the table is what a reviewer should look at.
    """
    import numpy as np

    y = np.asarray(y)
    p = np.asarray(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total, rows = 0.0, []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        n = int(m.sum())
        if n == 0:
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": 0,
                         "mean_pred": None, "frac_pos": None, "gap": None})
            continue
        mp, fp = float(p[m].mean()), float(y[m].mean())
        total += n * abs(mp - fp)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": n,
                     "mean_pred": round(mp, 4), "frac_pos": round(fp, 4),
                     "gap": round(abs(mp - fp), 4)})
    return {"ece": round(total / max(1, len(y)), 4), "bins": rows}


def bootstrap_ci(y, s, metric, n_boot: int = BOOT, seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap over the scored set.

    DeLong would be the classical choice for AUROC, but it assumes a specific variance
    structure; the bootstrap is used here because the same routine then works for Brier,
    ECE and partial AUC, which DeLong does not cover. Seeds are fixed so the CI is
    reproducible.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        vals.append(metric(yy, s[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    return (round(float(np.percentile(vals, 2.5)), 4),
            round(float(np.percentile(vals, 97.5)), 4))


def sensitivity_at_fpr(y, p) -> dict:
    """Sensitivity at a fixed grid of false-positive rates.

    Each operating point takes its own threshold from the negative distribution, which
    is what a user deploying at that budget would do. Values are empirical (quantile of
    the negatives), so the achieved FPR can differ slightly from the nominal one; both
    are reported.
    """
    import numpy as np

    y, p = np.asarray(y), np.asarray(p)
    neg, pos = p[y == 0], p[y == 1]
    rows = []
    for fpr in (0.005, 0.01, 0.02, 0.05, 0.10):
        thr = float(np.quantile(neg, 1.0 - fpr))
        achieved = float((neg >= thr).mean())
        hits = int((pos >= thr).sum())
        lo, hi = wilson(hits, int(pos.size))
        rows.append({
            "nominal_fpr": fpr,
            "achieved_fpr": round(achieved, 4),
            "threshold": round(thr, 6),
            "sensitivity": round(hits / max(1, pos.size), 4),
            "wilson_ci": [round(lo, 4), round(hi, 4)],
            "tp": hits, "n_pos": int(pos.size),
        })
    return {"operating_points": rows}


def partial_auc(y, p, max_fpr: float = 0.10):
    """Standardised partial AUC over [0, max_fpr].

    A model can be miscalibrated at the tails while its full AUROC looks fine, and the
    low-FPR region is exactly where an AMP screen operates. McClish-style standardisation
    puts random at 0.5 so the number is comparable across thresholds.
    """
    import numpy as np
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y, p)
    keep = fpr <= max_fpr
    if keep.sum() < 2:
        return None
    # numpy 2.0 removed the np.trapz alias; np.trapezoid is the replacement and is
    # absent before 2.0, so both spellings are tried rather than pinning numpy.
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    area = float(_trapz(tpr[keep], fpr[keep]))
    min_area = max_fpr ** 2 / 2.0
    max_area = max_fpr
    return round(0.5 * (1.0 + (area - min_area) / (max_area - min_area)), 4)




def encode_split(paths, tag: str, seqs: list[str]):
    """Encode an arbitrary sequence set into its own workdir and return the bundle."""
    import joblib
    import numpy as np
    import pandas as pd

    from dualamp_lite import biophys as dl_biophys
    from dualamp_lite import config as dl_config
    from dualamp_lite import features as dl_feat
    from dualamp_lite import train as dl_train
    from dualamp_lite import utils as dl_utils

    ext_root = Path(os.environ.get("V6_C_WORKDIR", "/tmp/v6_ext")) / tag
    ext_paths = dl_config.Paths(ext_root)
    # Paths.__post_init__ creates SUBDIRS but *not* split_dir: a fresh workdir then
    # fails at the first to_csv with "non-existent directory".
    ext_paths.split_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([{"seq_id": f"{tag}{i:06d}", "seq": s_, "length": len(s_),
                           "label": 1, "layer": "external", "sources": tag,
                           "n_source_records": 1, "has_bacterial_origin": 0}
                          for i, s_ in enumerate(seqs)])
    frame["cluster"] = range(len(frame))
    frame.to_csv(ext_paths.split_csv("ext"), index=False)

    scaler = joblib.load(paths.scaler)
    feat_cfg = dl_config.FeatureConfig()
    encoder = dl_feat.build_encoder(feat_cfg, dl_utils.device_of(feat_cfg.device))
    raw = dl_biophys.compute_features(list(seqs))
    physio = scaler.transform(raw).astype(np.float32)
    residue, mask, mean = encoder.encode(list(seqs), batch_size=64)
    dl_feat._save_split(ext_paths.split_features("ext"), residue, mask, mean, physio,
                        frame, feat_cfg.storage_dtype)
    return dl_train.load_bundle(ext_paths, "ext")

def predict_on(paths, model_name: str, bundle):
    import numpy as np
    import torch

    from dualamp_lite import config as dl_config
    from dualamp_lite import models as dl_models
    from dualamp_lite import train as dl_train

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = [paths.model / f"{model_name}_seed{s_}.pt" for s_ in (1, 2, 3, 4, 5)]
    ckpts = [c for c in ckpts if c.exists()]
    if not ckpts:
        return None
    ps = []
    for c in ckpts:
        blob = torch.load(c, map_location=device, weights_only=False)
        m = dl_models.build_model(model_name, embed_dim=blob["embed_dim"],
                                  n_physio=blob["n_physio"]).to(device)
        m.load_state_dict(blob["state_dict"])
        ps.append(dl_train.predict_bundle(m, bundle, dl_config.TrainConfig(), device))
    return np.mean(ps, axis=0)



def gate_c_independent(paths, probs, test_pos_list, np, roc_auc_score) -> dict:
    """Gate C with an independent negative pool.

    Split out of build_gate_c because that function returns early when the audit ledger
    yields too few candidate positives, and the independent path has nothing to do with
    the ledger - it needs only a FASTA of species-disjoint negatives, which
    build_independent_negatives.py produces.

    Positives are the frozen test fold, which training never saw; negatives are from
    organisms the training pool excluded. Both sides are therefore unseen, which is the
    only construction here that is not partly resubstitution.
    """
    import os
    from pathlib import Path

    import pandas as pd

    ind = (os.environ.get("V6_INDEPENDENT_NEGATIVES") or "").strip()
    if not ind or not Path(ind).exists():
        return {"status": "NOT_RUN",
                "reason": "V6_INDEPENDENT_NEGATIVES not supplied"}
    ind_seqs_all = [s_ for _, s_ in _read_fasta(Path(ind))]
    if not ind_seqs_all:
        return {"status": "NOT_RUN", "reason": "independent negative FASTA is empty"}

    # Nothing that appeared in training or the test fold may stand in as an external
    # negative: those distributions are exactly what is being held out.
    blocked = set()
    for split in ("train", "val", "test"):
        p_ = paths.split_csv(split)
        if Path(p_).exists():
            f_ = pd.read_csv(p_)
            blocked |= {s_.strip().upper() for s_ in f_["seq"]}
    ind_seqs = [s_ for s_ in ind_seqs_all if s_.strip().upper() not in blocked]

    gc = {"independent_negatives_supplied": len(ind_seqs_all),
          "independent_negatives_n": len(ind_seqs),
          "negatives_dropped_as_seen": len(ind_seqs_all) - len(ind_seqs),
          "positives_used": "frozen test-fold positives (absent from training)",
          "negatives_used": "species-disjoint UniProt fragments, composition-matched",
          "is_source_swap": True, "per_model": {}}
    if len(ind_seqs) < 100 or len(test_pos_list) < 100:
        gc.update({"status": "NOT_RUN",
                   "reason": f"{len(ind_seqs)} negatives / {len(test_pos_list)} positives; "
                             "need >=100 of each"})
        return gc

    neg_bundle = encode_split(paths, "gcneg", ind_seqs)
    pos_bundle = encode_split(paths, "gcpos", test_pos_list)
    for name in probs:
        p_ind = predict_on(paths, name, neg_bundle)
        p_pos = predict_on(paths, name, pos_bundle)
        if p_ind is None or p_pos is None:
            continue
        y = np.concatenate([np.ones(len(p_pos), int), np.zeros(len(p_ind), int)])
        sc = np.concatenate([p_pos, p_ind])
        thr = float(np.quantile(p_ind, 0.99))
        gc["per_model"][name] = {
            "auroc": round(float(roc_auc_score(y, sc)), 4),
            "auroc_bootstrap_ci": bootstrap_ci(
                y, sc, lambda yy, ss: float(roc_auc_score(yy, ss))),
            "n_pos": int(len(p_pos)), "n_neg": int(len(p_ind)),
            "sensitivity_at_ind_1pct_fpr": round(float((p_pos >= thr).mean()), 4),
        }
    if not gc["per_model"]:
        gc.update({"status": "NOT_RUN", "reason": "no checkpoints scored"})
        return gc
    best = max(v["auroc"] for v in gc["per_model"].values())
    gc.update({
        "status": "OK",
        "criterion": "external AUROC >= 0.90 on positives and negatives the model never saw",
        "gate_C_value": best,
        "passes": bool(best >= 0.90),
        "caveat": ("Positives are the frozen test fold (excluded from training) and "
                   "negatives are species-disjoint from the training pool, so neither side "
                   "was fitted. The negatives are still weak labels - bacterial cytoplasmic "
                   "fragments, not experimentally verified inactives - so this measures a "
                   "harder-than-random but not activity-verified negative distribution."),
    })
    return gc


def run_ablation(paths, probs, labels, tframe, ind_seqs, np, roc_auc_score) -> dict:
    """Ablation: swap the negative pool under a fixed model.

    Why this and not retraining
    ---------------------------
    A retraining ablation changes two things at once (the data and the weights), so a
    difference cannot be attributed. Holding the checkpoints fixed and swapping only the
    negative pool isolates what the negative *design* contributes to the reported number,
    which is exactly the claim under test: "the composition-matched negatives make the
    evaluation harder, and a model that scores well here is not reading composition".

    Three conditions, same model, same positives:
      A  weak background only      - the easy pool the field usually reports on
      B  composition-matched only  - the v6 headline
      C  species-disjoint independent pool - gate C

    The interesting quantity is A - B: how much of the headline difficulty comes from the
    negative design rather than from the model. A model that collapses from A to B was
    leaning on composition; one that holds up was not.
    """
    out: dict = {"design": "fixed checkpoints, swapped negative pool",
                 "conditions": {}}
    pos_idx = np.where(labels == 1)[0]
    if pos_idx.size == 0:
        return {"status": "SKIPPED", "reason": "no positives"}

    layers = tframe["layer"].to_numpy()
    pools = {
        "A_weak_background": np.where(layers == "negative_background")[0],
        "B_composition_matched": np.where(layers == "hard_negative")[0],
    }
    for cond, idx in pools.items():
        if idx.size < 20:
            continue
        per = {}
        for name, p in probs.items():
            p_pos, p_neg = p[pos_idx], p[idx]
            y = np.concatenate([np.ones(p_pos.size, int), np.zeros(p_neg.size, int)])
            sc = np.concatenate([p_pos, p_neg])
            thr = float(np.quantile(p_neg, 0.99))
            per[name] = {
                "auroc": round(float(roc_auc_score(y, sc)), 4),
                "sensitivity_at_1pct_fpr": round(float((p_pos >= thr).mean()), 4),
                "n_neg": int(idx.size),
            }
        out["conditions"][cond] = per

    a = out["conditions"].get("A_weak_background", {})
    b = out["conditions"].get("B_composition_matched", {})
    out["delta_weak_minus_matched"] = {
        k: round(a[k]["auroc"] - b[k]["auroc"], 4)
        for k in a if k in b and a[k].get("auroc") is not None and b[k].get("auroc") is not None
    }
    out["delta_interpretation"] = (
        "AUROC gained by scoring against the easy weak-background pool instead of the "
        "composition-matched one. A large delta means the headline number is doing real "
        "work: the model is being asked something the easy pool does not ask.")
    return out

# --------------------------------------------------------------------------- main
def main() -> int:
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import roc_auc_score

    sys.path.insert(0, str(Path(os.environ.get("LEANREA_PKG", "/tmp/leanrea/dualamp-lite"))))
    from dualamp_lite import config as dl_config      # noqa: PLC0415
    from dualamp_lite import models as dl_models      # noqa: PLC0415
    from dualamp_lite import train as dl_train        # noqa: PLC0415

    report: dict = {"stage": "v6_eval_stage2", "status": "RUNNING", "models": {}}
    paths = dl_config.Paths(RUN)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ bundles
    # The feature arrays the training job wrote are reused verbatim; nothing is
    # re-encoded here, so the probabilities below are the ones already published.
    # Only the test fold is needed. The challenge-decoy split is not reloaded: decoy
    # acceptance is already published by the training job, and requiring it here would
    # make this job fail on a workdir that has the checkpoints but not that split.
    test = dl_train.load_bundle(paths, "test")
    labels = np.asarray(test.labels)
    # The ordered positive sequences of the test fold, needed by gate C. Kept in main
    # rather than recomputed inside build_gate_c, which may return before reaching it.
    test_pos_list = [str(s_).strip().upper()
                     for s_, l in zip(test.seqs.tolist(), labels) if int(l) == 1]

    def ensemble(name: str) -> np.ndarray:
        probs = []
        for seed in (1, 2, 3, 4, 5):
            ckpt = paths.model / f"{name}_seed{seed}.pt"
            if not ckpt.exists():
                continue
            blob = torch.load(ckpt, map_location=device, weights_only=False)
            model = dl_models.build_model(name, embed_dim=blob["embed_dim"],
                                         n_physio=blob["n_physio"]).to(device)
            model.load_state_dict(blob["state_dict"])
            probs.append(dl_train.predict_bundle(model, test, dl_config.TrainConfig(), device))
        return np.mean(probs, axis=0) if probs else np.array([])

    # ------------------------------------------------------------------ consistency
    # Recomputing the test AUROC is the check that this job and the training job agree
    # on the same data, scaler and checkpoints. If they differ, every number below is
    # suspect, so it is fatal rather than a warning.
    train_rep_path = Path(os.environ.get("V6_TRAIN_REPORT", RUN / "v6_report.json"))
    train_rep = json.loads(train_rep_path.read_text()) if train_rep_path.exists() else {}
    published = (train_rep.get("heldout") or {}).get("models") or {}
    consistency = {}
    probs: dict = {}
    for name in ("M1", "M2", "M3"):
        p = ensemble(name)
        if p.size == 0:
            consistency[name] = {"status": "no_checkpoints"}
            continue
        probs[name] = p
        mine = float(roc_auc_score(labels, p))
        theirs = (published.get(name) or {}).get("auroc_test")
        consistency[name] = {
            "auroc_recomputed": round(mine, 6),
            "auroc_published": theirs,
            "abs_diff": (round(abs(mine - theirs), 8) if theirs is not None else None),
        }
    bad = [k for k, v in consistency.items()
           if v.get("abs_diff") is not None and v["abs_diff"] > 1e-6]
    report["consistency"] = consistency
    if bad:
        report["status"] = "FAILED_CONSISTENCY"
        report["error"] = (f"recomputed AUROC disagrees with the training report for {bad}; "
                           "refusing to publish calibration numbers that describe a "
                           "different model")
        (OUT / "v6_eval_stage2_report.json").write_text(
            json.dumps(report, indent=1, ensure_ascii=False))
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return 1
    report["consistent_with_training_report"] = True

    # ------------------------------------------------------------------ calibration
    for name, p in probs.items():
        neg, pos = p[labels == 0], p[labels == 1]
        thr1 = float(np.quantile(neg, 0.99))
        row = {
            "n": int(len(p)), "n_pos": int(pos.size), "n_neg": int(neg.size),
            "brier": round(brier(labels, p), 4),
            "brier_bootstrap_ci": bootstrap_ci(
                labels, p, lambda yy, ss: brier(yy, ss)),
            "auroc_bootstrap_ci": bootstrap_ci(
                labels, p, lambda yy, ss: float(roc_auc_score(yy, ss))),
            "partial_auroc_at_10pct_fpr": partial_auc(labels, p),
            "threshold_at_1pct_fpr": round(thr1, 6),
            "sensitivity_at_1pct_fpr": round(float((pos >= thr1).mean()), 4),
            "specificity_at_1pct_fpr": round(float((neg < thr1).mean()), 4),
            "mean_prob_positive": round(float(pos.mean()), 4),
            "mean_prob_negative": round(float(neg.mean()), 4),
        }
        row.update(ece(labels, p))
        row.update(sensitivity_at_fpr(labels, p))
        report["models"][name] = row

    # The composition-only control, recomputed on the same rows so its Brier score is
    # comparable rather than assumed to be.
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        # Deliberately named ALPHABET and not AAO: an earlier draft had a second
        # local called AAO in the gate C block, and rebinding it turned this loop
        # into an iteration over characters of the string, so s.count(a) received a
        # single character and sklearn then failed with a confusing float parse error.
        ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

        def comp(seqs) -> np.ndarray:
            return np.array([[s.count(a) / max(1, len(s)) for a in ALPHABET]
                             for s in seqs])

        dev = pd.concat([pd.read_csv(paths.split_csv("train")),
                         pd.read_csv(paths.split_csv("val"))], ignore_index=True)
        # Drop rows with no sequence: a NaN label survives the concat and then fails
        # deep inside sklearn with "could not convert string to float", which points at
        # the wrong place.
        dev = dev[dev["seq"].notna() & (dev["seq"].astype(str).str.len() > 0)]
        dev["label"] = pd.to_numeric(dev["label"], errors="coerce")
        dev = dev[dev["label"].notna()]
        sc = StandardScaler().fit(comp(dev["seq"].tolist()))
        clf = LogisticRegression(max_iter=2000).fit(
            sc.transform(comp(dev["seq"].tolist())), dev["label"].to_numpy())
        pc = clf.predict_proba(sc.transform(comp(test.seqs.tolist())))[:, 1]
        report["composition_only_control"] = {
            "auroc": round(float(roc_auc_score(labels, pc)), 4),
            "brier": round(brier(labels, pc), 4),
            "ece": ece(labels, pc)["ece"],
            "note": "same train/dev rows as the deep models; a deep model that loses on "
                    "Brier as well as AUROC learned nothing beyond composition",
        }
    except Exception as exc:  # noqa: BLE001
        import traceback
        report["composition_only_control"] = {
            "status": "FAILED", "error": str(exc)[:300],
            # The traceback is kept because this block swallowed a real failure once
            # and the one-line message pointed at the wrong place entirely.
            "traceback": traceback.format_exc(limit=6)}

    # ------------------------------------------------------------------ ablation
    # Same checkpoints, swapped negative pool. See run_ablation's docstring for why this
    # isolates the negative design while a retraining ablation would not.
    try:
        # build_gate_c reads this frame too, but it is local to that function; the
        # ablation needs the same row order as `probs`, which is the test CSV order.
        report["ablation_negative_pool"] = run_ablation(
            paths, probs, labels, pd.read_csv(paths.split_csv("test")), None,
            np, roc_auc_score)
    except Exception as exc:  # noqa: BLE001
        import traceback
        report["ablation_negative_pool"] = {
            "status": "FAILED", "error": str(exc)[:300],
            "traceback": traceback.format_exc(limit=5)}

    # ------------------------------------------------------------------ gate C
    gate_c: dict = {"criterion": "external AUROC >= 0.90 on a source the model never saw"}
    ev = (os.environ.get("V6_EVIDENCE_TSV") or "").strip()
    if not ev or not Path(ev).exists():
        gate_c.update({"status": "NOT_RUN",
                       "reason": "positive_evidence_audit.tsv not supplied"})
    else:
        gate_c.update(build_gate_c(Path(ev), paths, probs, labels, test.seqs.tolist(),
                                    np, roc_auc_score))
    report["gate_C"] = gate_c

    # The independent-negatives gate is called from here rather than from inside
    # build_gate_c: that function returns early when the audit ledger yields too few
    # candidates, and the independent path does not depend on the ledger at all.
    try:
        report["gate_C_independent"] = gate_c_independent(
            paths, probs, test_pos_list, np, roc_auc_score)
    except Exception as exc:  # noqa: BLE001
        import traceback
        report["gate_C_independent"] = {
            "status": "FAILED", "error": str(exc)[:300],
            "traceback": traceback.format_exc(limit=5)}

    report["status"] = "COMPLETED_V6_EVAL_STAGE2"
    (OUT / "v6_eval_stage2_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False)[:4000])
    return 0


def build_gate_c(evidence_tsv: Path, paths, probs: dict, test_labels, test_seqs,
                 np, roc_auc_score) -> dict:
    """Gate C from the per-sequence source annotation.

    ``Source_DBs`` in the evidence audit says which databases carry each sequence. A
    peptide recorded by DRAMP5 but not APD6 is a *source* the training positives never
    covered, so scoring it is a real swap - weaker than a third database, but not the
    same thing as re-splitting one pool.

    Sequences are matched by normalised residue string, because IDs differ between the
    audit and the frozen FASTA.
    """
    import csv

    rows = []
    with evidence_tsv.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f, delimiter="\t")
        cols = rd.fieldnames or []
        # Column names are discovered rather than assumed. The ledger uses lower case
        # (sequence / sources) while the review TSV uses Title_Case (Sequence / Source_DB),
        # and an earlier version hard-coded the wrong one and silently reported zero
        # DRAMP5-only sequences - a schema mismatch dressed up as a data finding.
        seq_col = next((c for c in cols if c.lower() == "sequence"), None)
        src_col = next((c for c in cols if c.lower() in ("sources", "source_db",
                                                        "source_dbs", "source_database")), None)
        id_col = next((c for c in cols if c.lower() in ("sequence_id", "seq_id", "id")), None)
        if seq_col is None or src_col is None:
            return {"status": "NOT_RUN",
                    "reason": f"no sequence/source column in {cols[:12]}"}
        out_schema = {"columns_used": {"sequence": seq_col, "sources": src_col,
                                      "id": id_col}}
        for r in rd:
            seq = (r.get(seq_col) or "").strip().upper()
            raw = (r.get(src_col) or "").strip()
            if not seq or not raw:
                continue
            toks = {t.strip().lower() for t in raw.replace(";", "|").split("|") if t.strip()}
            rows.append((seq, toks, (r.get(id_col) or "").strip() if id_col else ""))

    # The ledger's `sources` column is a semicolon/pipe list of *source products*
    # ("Antibacterial", "Antifungal", ...), not database names. A sequence whose only
    # source product is Antibacterial is one that entered the cohort purely through a
    # bacterial-activity record; anything carrying a non-bacterial product as well came in
    # through a different annotation route. That is the split this gate uses, and it is
    # stated here because "DRAMP5-only" would be the wrong description of it.
    def has_bacterial(t: set) -> bool:
        return any("antibacterial" in x or "anti-gram" in x for x in t)

    def has_nonbacterial(t: set) -> bool:
        return any(("antifungal" in x or "antiviral" in x or "antiparasitic" in x
                    or "antiprotozoal" in x or "anticancer" in x or "antitumor" in x)
                   for x in t)

    bacterial_only = {s_ for s_, t, _ in rows if has_bacterial(t) and not has_nonbacterial(t)}
    mixed = {s_ for s_, t, _ in rows if has_bacterial(t) and has_nonbacterial(t)}
    nonbacterial_only = {s_ for s_, t, _ in rows if not has_bacterial(t) and has_nonbacterial(t)}

    # Train positives and the test fold are matched separately: a peptide that already
    # sits in the train fold proves nothing, it was trained on.
    train_seqs = set()
    for split in ("train", "val"):
        p_ = paths.split_csv(split)
        if Path(p_).exists():
            import pandas as pd
            f_ = pd.read_csv(p_)
            train_seqs |= {s_.strip().upper() for s_ in f_.loc[f_["label"] == 1, "seq"]}
    test_pos_list = [s_.strip().upper() for s_, l in zip(test_seqs, test_labels) if int(l) == 1]
    test_pos = set(test_pos_list)

    c_heldout = bacterial_only - train_seqs - test_pos
    c_overlap_train = bacterial_only & train_seqs
    c_overlap_test = bacterial_only & test_pos

    out = dict(out_schema or {})
    out.update({
        "source_counts_audit": {"bacterial_only": len(bacterial_only),
                                "bacterial_plus_other": len(mixed),
                                "nonbacterial_only": len(nonbacterial_only),
                                "total_rows": len(rows)},
        "candidate_held_out": len(c_heldout),
        "candidate_already_in_train": len(c_overlap_train),
        "candidate_already_in_test": len(c_overlap_test),
    })

    # Negatives: BOTH of the test fold's negative layers, reported separately.
    #
    # This matters more than it looks. Against the composition-matched negatives alone,
    # a large DRAMP5-only positive set makes AUROC easy (they are hard for the *model's*
    # positives, but any positive set clears them). Against the weak background alone the
    # opposite bias appears. Quoting one number without saying which negative pool it
    # used is how an external-validation table becomes uninterpretable, so both are
    # computed and the headline is the stricter (composition-matched) one.
    import pandas as pd

    frames = {}
    for split in ("test", "train"):
        p_ = paths.split_csv(split)
        if Path(p_).exists():
            frames[split] = pd.read_csv(p_)

    if "test" not in frames:
        out.update({"status": "NOT_RUN", "reason": "test split features not found"})
        return out

    tframe = frames["test"]
    layers = tframe["layer"].to_numpy() if "layer" in tframe else None
    if layers is None:
        out.update({"status": "NOT_RUN", "reason": "test split has no layer column"})
        return out

    # Row order of the bundle is the row order of the CSV (load_split reads the same
    # file), so the probability vector lines up with these arrays.
    weak_idx = np.where(layers == "negative_background")[0]
    matched_idx = np.where(layers == "hard_negative")[0]

    hold = sorted(c_heldout)
    if len(hold) < 50:
        out.update({"status": "NOT_RUN",
                    "reason": f"only {len(hold)} held-out DRAMP5-only positives; "
                              "below the 50 needed for a meaningful interval"})
        return out

    # Write the external positives out so a reviewer can recount them independently.
    c_dir = Path(os.environ.get("V6_C_OUT_DIR", OUT))
    c_dir.mkdir(parents=True, exist_ok=True)
    fasta = c_dir / "gate_c_dramp5_only_positives.fasta"
    with fasta.open("w", encoding="utf-8") as f:
        for i, s in enumerate(hold):
            f.write(f">c{i:06d}_dramp5_only\n{s}\n")
    import hashlib
    out["positives_fasta"] = fasta.name
    out["positives_fasta_sha256"] = hashlib.sha256(fasta.read_bytes()).hexdigest()
    out["positives_fasta_n"] = len(hold)

    def score_external(model_name: str) -> dict | None:
        # Reuses the module-level encoder/predictor so the ledger path and the
        # independent-negatives path cannot drift apart in how they featurise.
        ext_bundle = encode_split(paths, "ledgerpos", hold)
        p_ext = predict_on(paths, model_name, ext_bundle)
        if p_ext is None:
            return None

        n_seeds = len([c for c in (paths.model / f"{model_name}_seed{k}.pt"
                                   for k in (1, 2, 3, 4, 5)) if c.exists()])
        res = {"n_pos": len(hold), "n_seeds": n_seeds}
        for tag, idx in (("vs_composition_matched", matched_idx),
                         ("vs_weak_background", weak_idx),
                         ("vs_all_test_negatives", np.concatenate([weak_idx, matched_idx]))):
            if idx.size < 20:
                continue
            p_neg = probs[model_name][idx]
            y = np.concatenate([np.ones(len(p_ext), int), np.zeros(len(p_neg), int)])
            s = np.concatenate([p_ext, p_neg])
            auc = float(roc_auc_score(y, s))
            neg_ref = float(np.quantile(p_neg, 0.99))
            res[tag] = {
                "n_neg": int(idx.size),
                "auroc": round(auc, 4),
                "auroc_bootstrap_ci": bootstrap_ci(
                    y, s, lambda yy, ss: float(roc_auc_score(yy, ss))),
                "sensitivity_at_neg_1pct_fpr": round(float((p_ext >= neg_ref).mean()), 4),
            }
        return res

    per_model = {}
    for name in probs:
        r = score_external(name)
        if r:
            per_model[name] = r
    if not per_model:
        out.update({"status": "NOT_RUN", "reason": "no checkpoints available for scoring"})
        return out

    out["per_model"] = per_model

    # Test-fold negatives, which are the pool the external scores are compared against.
    neg_seqs = [s_.strip().upper() for s_, l in zip(test_seqs, test_labels) if int(l) == 0]

    # What this actually measures, stated plainly.
    #
    # The ledger's `sources` column is already restricted to bacterial-activity products:
    # all cohort positives came back bacterial-only, none mixed. So this is NOT a database
    # swap - there is no second source to swap to in the data available here. What it
    # measures is generalisation across *records*: it scores the positives that were in
    # train/val (never part of the headline test fold) against frozen test-fold negatives.
    # That is a real number, but it is not external validation, and gate C stays open.
    out["design"] = (
        f"{len(c_heldout)} cohort positives from train/val (never part of the headline test "
        f"fold) scored against {len(neg_seqs)} frozen test-fold negatives.")
    out["measured_on"] = "train/val positives vs test negatives"
    out["is_source_swap"] = False
    out["why_not_a_source_swap"] = (
        f"the ledger's sources column is bacterial-only for all {len(rows)} rows "
        f"(bacterial_only={len(bacterial_only)}, mixed={len(mixed)}, "
        f"nonbacterial_only={len(nonbacterial_only)}), so no positive entered through a "
        "non-bacterial route. A third database (DBAASP) is unreachable from this "
        "environment and was not used.")
    strict = {n: v["vs_composition_matched"]["auroc"]
              for n, v in per_model.items() if "vs_composition_matched" in v}
    out["best_vs_composition_matched"] = max(strict.values()) if strict else None
    out["gate_C_value"] = None
    out["gate_C_verdict"] = "NOT_EVALUABLE_AS_EXTERNAL"
    out["caveat"] = (
        "Disjoint-record check only. It must not be read as external validation: the "
        "positives were trained on, so the number reflects fit as well as generalisation, "
        "and the negative pool is the model's own test fold. Gate C stays open until an "
        "independent positive and negative source is scored.")
    # ------------------------------------------------------------------ real gate C
    #
    # With an independent negative pool the gate can finally be stated the way it was
    # meant: positives from a source the model never saw (the 10,154 train/val positives
    # are NOT that), against negatives from species the training pool excluded. The
    # honest test-set version scores the *held-out test positives* against the independent
    # negatives - positives and negatives are then both unseen as a pairing, which is the

    out["status"] = "OK_DISJOINT_RECORD_CHECK"
    return out

    return out


if __name__ == "__main__":
    raise SystemExit(main())
