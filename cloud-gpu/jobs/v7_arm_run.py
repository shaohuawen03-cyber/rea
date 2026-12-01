#!/usr/bin/env python3
"""Run one v7 arm: train with the arm's selection rule, then score the frozen test fold.

Split out from ``v7_train.py`` because an arm is a single training run plus an
evaluation, and keeping it in its own process means a failure in arm C cannot take the
already-finished arm A/B numbers down with it (the v7 driver reads its JSON and moves on).

The evaluation deliberately reports sensitivity under three different negative pools.
See the module docstring of ``v7_train.py`` for why the mixed pool flatters the model.

Env
---
  V7_ARM, V7_ARM_LABEL, V7_SELECT_METRIC, V7_LOSS, V7_TARGET_FPR
  V7_ARM_OUT          where this arm writes
  V6_OUT_DIR          the v6 data layer (positives_test.fasta etc.)
  LEANREA_PKG         path to the patched dualamp-lite checkout
  V7_EPOCHS, V7_FOLDS, V7_SEEDS, V7_FOCAL_GAMMA, V7_FOCAL_ALPHA, V7_SMOKE
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

OUT = Path(os.environ.get("V7_ARM_OUT", "/kaggle/working/arm"))
DATA = Path(os.environ.get("V6_OUT_DIR", "/kaggle/working/v6data"))
PKG = Path(os.environ.get("LEANREA_PKG", "/tmp/leanrea/dualamp-lite"))


def read_fasta(path: Path) -> list[str]:
    seqs: list[str] = []
    buf: list[str] = []
    if not path.exists():
        return seqs
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if buf:
                    seqs.append("".join(buf).upper())
                    buf = []
            else:
                buf.append(line)
    if buf:
        seqs.append("".join(buf).upper())
    return seqs


def main() -> int:
    import numpy as np

    sys.path.insert(0, str(PKG))
    OUT.mkdir(parents=True, exist_ok=True)

    arm = os.environ.get("V7_ARM", "A")
    label = os.environ.get("V7_ARM_LABEL", arm)
    select_metric = os.environ.get("V7_SELECT_METRIC", "auroc")
    loss = os.environ.get("V7_LOSS", "bce")
    target_fpr = float(os.environ.get("V7_TARGET_FPR", "0.01"))
    smoke = os.environ.get("V7_SMOKE") == "1"

    from sklearn.metrics import roc_auc_score

    from dualamp_lite.headmetrics import partial_auroc, sensitivity_at_fpr

    report: dict = {
        "stage": "v7_arm", "arm": arm, "label": label,
        "select_metric": select_metric, "loss": loss, "target_fpr": target_fpr,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    # ---------------------------------------------------------------- train
    # Same steps, same order, same flags as v6 except for the two knobs this arm
    # changes. Anything else would stop the arms from being comparable.
    work = OUT / "work"
    epochs = "2" if smoke else os.environ.get("V7_EPOCHS", "60")
    folds = "2" if smoke else os.environ.get("V7_FOLDS", "5")
    seeds = "1" if smoke else os.environ.get("V7_SEEDS", "1,2,3")
    import subprocess

    # Step 1 (build) and step 2 (features) are identical for every arm - they carry no
    # arm-specific setting - so they could be built once and shared. They are not,
    # deliberately: a shared workdir would let a later arm resume from an earlier arm's
    # checkpoints, and `train` treats an existing run as resumable. Rebuilding costs
    # ~2 minutes and keeps each arm's directory self-contained.
    build_cmd = [
        sys.executable, "-m", "dualamp_lite", "build", "--workdir", str(work),
        "--manifest", str(DATA / "sources.yaml"),
        "--cluster-method", "precomputed",
        "--cluster-table", str(DATA / "clusters_train.tsv"), "--no-scrambled",
        # leanrea loads the val and test splits unconditionally, so they must contain
        # rows. Its own carve-out from a filler layer supplies them; the numbers this
        # arm reports come from the frozen v6 test fold scored below.
        "--test-frac", "0.05", "--val-frac", "0.03",
    ]
    features_cmd = [
        sys.executable, "-m", "dualamp_lite", "features", "--workdir", str(work),
        "--backend", "fair-esm", "--batch-size", "64",
    ]
    train_cmd = [
        sys.executable, "-m", "dualamp_lite", "train", "--workdir", str(work),
        "--models", "M1,M2,M3", "--seeds", seeds, "--folds", folds,
        "--epochs", epochs, "--loss", loss,
        "--select-metric", select_metric, "--target-fpr", str(target_fpr),
    ]
    if loss == "focal":
        train_cmd += ["--focal-gamma", os.environ.get("V7_FOCAL_GAMMA", "2.0"),
                      "--focal-alpha", os.environ.get("V7_FOCAL_ALPHA", "0.75")]
    log_path = OUT / f"v7_train_{arm}.log"
    report["steps"] = {}
    for step_name, cmd in (("build", build_cmd), ("features", features_cmd),
                           ("train", train_cmd)):
        import time as _t
        t0 = _t.time()
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write("\n$ " + " ".join(cmd) + "\n")
            fh.flush()
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               cwd=str(PKG), env={**os.environ, "PYTHONPATH": str(PKG)})
        report["steps"][step_name] = {"rc": p.returncode,
                                      "seconds": round(_t.time() - t0, 1)}
        if p.returncode != 0:
            report["status"] = f"{step_name.upper()}_FAILED"
            report["train_rc"] = p.returncode
            report["tail"] = log_path.read_text(errors="replace")[-3000:]
            (OUT / f"v7_arm_{arm}_report.json").write_text(
                json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
            return p.returncode
    log_path.unlink(missing_ok=True)

    # ---------------------------------------------------------------- score
    import pandas as pd
    import torch

    from dualamp_lite import config as dl_config
    from dualamp_lite import features as dl_feat
    from dualamp_lite import models as dl_models
    from dualamp_lite import train as dl_train
    from dualamp_lite import utils as dl_utils
    import joblib
    from dualamp_lite import biophys as dl_biophys

    paths = dl_config.Paths(work)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # The test fold never enters training, so its features are built here with the
    # scaler that training fitted - refitting would silently change the model being
    # evaluated, which is how the v4 scaler bug happened.
    rows = []
    for fname, layer, lab, prefix in (("positives_test.fasta", "bacterial_amp", 1, "tp"),
                                      ("negatives_test.fasta", "negative_background", 0, "tn"),
                                      ("matched_test.fasta", "hard_negative", 0, "tm")):
        for i, s in enumerate(read_fasta(DATA / fname)):
            rows.append({"seq_id": f"{prefix}{i:06d}", "seq": s, "length": len(s),
                         "label": lab, "layer": layer, "sources": "",
                         "n_source_records": 1, "has_bacterial_origin": 0})
    if not rows:
        raise RuntimeError("no test rows - the v6 data layer is missing")
    frame = pd.DataFrame(rows)
    cluster_map = {}
    cpath = DATA / "clusters.tsv"
    if cpath.exists():
        for line in cpath.read_text(encoding="utf-8").splitlines()[1:]:
            if "\t" in line:
                seq, cid = line.split("\t")[:2]
                cluster_map[seq] = cid
    frame["cluster"] = [cluster_map.get(s, abs(hash(s)) % 10_000_000) for s in frame["seq"]]
    frame.to_csv(paths.split_csv("test"), index=False)

    scaler = joblib.load(paths.scaler)
    feat_cfg = dl_config.FeatureConfig()
    encoder = dl_feat.build_encoder(feat_cfg, dl_utils.device_of(feat_cfg.device))
    raw = dl_biophys.compute_features(frame["seq"].tolist())
    physio = scaler.transform(raw).astype(np.float32)
    residue, mask, mean = encoder.encode(frame["seq"].tolist(), batch_size=64)
    dl_feat._save_split(paths.split_features("test"), residue, mask, mean, physio,
                        frame, feat_cfg.storage_dtype)
    bundle = dl_train.load_bundle(paths, "test")
    labels = np.asarray(bundle.labels).astype(int)
    layers = frame["layer"].to_numpy()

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
            probs.append(dl_train.predict_bundle(model, bundle,
                                                 dl_config.TrainConfig(), device))
        return np.mean(probs, axis=0) if probs else np.array([])

    def boot_ci(y, s, fn, n=1000, seed=11):
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) < 2:
                continue
            try:
                v = fn(y[i], s[i])
            except Exception:  # noqa: BLE001 - a degenerate resample is not an error
                continue
            if np.isfinite(v):
                vals.append(v)
        if not vals:
            return None
        return [round(float(x), 4) for x in np.percentile(vals, [2.5, 97.5])]

    neg_masks = {
        "mixed": (labels == 0),
        "matched_only": (labels == 0) & (layers == "hard_negative"),
        "weak_only": (labels == 0) & (layers == "negative_background"),
    }
    pos_mask = labels == 1

    report["n"] = {"total": int(labels.size), "pos": int(pos_mask.sum()),
                   **{k: int(v.sum()) for k, v in neg_masks.items()}}
    report["models"] = {}
    for name in ("M1", "M2", "M3"):
        p = ensemble(name)
        if p.size == 0:
            report["models"][name] = {"status": "no_checkpoints"}
            continue
        pos = p[pos_mask]
        entry: dict = {
            "auroc": round(float(roc_auc_score(labels, p)), 6),
            "auroc_ci": boot_ci(labels, p, lambda y, s: roc_auc_score(y, s)),
            "sensitivity": {},
            "fpr_actually_attained": {},
            "pauc_at_target_fpr": round(float(partial_auroc(labels, p, target_fpr)), 4),
        }
        for pool, m in neg_masks.items():
            neg = p[m]
            if neg.size < 20:
                entry["sensitivity"][pool] = None
                continue
            # The budget is always defined on the pool being reported. Deriving one
            # threshold from the mixture and reusing it here is the v6 mistake: the
            # weak layer dominates the mixture's 99th percentile, so the same cutoff
            # runs at ~1.7% FPR on the matched negatives while claiming 1%.
            thr = float(np.quantile(neg, 1 - target_fpr))
            entry["sensitivity"][pool] = round(float((pos >= thr).mean()), 4)
            attained = round(float((neg >= thr).mean()), 4)
            entry["fpr_actually_attained"][pool] = attained
            if attained > target_fpr + 1e-6:
                # Quantile ties can push the attained FPR over budget. Say so instead of
                # reporting a sensitivity that was measured at the wrong operating point.
                entry.setdefault("fpr_budget_overrun", []).append(
                    {"pool": pool, "target": target_fpr, "attained": attained})
        report["models"][name] = entry

    # -------------------------------------------------- selection trajectory
    # Proves which epoch was kept and what the alternative criterion would have chosen.
    traj_path = work / "meta_train_summary.json"
    if traj_path.exists():
        meta = json.loads(traj_path.read_text())
        keep = []
        for m in meta.get("models", []):
            if m.get("model") not in ("M1", "M2", "M3"):
                continue
            for ps in m.get("per_seed", []):
                hist = ps.get("history") or []
                if not hist:
                    continue
                best_auc = max((h.get("val_auroc", -1), h.get("epoch")) for h in hist)
                head = [(h.get("val_sens_at_target_fpr", -1), h.get("epoch"))
                        for h in hist if h.get("val_sens_at_target_fpr") is not None]
                best_head = max(head) if head else (None, None)
                keep.append({
                    "model": m["model"], "seed": ps.get("seed"),
                    "epochs_final": ps.get("epochs_final"),
                    "epochs_run": ps.get("epochs_run") or len(hist),
                    "best_epoch_by_auroc": best_auc[1],
                    "best_val_auroc": (round(best_auc[0], 4) if best_auc[0] >= 0 else None),
                    "best_epoch_by_head": best_head[1],
                    "best_val_sens_at_fpr": (round(best_head[0], 4)
                                             if best_head[0] not in (None, -1) else None),
                })
        report["selection"] = keep
        if keep:
            diverge = [k for k in keep
                       if k["best_epoch_by_head"] is not None
                       and k["best_epoch_by_auroc"] is not None
                       and k["best_epoch_by_head"] != k["best_epoch_by_auroc"]]
            report["selection_disagreement"] = {
                "n_checkpoints": len(keep),
                "n_where_criteria_pick_different_epochs": len(diverge),
                "note": ("Where these differ, the two criteria disagree about which "
                         "checkpoint is best - the reason the arm exists."),
            }

    report["status"] = "OK"
    report["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (OUT / f"v7_arm_{arm}_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report["models"].get(k, {}).get("sensitivity")
                      for k in ("M1", "M2", "M3")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
