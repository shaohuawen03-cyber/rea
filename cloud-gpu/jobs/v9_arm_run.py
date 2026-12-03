#!/usr/bin/env python3
"""Run one v9 arm: train M6 (or its concatenation twin) on the frozen 35M representation.

The question. M1/M2/M3 all let MultiScaleCNN collapse every residue position into a single
vector before the head sees it, so "this stretch of residues carries the charge" cannot be
expressed at all. v8 showed that 18x the parameters does not help, which points at that
interface rather than at the representation. v9 therefore fixes the representation at v8's
finding (35M, layer 12) and changes only how residue evidence reaches the head.

Two arms, deliberately separate runs. M6 (attention) alone beating M3 cannot distinguish
"attention helped" from "a wider head helped"; M6_CONCAT is the same fusion width with the
attention replaced by max-pooling the residue tap, so the pair can.

Two artifacts beyond the numbers are written on purpose: ``v9_scores_<ARM>.csv.gz`` so the
arm-vs-arm and arm-vs-C1 comparisons can be a paired bootstrap rather than a comparison of
independent point estimates, and ``v9_attention_<ARM>.npz`` so a claim that attention is
pointing somewhere sensible can be checked instead of asserted.

Env
---
  V9_ARM         M6 or M6_CONCAT
  V9_LABEL       human label for the report
  V9_ARM_OUT     where this arm writes
  V6_OUT_DIR     the v6 data layer (reused, never rebuilt)
  LEANREA_PKG    patched dualamp-lite checkout (v7 + v8 + v9 patches)
  V9_TARGET_FPR  false-positive budget (default 0.01)
  V9_EPOCHS, V9_FOLDS, V9_SEEDS, V9_SMOKE, V9_FEATURE_BATCH
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(os.environ.get("V9_ARM_OUT", "/kaggle/working/arm_M6"))
DATA = Path(os.environ.get("V6_OUT_DIR", "/kaggle/working/v6data"))
PKG = Path(os.environ.get("LEANREA_PKG", "/tmp/leanrea/dualamp-lite"))

#: v7's setting, and the same one v6 and v8 used. Not a default to be assumed - it was read
#: back from v7's feature_meta.json. Changing it would change tensor shapes and break the
#: comparison with every earlier arm.
MAX_RESIDUES = 512

#: v8 fixed the representation; v9 holds it constant so the only difference between arms is
#: the fusion. These are constants rather than env vars because a per-arm representation
#: would silently reintroduce the variable v9 is trying to eliminate.
MODEL_NAME = "esm2_t12_35M_UR50D"
HF_MODEL_ID = "facebook/esm2_t12_35M_UR50D"
REPR_LAYER = 12
EMBED_DIM = 480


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



def read_fasta_names(path: Path) -> list[str]:
    """Sequence ids from a FASTA, in file order. Only used for the attention dump."""
    names: list[str] = []
    if not path.exists():
        return names
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                names.append(line[1:].strip().split()[0] if line[1:].strip() else "seq")
    return names


def _attention_maps(model, bundle, labels, layers, device, n_each: int = 8):
    """Attention weights for a few real peptides, with the padding columns already zeroed.

    A mean over a whole fold is not what a reader needs: the point is to check that the
    weights land on residues rather than spreading thinly, and that has to be seen on
    individual peptides. Rows are picked from the three pools (AMP / matched decoy / weak
    decoy) so the figures in the thesis all come from the same call.
    """
    import numpy as np
    import torch

    picked = []
    for want_label, want_layer in ((1, "bacterial_amp"), (0, "hard_negative"),
                                   (0, "negative_background")):
        idx = [i for i in range(len(labels))
               if int(labels[i]) == want_label and str(layers[i]) == want_layer][:n_each]
        picked.extend(idx)
    sub = bundle.take(np.asarray(picked, dtype=np.int64)) if picked else None
    if sub is None or len(sub) == 0:
        return None
    model.eval()
    with torch.no_grad():
        # float16 on disk (the v8 patch stores it that way) has to become float32 before
        # the first Linear, exactly as PeptideDataset does for the real scoring path
        model(torch.from_numpy(sub.residue.astype(np.float32)).to(device),
              torch.from_numpy(sub.mask).to(device),
              torch.from_numpy(sub.physio.astype(np.float32)).to(device), None)
    weights = getattr(model, "last_attention", None)
    if weights is None:
        return None
    w = weights.detach().cpu().numpy().astype(np.float32)
    # Two corrections, both needed for the file to be quotable:
    #  1. a padded column is only *approximately* zero (the attention mask sets it to a tiny
    #     non-zero number), so it is zeroed exactly here;
    #  2. each descriptor's row sums to 1 over the *visible* keys, and the model guarantees
    #     at least one visible key even for an all-padded row (the NaN guard), so without
    #     renormalising, those rows would sum to 1 while every real residue shows 0.
    w = w * sub.mask[:, None, :]
    denom = w.sum(axis=2, keepdims=True)
    w = np.divide(w, np.where(denom > 0, denom, 1.0))
    return {"weights": w, "idx": np.asarray(picked, dtype=np.int64),
            "n_repaired_rows": int((denom[..., 0] <= 0).sum())}


def build_synthetic_data_layer(root: Path, n_per_pool: int = 60) -> Path:
    """Write a stand-in for the v6 data layer so the plumbing can be exercised locally.

    Only reachable with V9_SYNTHETIC=1, and every artifact it produces is stamped as
    synthetic. Its purpose is narrow: on the sandbox there is no Kaggle data layer, and the
    alternative to this is submitting an unrunnable arm to a GPU queue again.
    """
    import random

    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261203)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    # Amphipathic-ish positives (hydrophobic and cationic residues over-represented) so the
    # synthetic task is at least learnable; the decoys are plain random peptides.
    amp_rich = "LIFWVAGKRS" * 3 + alphabet
    pools = {"positives_test.fasta": ("AMP", amp_rich, n_per_pool),
             "matched_test.fasta": ("DECOY", alphabet, n_per_pool),
             "negatives_test.fasta": ("WEAK", alphabet, n_per_pool),
             "positives_train.fasta": ("AMP", amp_rich, n_per_pool * 4),
             "negatives_train.fasta": ("WEAK", alphabet, n_per_pool * 4),
             "matched_train.fasta": ("DECOY", alphabet, n_per_pool * 4),
             "composition_train.fasta": ("COMP", alphabet, n_per_pool),
             "positives_val.fasta": ("AMP", amp_rich, n_per_pool),
             "negatives_val.fasta": ("WEAK", alphabet, n_per_pool),
             "filler_train.fasta": ("FILL", alphabet, n_per_pool)}
    for name, (tag, pool_alphabet, n) in pools.items():
        with (root / name).open("w", encoding="utf-8") as fh:
            for i in range(n):
                length = rng.randint(8, 30)
                seq = "".join(rng.choice(pool_alphabet) for _ in range(length))
                fh.write(f">{tag}_{i}\n{seq}\n")
    # build needs a manifest; the synthetic layer names its own files so the real
    # sources.yaml is never touched
    with (root / "sources.yaml").open("w", encoding="utf-8") as fh:
        fh.write("sources:\n")
        for i, (name, (tag, _, _)) in enumerate(pools.items()):
            if "_val" in name:
                continue
            layer = ("bacterial_amp" if name.startswith("positives")
                     else "hard_negative" if "matched" in name
                     else "negative_background")
            fh.write(f"  - id: synth_{i:02d}_{tag.lower()}\n"
                     f"    path: {root / name}\n"
                     f"    format: fasta\n"
                     f"    layer: {layer}\n"
                     f"    label: {1 if layer == 'bacterial_amp' else 0}\n")
    # Every sequence in the manifest needs a cluster, not only the ones in *_train: build
    # checks coverage across the whole table before it splits.
    with (root / "clusters_train.tsv").open("w", encoding="utf-8") as fh:
        fh.write("seq\tcluster\n")
        # One cluster per sequence: the smoke layer is tiny, and with only a handful of
        # clusters the grouped splitter cannot fill val and test at 3% / 5%. Homology
        # grouping is not what this layer is testing - the real job uses the v6 table.
        uid = 0
        for name, _ in pools.items():
            if "_val" in name:
                continue
            for line in (root / name).read_text(encoding="utf-8").splitlines():
                if line and not line.startswith(">"):
                    fh.write(f"{line}\t{uid}\n")
                    uid += 1
    return root


def main() -> int:
    import numpy as np

    sys.path.insert(0, str(PKG))
    OUT.mkdir(parents=True, exist_ok=True)

    # Before anything else: a local smoke run needs a data layer, and the sandbox has none.
    if os.environ.get("V9_SYNTHETIC") == "1":
        if not (DATA / "sources.yaml").exists():
            build_synthetic_data_layer(DATA)

    arm = os.environ.get("V9_ARM", "M6").upper()
    label = os.environ.get("V9_LABEL", arm)
    target_fpr = float(os.environ.get("V9_TARGET_FPR", "0.01"))
    smoke = os.environ.get("V9_SMOKE") == "1"
    # 35M at 512 residues fits the batch v6 used; the 650M arm had to drop to 8.
    feat_batch = int(os.environ.get("V9_FEATURE_BATCH", "64"))
    backend = "fair-esm"
    score_batch = max(feat_batch * 2, 16)
    if arm not in ("M6", "M6_ATTN", "M6_CONCAT"):
        raise RuntimeError(f"unknown v9 arm {arm!r}")
    if smoke:
        # A smoke run exists to exercise the plumbing on a CPU-only box, so it must not be
        # able to claim it used the real encoder. The numbers it produces are meaningless by
        # construction and every artifact says so.
        backend = os.environ.get("V9_BACKEND", "mock")

    from sklearn.metrics import roc_auc_score

    from dualamp_lite.headmetrics import partial_auroc, sensitivity_at_fpr

    report: dict = {
        "stage": "v9_arm", "arm": arm, "label": label,
        "backbone": {"model_name": MODEL_NAME, "hf_model_id": HF_MODEL_ID,
                     "repr_layer": REPR_LAYER, "embed_dim": EMBED_DIM, "frozen": True},
        "select_metric": "auroc", "loss": "bce", "target_fpr": target_fpr,
        "max_residues": MAX_RESIDUES,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if os.environ.get("V9_SYNTHETIC") == "1":
        report["synthetic"] = True
        report["warning"] = ("SYNTHETIC data layer and mock encoder: plumbing validation only, "
                             "no number from this run may enter the thesis")

    # ------------------------------------------------------------------ train
    # Same steps, same order, same flags as v7 arm A and v8's arms. Only the model differs:
    # that is the whole point of the comparison.
    work = OUT / "work"
    epochs = "2" if smoke else os.environ.get("V9_EPOCHS", "60")
    folds = "2" if smoke else os.environ.get("V9_FOLDS", "5")
    seeds = "1" if smoke else os.environ.get("V9_SEEDS", "1,2,3")

    build_cmd = [
        sys.executable, "-m", "dualamp_lite", "build", "--workdir", str(work),
        "--manifest", str(DATA / "sources.yaml"),
        "--cluster-method", "precomputed",
        "--cluster-table", str(DATA / "clusters_train.tsv"), "--no-scrambled",
        "--test-frac", "0.05", "--val-frac", "0.03",
    ]
    features_cmd = [
        sys.executable, "-m", "dualamp_lite", "features", "--workdir", str(work),
        "--backend", backend, "--batch-size", str(feat_batch),
        "--model-name", MODEL_NAME, "--hf-model-id", HF_MODEL_ID,
        "--repr-layer", str(REPR_LAYER), "--max-residues", str(MAX_RESIDUES),
    ]
    train_cmd = [
        sys.executable, "-m", "dualamp_lite", "train", "--workdir", str(work),
        "--models", arm, "--seeds", seeds, "--folds", folds,
        "--epochs", epochs, "--loss", "bce",
        "--select-metric", "auroc", "--target-fpr", str(target_fpr),
    ]
    log_path = OUT / f"v9_train_{arm}.log"
    report["steps"] = {}
    for step_name, cmd in (("build", build_cmd), ("features", features_cmd),
                           ("train", train_cmd)):
        t0 = time.time()
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write("\n$ " + " ".join(cmd) + "\n")
            fh.flush()
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               cwd=str(PKG), env={**os.environ, "PYTHONPATH": str(PKG)})
        report["steps"][step_name] = {"rc": p.returncode,
                                      "seconds": round(time.time() - t0, 1)}
        if p.returncode != 0:
            report["status"] = f"{step_name.upper()}_FAILED"
            report["train_rc"] = p.returncode
            report["tail"] = log_path.read_text(errors="replace")[-3000:]
            (OUT / f"v9_arm_{arm}_report.json").write_text(
                json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
            return p.returncode
    log_path.unlink(missing_ok=True)

    import pandas as pd
    import torch
    import joblib

    from dualamp_lite import biophys as dl_biophys
    from dualamp_lite import config as dl_config
    from dualamp_lite import features as dl_feat
    from dualamp_lite import models as dl_models
    from dualamp_lite import train as dl_train
    from dualamp_lite import utils as dl_utils

    paths = dl_config.Paths(work)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # ------------------------------------------------------- representation audit
    # A silent fallback to the 35M weights would still "work" and would quietly
    # reproduce v6 under a new name. Check the width that was actually stored.
    meta_path = paths.feature_meta
    if not meta_path.exists():
        raise RuntimeError(f"feature metadata missing at {meta_path}")
    meta = json.loads(meta_path.read_text())
    report["feature_meta"] = {k: meta.get(k) for k in
                              ("backend", "model_name", "repr_layer", "embed_dim")}
    # The fusion is the only thing that may differ between arms, so the representation is
    # audited here as well as in v8: a silent fallback would make M6 look like a fusion win.
    if meta.get("backend") != "fair-esm":
        if not smoke:
            raise RuntimeError(f"feature backend is {meta.get('backend')!r}, not fair-esm")
        report["warning"] = ("MOCK feature backend: this run validates plumbing only and "
                             "its numbers are meaningless by construction")
    if smoke and backend != "fair-esm":
        report["warning"] = ("MOCK feature backend: plumbing validation only, numbers are "
                             "meaningless by construction")
    if int(meta.get("embed_dim") or 0) != EMBED_DIM:
        raise RuntimeError(f"embed_dim mismatch: stored {meta.get('embed_dim')}, "
                           f"v9 expects {EMBED_DIM}")
    if int(meta.get("repr_layer") or 0) != REPR_LAYER:
        raise RuntimeError(f"repr_layer mismatch: stored {meta.get('repr_layer')}, "
                           f"v9 expects {REPR_LAYER}")

    # ------------------------------------------------------------- fusion audit
    # If build_model resolved the arm to the old M3 path the run would still produce
    # numbers, and they would be mislabelled as a fusion result. Refuse that.
    probe = dl_models.build_model(arm, embed_dim=EMBED_DIM, n_physio=35)
    report["model"] = {
        "class": type(probe).__name__,
        "fusion_dim": int(getattr(probe, "fusion_dim", -1)),
        "use_attention": bool(getattr(probe, "use_attention", False)),
        "n_params": int(sum(q.numel() for q in probe.parameters() if q.requires_grad)),
    }
    if type(probe).__name__ != "BiophysAttendsResidues":
        raise RuntimeError(f"arm {arm} resolved to {type(probe).__name__}, not the v9 fusion")
    expected_attention = arm != "M6_CONCAT"
    if report["model"]["use_attention"] != expected_attention:
        raise RuntimeError(f"arm {arm} has use_attention={report['model']['use_attention']}")
    del probe

    # ------------------------------------------------------------------ score
    # The test fold never enters training, so its features are built here with the
    # scaler training fitted - refitting would change the model being evaluated.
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
    cpath = DATA / "clusters_train.tsv"
    if cpath.exists():
        for line in cpath.read_text(encoding="utf-8").splitlines()[1:]:
            if "\t" in line:
                seq, cid = line.split("\t")[:2]
                cluster_map[seq] = cid
    frame["cluster"] = [cluster_map.get(s, abs(hash(s)) % 10_000_000) for s in frame["seq"]]
    frame.to_csv(paths.split_csv("test"), index=False)

    scaler = joblib.load(paths.scaler)
    feat_cfg = dl_config.FeatureConfig()
    feat_cfg.model_name = MODEL_NAME
    feat_cfg.hf_model_id = HF_MODEL_ID
    feat_cfg.repr_layer = REPR_LAYER
    feat_cfg.embed_dim = EMBED_DIM
    feat_cfg.max_residues = MAX_RESIDUES
    encoder = dl_feat.build_encoder(feat_cfg, dl_utils.device_of(feat_cfg.device))

    seqs = frame["seq"].tolist()
    raw = dl_biophys.compute_features(seqs)
    physio = scaler.transform(raw).astype(np.float32)

    # The peptides are all <= 50aa (checked against the v6 data layer), so the chunked
    # float16 buffer is ~1.9 GB at 1280 dims, not the 38 GB a whole-fold float32 block
    # would need. Encoding in chunks keeps peak GPU use to one batch.
    max_len = min(MAX_RESIDUES, max(len(s) for s in seqs))
    dim = int(getattr(encoder, "dim", EMBED_DIM))
    if dim != EMBED_DIM:
        raise RuntimeError(f"encoder reports width {dim}, v9 expects {EMBED_DIM}")
    residue = np.zeros((len(seqs), max_len, dim), dtype=np.float16)
    mask = np.zeros((len(seqs), max_len), dtype=bool)
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(seqs), score_batch):
            chunk = seqs[start:start + score_batch]
            r, m, _ = encoder.encode(chunk, batch_size=score_batch)
            take = min(r.shape[1], max_len)
            residue[start:start + len(chunk), :take] = r[:, :take].astype(np.float16)
            mask[start:start + len(chunk), :take] = m[:, :take]
    report["feature_extraction"] = {"seconds": round(time.time() - t0, 1),
                                    "max_len": max_len, "dim": dim,
                                    "n": int(len(seqs))}
    mean = ((residue.astype(np.float32) * mask[..., None]).sum(1)
            / np.maximum(mask.sum(1, keepdims=True), 1)).astype(np.float32)

    bundle = dl_train.Bundle(
        residue=residue,
        mask=mask,
        mean=mean,
        physio=physio,
        tokens=dl_train._tokens_from_seqs(frame["seq"].to_numpy()),
        labels=frame["label"].to_numpy(dtype=np.int64),
        clusters=frame["cluster"].to_numpy(dtype=np.int64),
        seq_ids=frame["seq_id"].to_numpy(dtype=str),
        seqs=frame["seq"].to_numpy(dtype=str),
    )
    labels = np.asarray(bundle.labels).astype(int)
    layers = frame["layer"].to_numpy()

    def ensemble(name: str):
        """Average the per-seed test probabilities; also grab one attention map.

        Returning both from one pass keeps the attention dump consistent with the scores:
        the map comes from seed 1, the same checkpoint whose probabilities are in the
        ensemble, rather than from a separately built model that might have loaded
        different weights.
        """
        probs, attention = [], None
        for seed in (1, 2, 3, 4, 5):
            ckpt = paths.model / f"{name}_seed{seed}.pt"
            if not ckpt.exists():
                continue
            blob = torch.load(ckpt, map_location=device, weights_only=False)
            model = dl_models.build_model(name, embed_dim=blob["embed_dim"],
                                          n_physio=blob["n_physio"]).to(device)
            model.load_state_dict(blob["state_dict"])
            if seed == 1 and getattr(model, "use_attention", False):
                attention = _attention_maps(model, bundle, labels, layers, device)
            probs.append(dl_train.predict_bundle(model, bundle,
                                                 dl_config.TrainConfig(), device))
        if not probs:
            return np.array([]), None
        return np.mean(probs, axis=0), attention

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
    p, attention = ensemble(arm)
    if p.size == 0:
        report["status"] = "no_checkpoints"
        (OUT / f"v9_arm_{arm}_report.json").write_text(
            json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        return 5

    pauc = float(partial_auroc(labels, p, target_fpr))
    entry: dict = {
        "auroc": round(float(roc_auc_score(labels, p)), 6),
        "auroc_ci": boot_ci(labels, p, lambda y, s: roc_auc_score(y, s)),
        "sensitivity": {},
        "pauc_at_target_fpr": round(pauc, 4) if np.isfinite(pauc) else None,
    }
    for pool, m in neg_masks.items():
        if int(m.sum()) < 20 or int(pos_mask.sum()) < 20:
            entry["sensitivity"][pool] = None
            continue
        keep = pos_mask | m
        val = float(sensitivity_at_fpr(labels[keep], p[keep], target_fpr))
        if not np.isfinite(val):
            entry["sensitivity"][pool] = None
            entry.setdefault("budget_unreachable", []).append(pool)
        else:
            entry["sensitivity"][pool] = round(val, 4)
    report["models"] = {arm: entry}

    # Per-peptide scores travel home as gzipped CSV: the relay's collector skips
    # "_scores.npz" (it is excluded from git), so the CSV is the transport. It is also what
    # makes M6-vs-M6_CONCAT and M6-vs-C1 paired bootstraps instead of a comparison of
    # independent point estimates.
    import gzip

    with gzip.open(OUT / f"v9_scores_{arm}.csv.gz", "wt", encoding="utf-8") as fh:
        fh.write(f"seq_id,label,layer,length,{arm}\n")
        for i in range(len(labels)):
            fh.write(f"{frame['seq_id'].iloc[i]},{int(labels[i])},{layers[i]},"
                     f"{int(frame['length'].iloc[i])},{p[i]:.6f}\n")
    report["scores_csv"] = f"v9_scores_{arm}.csv.gz"

    np.savez_compressed(OUT / f"v9_scores_{arm}.npz",
                        labels=labels.astype(np.int8),
                        layers=np.asarray(layers, dtype="U32"),
                        seq_ids=np.asarray(frame["seq_id"], dtype="U32"),
                        **{arm: p.astype(np.float32)})
    report["scores_file"] = f"v9_scores_{arm}.npz"

    if attention is not None:
        w = attention["weights"]
        np.savez_compressed(OUT / f"v9_attention_{arm}.npz",
                            attention=w,
                            example_index=attention["idx"],
                            example_seq_ids=np.asarray(
                                frame["seq_id"].to_numpy()[attention["idx"]], dtype="U32"),
                            descriptors=np.asarray(dl_biophys.FEATURE_NAMES, dtype="U32"),
                            note="weights are (n_examples, n_descriptors, n_residues); padded "
                                 "columns are zeroed and each descriptor row sums to 1 over "
                                 "the real residues")
        # A cheap summary so the thesis can quote concentration without loading the npz.
        row_sums = w.sum(axis=2)
        report["attention_dump"] = {
            "file": f"v9_attention_{arm}.npz",
            "shape": list(w.shape),
            "n_examples": int(w.shape[0]),
            "n_descriptors": int(w.shape[1]),
            "max_weight_mean": round(float(w.max(axis=2).mean()), 4),
            "effective_positions_mean": round(
                float((1.0 / np.maximum((w ** 2).sum(axis=2), 1e-12)).mean()), 2),
            "rows_repaired_from_all_padded": attention.get("n_repaired_rows"),
            "row_sum_min": round(float(row_sums.min()), 4),
            "row_sum_max": round(float(row_sums.max()), 4),
        }

    report["status"] = "SMOKE_ONLY" if smoke else "OK"
    report["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (OUT / f"v9_arm_{arm}_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(entry["sensitivity"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
