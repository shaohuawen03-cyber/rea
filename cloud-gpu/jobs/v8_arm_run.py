#!/usr/bin/env python3
"""Run one v8 arm: extract features from a larger frozen ESM-2, train, score.

Split from ``v8_train.py`` so that a failure in one arm cannot take the other's
already-finished numbers down with it - that is exactly what cost v7 four attempts.

Differences from ``v7_arm_run.py``, each one checked against the upstream source
before being written down:

1. **The backbone is a parameter.** Only ``--model-name`` / ``--repr-layer`` change.
   ``build_model`` takes ``embed_dim`` from the feature tensor (``train.py:567``), so a
   1280-dim representation needs no model-code change.

2. **``--max-residues`` stays at 512**, the value v7 actually ran with (confirmed from
   its ``feature_meta.json``, not the CLI default of 512 being assumed). Changing it
   would change the tensor shapes and the memory profile - and break comparability.

3. **The clustering table is ``clusters_train.tsv``**, as in v7. The shorter
   ``clusters.tsv`` is a different file with different contents.

4. **Feature buffers are float16 in memory, not float32.** At 650M the width is 1280
   instead of 480 and a (14,478 x 512 x 1280) float32 array is 38 GB, which no Kaggle
   GPU box will hold. Accumulating per chunk in float16 halves it, and the peer work
   stores float16 anyway (``storage_dtype`` default). The pooled mean goes back to
   float32 before use, which is where the precision actually matters.

5. **Per-sequence test scores are written out.** v7 discarded them and the thesis has
   had to record "the paired test could not be run". Here they land in ``v8_scores.npz``
   so the arm comparison is a real paired bootstrap.

Env
---
  V8_ARM, V8_LABEL                     arm id and human label
  V8_MODEL_NAME, V8_HF_MODEL_ID        fair-esm loader name and HF fallback id
  V8_REPR_LAYER, V8_EMBED_DIM          which layer, and its width
  V8_TARGET_FPR                        false-positive budget
  V8_ARM_OUT                           where this arm writes
  V6_OUT_DIR                           the v6 data layer
  LEANREA_PKG                          patched dualamp-lite checkout
  V8_EPOCHS, V8_FOLDS, V8_SEEDS, V8_SMOKE, V8_FEATURE_BATCH, V8_BACKEND
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(os.environ.get("V8_ARM_OUT", "/kaggle/working/arm"))
DATA = Path(os.environ.get("V6_OUT_DIR", "/kaggle/working/v6data"))
PKG = Path(os.environ.get("LEANREA_PKG", "/tmp/leanrea/dualamp-lite"))

#: v7's setting. Not a default to be assumed - read back from its feature_meta.json.
MAX_RESIDUES = 512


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

    arm = os.environ.get("V8_ARM", "E1")
    label = os.environ.get("V8_LABEL", arm)
    model_name = os.environ.get("V8_MODEL_NAME", "esm2_t33_650M_UR50D")
    hf_model_id = os.environ.get("V8_HF_MODEL_ID", "facebook/esm2_t33_650M_UR50D")
    repr_layer = int(os.environ.get("V8_REPR_LAYER", "33"))
    embed_dim = int(os.environ.get("V8_EMBED_DIM", "1280"))
    target_fpr = float(os.environ.get("V8_TARGET_FPR", "0.01"))
    smoke = os.environ.get("V8_SMOKE") == "1"
    # 650M at 512 residues needs a smaller batch than the 35M run used.
    feat_batch = int(os.environ.get("V8_FEATURE_BATCH", "8"))
    # fair-esm is the only backend whose numbers may enter the thesis; "mock" exists so
    # the plumbing can be exercised on a CPU-only box, and the audit below rejects it
    # unless this is explicitly a smoke run.
    backend = os.environ.get("V8_BACKEND", "fair-esm")
    score_batch = max(feat_batch * 2, 16)

    from sklearn.metrics import roc_auc_score

    from dualamp_lite.headmetrics import partial_auroc, sensitivity_at_fpr

    report: dict = {
        "stage": "v8_arm", "arm": arm, "label": label,
        "backbone": {"model_name": model_name, "hf_model_id": hf_model_id,
                     "repr_layer": repr_layer, "embed_dim": embed_dim},
        "select_metric": "auroc", "loss": "bce", "target_fpr": target_fpr,
        "max_residues": MAX_RESIDUES,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    # ------------------------------------------------------------------ train
    # Same steps, same order, same flags as v7 arm A except the representation.
    work = OUT / "work"
    epochs = "2" if smoke else os.environ.get("V8_EPOCHS", "60")
    folds = "2" if smoke else os.environ.get("V8_FOLDS", "5")
    seeds = "1" if smoke else os.environ.get("V8_SEEDS", "1,2,3")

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
        "--model-name", model_name, "--hf-model-id", hf_model_id,
        "--repr-layer", str(repr_layer), "--max-residues", str(MAX_RESIDUES),
    ]
    train_cmd = [
        sys.executable, "-m", "dualamp_lite", "train", "--workdir", str(work),
        "--models", "M1,M2,M3", "--seeds", seeds, "--folds", folds,
        "--epochs", epochs, "--loss", "bce",
        "--select-metric", "auroc", "--target-fpr", str(target_fpr),
    ]
    log_path = OUT / f"v8_train_{arm}.log"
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
            (OUT / f"v8_arm_{arm}_report.json").write_text(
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
    if meta.get("backend") != "fair-esm":
        if not smoke:
            raise RuntimeError(f"feature backend is {meta.get('backend')!r}, not fair-esm")
        report["warning"] = ("MOCK feature backend: this run validates plumbing only and "
                             "its numbers are meaningless by construction")
    if int(meta.get("embed_dim") or 0) != embed_dim:
        raise RuntimeError(f"embed_dim mismatch: stored {meta.get('embed_dim')}, "
                           f"arm expects {embed_dim}")
    if int(meta.get("repr_layer") or 0) != repr_layer:
        raise RuntimeError(f"repr_layer mismatch: stored {meta.get('repr_layer')}, "
                           f"arm expects {repr_layer}")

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
    feat_cfg.model_name = model_name
    feat_cfg.hf_model_id = hf_model_id
    feat_cfg.repr_layer = repr_layer
    feat_cfg.embed_dim = embed_dim
    feat_cfg.max_residues = MAX_RESIDUES
    encoder = dl_feat.build_encoder(feat_cfg, dl_utils.device_of(feat_cfg.device))

    seqs = frame["seq"].tolist()
    raw = dl_biophys.compute_features(seqs)
    physio = scaler.transform(raw).astype(np.float32)

    # The peptides are all <= 50aa (checked against the v6 data layer), so the chunked
    # float16 buffer is ~1.9 GB at 1280 dims, not the 38 GB a whole-fold float32 block
    # would need. Encoding in chunks keeps peak GPU use to one batch.
    max_len = min(MAX_RESIDUES, max(len(s) for s in seqs))
    dim = int(getattr(encoder, "dim", embed_dim))
    if dim != embed_dim:
        raise RuntimeError(f"encoder reports width {dim}, arm expects {embed_dim}")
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
    scores_out = {}
    for name in ("M1", "M2", "M3"):
        p = ensemble(name)
        if p.size == 0:
            report["models"][name] = {"status": "no_checkpoints"}
            continue
        scores_out[name] = p.astype(np.float32)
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
            y_pool, s_pool = labels[keep], p[keep]
            # Reuse the audited helper (1,500 random cases against brute force) instead
            # of re-deriving the threshold rule here. It returns NaN when ties make the
            # 1% budget unreachable; NaN is not valid JSON, so record it as such.
            val = float(sensitivity_at_fpr(y_pool, s_pool, target_fpr))
            if not np.isfinite(val):
                entry["sensitivity"][pool] = None
                entry.setdefault("budget_unreachable", []).append(pool)
            else:
                entry["sensitivity"][pool] = round(val, 4)
        report["models"][name] = entry

    # Per-sequence scores, so v8's arm comparison can be a paired bootstrap. v7 did not
    # keep these and the thesis had to record the missing test as a limitation.
    #
    # Two files on purpose: the npz stays local to the kernel, and a compact CSV is what
    # travels home. The relay's collector skips anything matching "_scores.npz" (it is
    # excluded from git), so the CSV is the transport - ~250 KB gzipped for 14k peptides,
    # comfortably under the 2 MiB per-file cap.
    if scores_out:
        import gzip

        cols = ["seq_id", "label", "layer", "length"] + sorted(scores_out)
        with gzip.open(OUT / f"v8_scores_{arm}.csv.gz", "wt", encoding="utf-8") as fh:
            fh.write(",".join(cols) + "\n")
            for i in range(len(labels)):
                row = [str(frame["seq_id"].iloc[i]), str(int(labels[i])), str(layers[i]),
                       str(int(frame["length"].iloc[i]))]
                row += [f"{scores_out[m][i]:.6f}" for m in sorted(scores_out)]
                fh.write(",".join(row) + "\n")
        report["scores_csv"] = f"v8_scores_{arm}.csv.gz"

        # Fixed-width unicode, not object arrays: pandas hands back object dtype, which
        # would force every reader to pass allow_pickle=True.
        np.savez_compressed(OUT / "v8_scores.npz",
                            labels=labels.astype(np.int8),
                            layers=np.asarray(layers, dtype="U32"),
                            seq_ids=np.asarray(frame["seq_id"], dtype="U32"),
                            **scores_out)
        report["scores_file"] = "v8_scores.npz"

    report["status"] = "SMOKE_ONLY" if smoke else "OK"
    report["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (OUT / f"v8_arm_{arm}_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report["models"].get(k, {}).get("sensitivity")
                      for k in ("M1", "M2", "M3")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
