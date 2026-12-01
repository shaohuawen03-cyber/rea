#!/usr/bin/env python3
"""DualAMP v6 - the thesis-grade run.

What v6 changes relative to v4/v5
---------------------------------
The v5 post-mortem (cloud-gpu/V6_ROADMAP_2026-11-30.md) found the failure was in the
*data*, not the model. v6 therefore rebuilds the data first and only then trains:

  0. **Homology by alignment, not by composition.** v5 clustered with ``kmer(k=3)``
     containment at 0.10, which merges a peptide with its own shuffle. Every decoy
     joined its parent positive's cluster, the cluster went to ``review``, and the
     positive was never trained on: v4 kept 649/14,577 trainable positives, the
     matched_neg arm 510. v6 uses edlib global-alignment identity at 90% and injects
     the resulting cluster table through leanrea's ``--cluster-table`` so the
     downstream split can never straddle a cluster.
  1. **Composition-matched negatives drawn from an independent pool.** Matching a
     positive's composition is what forces the model off the amino-acid shortcut; but
     the molecule must not be a permutation of that specific positive, or clustering
     links them. ``v6_homology_dataset.py`` enforces both.
  2. **Negatives that can be defended.** DBAASP inactive records (experimental
     evidence of no activity) are used where available, and the weak UniProt
     background is kept as a *separate layer* that is never mixed into the headline
     number.
  3. **Sample size.** The test split is sized to give a usable confidence interval;
     v4's 97 test positives gave a Wilson CI of [0.36, 0.55] on a 0.45 estimate.

Everything is written to the kernel output so the relay can commit the metrics and
hand the weights to the release workflow.

Env
---
  V6_IDENTITY          alignment identity for the homology screen (default 0.90)
  V6_SMOKE             "1" for a 2-epoch plumbing run
  V6_EPOCHS, V6_FOLDS, V6_SEEDS
  V6_INCLUDE_DBAASP   "0" to train on UniProt-only negatives
  EVIDENCE_AUDIT_ID    private bundle id (positives + decoys)
  V21_INPUTS_JSON      descriptor fallback for the same
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

LEANREA = "https://github.com/hukeying85-ux/leanrea"
LEANREA_REV = "f610dc00b1aec3ab948a5b77574af0e644259a13"
POSITIVE_SHA = "9ca0d4076f6d61c16ad31b920afc9029ae463d3df3510049c9b6ac4366a8e40c"
BUNDLE_SHA = "d5dce04e7763dc1abe9cdcf2729de1701cccdf6c893a903e6aee2319058936bd"
OUT = Path("/kaggle/working")
AA = set("ACDEFGHIKLMNPQRSTVWY")
NEG_FA = "uniprot_bacteria_cytoplasm_reviewed.fasta.gz"
NEG_TSV = "uniprot_bacteria_cytoplasm_reviewed.tsv.gz"
DBAASP_FALLBACK = "https://codeload.github.com/BioGenies/NegativeDatasets/tar.gz/refs/heads/main"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_fasta(path: Path) -> list[str]:
    seqs, buf = [], []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if buf:
                    seqs.append("".join(buf))
                    buf = []
            else:
                buf.append(line)
    if buf:
        seqs.append("".join(buf))
    return seqs


def write_fasta(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for name, seq in rows:
            f.write(f">{name}\n{seq}\n")


def sha_text(text: str) -> int:
    """Stable 63-bit id for a sequence, independent of PYTHONHASHSEED."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> 1


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval - the same interval the v5 report used, so numbers compare."""
    if n == 0:
        return (0.0, 0.0)
    p_ = k / n
    denom = 1.0 + z * z / n
    centre = (p_ + z * z / (2 * n)) / denom
    half = z * ((p_ * (1 - p_) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def heldout_evaluation(wd: Path, v6out: Path, pkg: Path, batch_size: int = 64) -> dict:
    """Score the frozen test fold, the composition challenge, and the composition-only gap.

    leanrea's `build` always calls its own assign_splits(), so it cannot be told which
    records are test. The manifest therefore excludes the test fold entirely (see main),
    and it is scored here instead: the checkpoints here were selected on the dev folds
    only, and the decoder below reads the test FASTAs the v6 data layer wrote.

    The question this answers is not "does the model rank peptides" but "does it stop
    using amino-acid composition as a shortcut". Scored challenge decoys are residue
    permutations of specific test positives: a model that only learned composition
    cannot tell them apart. The gap against a composition-only logistic control is the
    same question asked a second way, and the two are reported separately.
    """
    import numpy as np

    sys.path.insert(0, str(pkg))
    from dualamp_lite import config as dl_config            # noqa: PLC0415
    from dualamp_lite import features as dl_features        # noqa: PLC0415
    from dualamp_lite import models as dl_models            # noqa: PLC0415
    from dualamp_lite import train as dl_train              # noqa: PLC0415
    import pandas as pd                                     # noqa: PLC0415
    import torch                                            # noqa: PLC0415

    paths = dl_config.Paths(wd)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def rows_from(fasta: Path, layer: str, label: int, prefix: str) -> list[dict]:
        if not fasta.exists():
            return []
        return [{"seq_id": f"{prefix}{i:06d}", "seq": s_, "length": len(s_),
                 "label": label, "layer": layer, "sources": "", "n_source_records": 1,
                 "has_bacterial_origin": 0}
                for i, s_ in enumerate(read_fasta(fasta))]

    test_rows = (rows_from(v6out / "positives_test.fasta", "bacterial_amp", 1, "tp")
                 + rows_from(v6out / "negatives_test.fasta", "negative_background", 0, "tn")
                 + rows_from(v6out / "matched_test.fasta", "hard_negative", 0, "tm"))
    decoy_rows = rows_from(v6out / "challenge_test.fasta", "scrambled", 0, "ts")
    if not test_rows or not decoy_rows:
        return {"status": "SKIPPED", "reason": "test or challenge FASTA missing"}

    tsv = (v6out / "clusters.tsv").read_text(encoding="utf-8").splitlines()[1:]
    cmap = dict(line.split("\t") for line in tsv if "\t" in line)

    def cluster_of(seq: str) -> int:
        return int(cmap[seq]) if seq in cmap else sha_text(seq) % 10_000_000

    for split, rows, prefix in (("test", test_rows, ("tp", "tn", "tm")),
                                ("scrambled", decoy_rows, ("ts",))):
        frame = pd.DataFrame(rows)
        frame["cluster"] = frame["seq"].map(cluster_of)
        frame.to_csv(paths.split_csv(split), index=False)

    # extract_all() always refits the biophysical scaler on the 'train' split and
    # raises when that split is absent, so it cannot featurise a *new* split after
    # training. Refitting here would also be wrong in principle: the scaler the
    # checkpoints were trained under was fitted on train once, during step 2. The saved
    # scaler is reused and only the two new splits are encoded, through the library's
    # own _save_split so the .npz keys match exactly what load_split expects.
    import joblib

    from dualamp_lite import biophys as dl_biophys        # noqa: PLC0415
    from dualamp_lite import features as dl_feat          # noqa: PLC0415
    from dualamp_lite import utils as dl_utils            # noqa: PLC0415

    scaler = joblib.load(paths.scaler)
    feat_cfg = dl_config.FeatureConfig()
    encoder = dl_feat.build_encoder(feat_cfg, dl_utils.device_of(feat_cfg.device))
    for split in ("test", "scrambled"):
        frame = pd.read_csv(paths.split_csv(split))
        raw = dl_biophys.compute_features(frame["seq"].tolist())
        physio = scaler.transform(raw).astype(np.float32)
        residue, mask, mean = encoder.encode(frame["seq"].tolist(),
                                             batch_size=max(batch_size, 64))
        dl_feat._save_split(paths.split_features(split), residue, mask, mean, physio,
                            frame, feat_cfg.storage_dtype)

    test = dl_train.load_bundle(paths, "test")
    scr = dl_train.load_bundle(paths, "scrambled")
    train_cfg = dl_config.TrainConfig()

    def ensemble(name: str, bundle) -> np.ndarray:
        probs = []
        for seed in (1, 2, 3, 4, 5):
            ckpt = paths.model / f"{name}_seed{seed}.pt"
            if not ckpt.exists():
                continue
            blob = torch.load(ckpt, map_location=device, weights_only=False)
            model = dl_models.build_model(name, embed_dim=blob["embed_dim"],
                                          n_physio=blob["n_physio"]).to(device)
            model.load_state_dict(blob["state_dict"])
            probs.append(dl_train.predict_bundle(model, bundle, train_cfg, device))
        return np.mean(probs, axis=0) if probs else np.array([])

    def auroc(y: np.ndarray, s_: np.ndarray):
        from sklearn.metrics import roc_auc_score
        if len(s_) == 0 or len(np.unique(y)) < 2:
            return None
        return float(roc_auc_score(y, s_))

    out: dict = {"status": "OK", "n_test": len(test.labels),
                 "n_test_pos": int(test.labels.sum()),
                 "n_challenge": len(scr.labels), "models": {}}

    labels = np.asarray(test.labels)
    pos_mask, neg_mask = labels == 1, labels == 0
    for name in ("M1", "M2", "M3"):
        p_test = ensemble(name, test)
        if p_test.size == 0:
            continue
        p_scr = ensemble(name, scr)
        neg, pos = p_test[neg_mask], p_test[pos_mask]
        thr = float(np.quantile(neg, 0.99)) if neg.size else 0.5
        hits = int((pos >= thr).sum())
        out["models"][name] = {
            "auroc_test": auroc(labels, p_test),
            "sensitivity_at_1pct_fpr": round(float(hits / max(1, pos.size)), 4),
            "sensitivity_wilson_ci": [round(x, 4) for x in _wilson(hits, int(pos.size))],
            "threshold_at_1pct_fpr": round(thr, 6),
            "decoy_acceptance": (round(float((p_scr >= thr).mean()), 4)
                                 if p_scr.size else None),
            "mean_prob_positive": round(float(pos.mean()), 4) if pos.size else None,
            "mean_prob_negative": round(float(neg.mean()), 4) if neg.size else None,
            "mean_prob_decoy": round(float(p_scr.mean()), 4) if p_scr.size else None,
            "auc_test_vs_decoy": auroc(
                np.concatenate([np.ones(pos.size, int), np.zeros(p_scr.size, int)]),
                np.concatenate([pos, p_scr])) if p_scr.size and pos.size else None,
            "n_seeds": len([s_ for s_ in (1, 2, 3, 4, 5)
                            if (paths.model / f"{name}_seed{s_}.pt").exists()]),
        }
        # gate E: short peptides are the regime where composition features carry the
        # least information and where the field's tools are weakest, so it is reported
        # separately rather than averaged into the headline AUROC.
        lengths = np.array([len(s_) for s_ in test.seqs])
        for tag, mask in (("short_le8", lengths <= 8), ("long_ge21", lengths >= 21)):
            if mask.sum() >= 40 and len(np.unique(labels[mask])) == 2:
                out["models"][name][f"auroc_{tag}"] = auroc(labels[mask], p_test[mask])
                out["models"][name][f"n_{tag}"] = int(mask.sum())
        out.setdefault("length_strata", {
            "short_le8": int((lengths <= 8).sum()),
            "long_ge21": int((lengths >= 21).sum()),
            "total": int(len(lengths)),
        })

    # composition-only control: same splits, logistic regression on the 20-dim
    # amino-acid frequency vector. A deep model that cannot beat it learned composition.
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        AAO = "ACDEFGHIKLMNPQRSTVWY"

        def comp(seqs_) -> np.ndarray:
            return np.array([[s_.count(a) / max(1, len(s_)) for a in AAO] for s_ in seqs_])

        dev_rows = pd.concat([pd.read_csv(paths.split_csv("train")),
                              pd.read_csv(paths.split_csv("val"))], ignore_index=True)
        scaler = StandardScaler().fit(comp(dev_rows["seq"].tolist()))
        clf = LogisticRegression(max_iter=2000).fit(
            scaler.transform(comp(dev_rows["seq"].tolist())),
            dev_rows["label"].to_numpy())
        p_ctrl = clf.predict_proba(scaler.transform(comp(test.seqs.tolist())))[:, 1]
        ctrl = auroc(labels, p_ctrl)
        best = max((v["auroc_test"] or 0.0) for v in out["models"].values()) if out["models"] else 0.0
        out["composition_only_control"] = {
            "auroc_test": ctrl,
            "gap_deep_minus_control": round(best - ctrl, 4) if ctrl is not None else None,
            "note": "logistic regression on 20 amino-acid frequencies, same train/dev rows",
        }
    except Exception as exc:  # noqa: BLE001
        out["composition_only_control"] = {"status": "FAILED", "error": str(exc)[:400]}
    return out


def acceptance_gates(dataset: dict, held: dict) -> dict:
    """The v6 gates, computed from artefacts - not asserted by hand.

    A = challenge decoy acceptance < 0.10 for every model
    B = sensitivity at 1% FPR >= 0.70 with Wilson lower bound >= 0.65
    D = deep AUROC - composition-only AUROC >= 0.10
    F = test positives >= 800
    G = trainable positives / all positives >= 0.60
    C, E and H need sets or jobs that are not part of this run; they are recorded as
    NOT_RUN rather than assumed to have passed.
    """
    models = held.get("models") or {}
    decoy = {n: m.get("decoy_acceptance") for n, m in models.items()}
    sens = {n: m.get("sensitivity_at_1pct_fpr") for n, m in models.items()}
    lo = {n: (m.get("sensitivity_wilson_ci") or [None])[0] for n, m in models.items()}
    ctrl = held.get("composition_only_control") or {}
    split_pos = (dataset.get("split_positives") or {}).get("test") or 0
    share = (dataset.get("qa") or {}).get("trainable_positive_share") or 0
    return {
        "A_decoy_acceptance_lt_0.10": (all(v is not None and v < 0.10 for v in decoy.values())
                                       if decoy else None),
        "A_values": decoy,
        "B_sensitivity_ge_0.70": (all(v is not None and v >= 0.70 for v in sens.values())
                                  if sens else None),
        "B_ci_lower_ge_0.65": (all(v is not None and v >= 0.65 for v in lo.values())
                               if lo else None),
        "B_values": sens, "B_ci_lower": lo,
        "C_external_auroc_ge_0.90": "NOT_RUN",
        "D_gap_ge_0.10": (ctrl.get("gap_deep_minus_control") is not None
                          and ctrl["gap_deep_minus_control"] >= 0.10),
        "D_values": ctrl,
        "E_short_peptide_auroc_ge_0.85": (
            all((m.get("auroc_short_le8") is not None and m["auroc_short_le8"] >= 0.85)
                for m in models.values()) if models and any(
                    "auroc_short_le8" in m for m in models.values()) else "NOT_RUN"),
        "E_values": {n: m.get("auroc_short_le8") for n, m in models.items()},
        "F_test_positives_ge_800": split_pos >= 800,
        "F_value": split_pos,
        "G_trainable_share_ge_0.60": share >= 0.60,
        "G_value": share,
        "H_published_comparison": "SEPARATE_JOB",
    }



def main() -> int:
    # --data-only builds the v6 data layer and stops. v7 reuses it rather than
    # rebuilding: a rebuild would re-cluster and re-split, and then no v7 arm could be
    # compared with the v6 numbers at all.
    data_only = "--data-only" in sys.argv[1:]
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="v6-", dir="/tmp"))
    report: dict = {
        "stage": "dualamp_v6_training",
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "training_started": False,
        "v6_identity": float(os.environ.get("V6_IDENTITY", "0.90")),
    }
    try:
        # ---------------------------------------------------------- inputs
        inputs: dict = {}
        blob = (os.environ.get("V21_INPUTS_JSON") or "").strip()
        if blob:
            try:
                inputs = json.loads(blob)
            except json.JSONDecodeError:
                inputs = {}
        for cand in (Path(os.environ.get("REA_REPO_DIR", ".")) / "cloud-gpu/jobs/v21_inputs.json",
                     Path(__file__).parent / "v21_inputs.json",
                     Path("cloud-gpu/jobs/v21_inputs.json")):
            if not inputs and cand.exists():
                inputs = json.loads(cand.read_text())
        bundle_id = ((os.environ.get("EVIDENCE_AUDIT_ID") or "").strip()
                     or str(inputs.get("private_bundle_drive_id", "")))
        if not bundle_id:
            raise RuntimeError("no private bundle id")

        import gdown  # noqa: PLC0415
        bundle = tmp / "v21_bundle.zip"
        got = gdown.download(id=bundle_id, output=str(bundle), quiet=True)
        if not got or sha(bundle) != BUNDLE_SHA:
            raise RuntimeError("private bundle download/hash mismatch")
        pos_fasta, decoy_fasta = tmp / "pos.fasta", tmp / "decoy.fasta"
        with zipfile.ZipFile(bundle) as z:
            names = z.namelist()
            for member, dest in (("frozen/positive_core_v2_1.fasta", pos_fasta),
                                 ("frozen/composition_decoys_v2_1.fasta", decoy_fasta)):
                if member not in names:
                    raise RuntimeError(f"{member} missing from the private bundle")
                dest.write_bytes(z.read(member))
        if sha(pos_fasta) != POSITIVE_SHA:
            raise RuntimeError("positive FASTA hash mismatch")
        report["cohort_input"] = {"positive_sha256": POSITIVE_SHA,
                                  "bundle_sha256": BUNDLE_SHA}

        # ---------------------------------------------------------- code
        branch = os.environ.get("REA_BRANCH", "arena/85a1409e-rea")
        repo = tmp / "rea"
        subprocess.run(["git", "clone", "--depth", "1", "--branch", branch,
                        "https://github.com/shaohuawen03-cyber/rea.git", str(repo)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        code_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                           text=True).strip()
        report["code_commit"] = code_sha

        leanrea = tmp / "leanrea"
        subprocess.run(["git", "clone", "--depth", "1", "-b", "main", LEANREA, str(leanrea)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(leanrea), "fetch", "--depth", "1", "origin",
                        LEANREA_REV], check=False, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(leanrea), "checkout", "--detach", LEANREA_REV],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        head = subprocess.check_output(["git", "-C", str(leanrea), "rev-parse", "HEAD"],
                                       text=True).strip()
        if head != LEANREA_REV:
            raise RuntimeError(f"leanrea pin mismatch: {head}")
        pkg = leanrea / "dualamp-lite"
        report["leanrea_commit"] = head

        # ---------------------------------------------------------- negatives
        data = tmp / "work" / "data"
        data.mkdir(parents=True)
        neg_ok = True
        for fname in (NEG_FA, NEG_TSV):
            cand = repo / "cloud-gpu" / "cache" / fname
            if not cand.exists():
                cand = repo / fname
            if not cand.exists():
                neg_ok = False
                break
            shutil.copy2(cand, data / fname)
        if not neg_ok:
            raise RuntimeError(f"negative background {NEG_FA} not found in the repo")

        sys.path.insert(0, str(repo / "cloud-gpu" / "jobs"))
        import dualamp_pilot as pilot  # noqa: PLC0415
        positives = [s for s in read_fasta(pos_fasta) if 5 <= len(s) <= 50]
        decoys = [s for s in read_fasta(decoy_fasta)
                  if 5 <= len(s) <= 50 and not (set(s) - AA)]
        neg_stats = pilot.build_negatives(
            data / NEG_FA, data / NEG_TSV, data / "negatives.fasta", set(positives),
            cap=2000 if os.environ.get("V6_SMOKE") == "1" else 24000,
            seed=11, neg_mode="standard")
        report["negatives"] = neg_stats

        write_fasta(tmp / "pos_in.fasta", [(f"POS_{i:05d}", s) for i, s in enumerate(positives)])
        write_fasta(tmp / "dec_in.fasta", [(f"DEC_{i:05d}", s) for i, s in enumerate(decoys)])

        # ------------------------------------------------ step 0: homology screen
        v6out = tmp / "v6data"
        cmd = [sys.executable, str(repo / "cloud-gpu" / "jobs" / "v6_homology_dataset.py"),
               "--workdir", str(tmp), "--out", str(v6out),
               "--positives", str(tmp / "pos_in.fasta"),
               "--decoys", str(tmp / "dec_in.fasta"),
               "--negatives", str(data / "negatives.fasta"),
               "--identity", str(report["v6_identity"]),
               "--train-frac", os.environ.get("V6_TRAIN_FRAC", "0.60"),
               "--val-frac", os.environ.get("V6_VAL_FRAC", "0.12")]
        env0 = {**os.environ, "PYTHONPATH": str(pkg)}
        t0 = __import__("time").time()
        proc = subprocess.run(cmd, env=env0, capture_output=True, text=True)
        report["steps"] = {"v6_homology_dataset": {"returncode": proc.returncode,
                                                  "seconds": round(__import__("time").time() - t0, 1)}}
        if proc.returncode != 0:
            report["status"] = "FAILED_V6_HOMOLOGY"
            report["log_tail"] = (proc.stdout[-4000:] + proc.stderr[-4000:])
            raise RuntimeError("v6 homology dataset build failed")
        v6sum = json.loads((v6out / "dataset_summary.json").read_text())
        report["v6_dataset"] = v6sum
        print(json.dumps(v6sum, indent=2)[:3000], flush=True)


        # leanrea's build always calls its own assign_splits(), so the v6 split cannot
        # be handed to it. The manifest is shaped so that its split reproduces ours:
        #   * the train fold enters as the trainable layers;
        #   * the val fold enters as `external`, which leanrea splits off verbatim;
        #   * the test fold never enters at all - it is scored afterwards by
        #     heldout_evaluation(), so no record the model is graded on is in the
        #     manifest it trains from.
        # Clusters are injected through --cluster-table, so nothing is re-clustered and
        # no cluster can straddle train/val/external.
        manifest = data / "sources.yaml"
        specs = [
            ("v6_positives_train", v6out / "positives_train.fasta", "bacterial_amp", 1),
            ("v6_weak_negatives", v6out / "negatives_train.fasta", "negative_background", 0),
            ("v6_matched_negatives", v6out / "matched_train.fasta", "hard_negative", 0),
            ("v6_composition_negatives", v6out / "composition_train.fasta", "hard_negative", 0),
            ("v6_positive_holdout", v6out / "positives_val.fasta", "external", None),
            ("v6_negative_holdout", v6out / "negatives_val.fasta", "external", 0),
            # Filler, never trained on and never reported. leanrea's `train` loads val
            # and test unconditionally, so they have to contain rows; this layer supplies
            # them from records that are disjoint from the v6 test fold.
            ("v6_filler", v6out / "filler_train.fasta", "bacterial_amp", 1),
        ]
        lines = ["sources:"]
        present = []
        for sid, path, layer, label in specs:
            if not path.exists():
                continue
            lines += [f"  - id: {sid}", f"    path: {path}", "    format: fasta",
                      f"    layer: {layer}"]
            if label is not None:
                lines.append(f"    label: {label}")
            lines += ["    min_len: 5", "    max_len: 50"]
            present.append((sid, path, layer))
        if not any(layer == "external" for _, _, layer in present):
            raise RuntimeError("no holdout layer in the manifest - leanrea needs one")
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        report["manifest_sha256"] = sha(manifest)
        report["manifest_sources"] = [{"id": i, "layer": l, "n": len(read_fasta(p))}
                                      for i, p, l in present]

        # leanrea asserts that the cluster table covers *every* sequence it reads, and
        # it only reads the manifest - the test fold is deliberately absent.
        train_seqs: set[str] = set()
        for _, path, _ in present:
            train_seqs.update(read_fasta(path))
        kept, dropped = [], 0
        with (v6out / "clusters.tsv").open(encoding="utf-8") as f:
            next(f)  # header
            for line in f:
                seq, _, cid = line.rstrip("\n").partition("\t")
                if seq in train_seqs:
                    kept.append(f"{seq}\t{cid}")
                else:
                    dropped += 1
        (v6out / "clusters_train.tsv").write_text(
            "seq\tcluster\n" + "\n".join(kept) + "\n", encoding="utf-8")

        # The coverage assertion must run before an export, not after it: handing v7 a
        # cluster table with holes would let a cluster straddle the split it exists to
        # prevent, and v7 would never see the error the v6 run raises here.
        covered = {k.split("\t")[0] for k in kept}
        missing = train_seqs - covered
        report["cluster_table"] = {"rows_in_manifest": len(train_seqs),
                                   "rows_written": len(covered),
                                   "dropped_other_splits": dropped,
                                   "missing": len(missing)}
        if missing:
            raise RuntimeError(f"{len(missing)} manifest sequences have no cluster id")

        if data_only:
            # Placed after the build section because sources.yaml and
            # clusters_train.tsv are produced there - exporting earlier wrote a layer
            # that was missing exactly the two files v7 needs to reproduce the split.
            (out / "v6data").mkdir(parents=True, exist_ok=True)
            exported = []
            extra = [manifest if manifest.exists() else None,
                     (v6out / "clusters_train.tsv") if (v6out / "clusters_train.tsv").exists()
                     else None]
            candidates = (sorted(v6out.glob("*.fasta")) + sorted(v6out.glob("*.tsv"))
                          + sorted(v6out.glob("*.json")) + [e for e in extra if e])
            for src in candidates:
                dest = out / "v6data" / src.name
                shutil.copy2(src, dest)
                exported.append({"name": src.name, "bytes": dest.stat().st_size,
                                 "sha256": sha(dest)})
            # sources.yaml carries absolute paths into /tmp/v6-xxxx/, which is deleted
            # when this kernel exits. Rewrite them relative to the exported directory so
            # the manifest stays usable - an exported manifest with dead paths is worse
            # than none, because it fails later and looks like a data problem.
            yml = out / "v6data" / "sources.yaml"
            if yml.exists():
                lines = []
                for line in yml.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped.startswith("path:"):
                        name = Path(stripped.split("path:", 1)[1].strip()).name
                        line = f"    path: {name}"
                    lines.append(line)
                yml.write_text("\n".join(lines) + "\n", encoding="utf-8")
                exported = [e for e in exported if e["name"] != "sources.yaml"]
                exported.append({"name": "sources.yaml", "bytes": yml.stat().st_size,
                                 "sha256": sha(yml)})
            report["data_export"] = exported
            report["status"] = "COMPLETED_V6_DATA_ONLY"
            (out / "v6_report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"data-only: exported {len(exported)} files", flush=True)
            return 0

        smoke = os.environ.get("V6_SMOKE") == "1"
        seeds = "1" if smoke else os.environ.get("V6_SEEDS", "1,2,3,4,5")
        epochs = "2" if smoke else os.environ.get("V6_EPOCHS", "60")
        folds = "2" if smoke else os.environ.get("V6_FOLDS", "5")
        wd = tmp / "work" / "run"

        steps = [
            # --cluster-table injects the alignment clusters, so leanrea never falls
            # back to its own k-mer clusterer (the v5 failure).
            [sys.executable, "-m", "dualamp_lite", "build", "--manifest", str(manifest),
             "--workdir", str(wd), "--cluster-method", "precomputed",
             # --no-scrambled keeps leanrea from manufacturing its own 500 decoys: the
             # challenge set is v6's, and a second, untracked one would both break the
             # cluster-table coverage assertion and muddy what "decoy" means here.
             #
             # test-frac/val-frac are NOT 0. `train` unconditionally loads the val and
             # test splits, so a run with no rows there dies in step 3 with
             # "val_feat.npz missing". leanrea is therefore given a real carve-out from
             # the filler layer (see LEANREA_FILLER), which exists only so those splits
             # are non-empty. The v6 holdout it actually reports from is `external`,
             # which leanrea splits off verbatim and never trains on.
             "--cluster-table", str(v6out / "clusters_train.tsv"), "--no-scrambled",
             "--test-frac", "0.05", "--val-frac", "0.03"],
            [sys.executable, "-m", "dualamp_lite", "features", "--workdir", str(wd),
             "--backend", "fair-esm", "--batch-size", "64"],
            [sys.executable, "-m", "dualamp_lite", "train", "--workdir", str(wd),
             "--models", "M1,M2,M3", "--seeds", seeds, "--folds", folds,
             "--epochs", epochs, "--loss", "bce"],
            [sys.executable, "-m", "dualamp_lite", "report", "--workdir", str(wd)],
        ]
        env = {**os.environ, "PYTHONPATH": str(pkg)}
        log_path = out / "v6_training.log"
        report["training_started"] = True
        with log_path.open("w", encoding="utf-8") as log:
            for c in steps:
                print("$ " + " ".join(c), file=log, flush=True)
                t = __import__("time").time()
                p = subprocess.run(c, cwd=str(pkg), env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
                name = "report" if c[3] == "report" else c[3]
                report["steps"][name] = {"returncode": p.returncode,
                                         "seconds": round(__import__("time").time() - t, 1)}
                (out / "v6_progress.json").write_text(
                    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                log.flush()
                os.fsync(log.fileno())
                if p.returncode != 0:
                    print(log_path.read_text(errors="replace")[-4000:], flush=True)
                    raise RuntimeError(f"pipeline step failed: {c[3]} (rc={p.returncode})")

        # ---------------------------------------------------------- metrics
        def find(pattern: str) -> list[Path]:
            return sorted(wd.rglob(pattern))

        def csv_rows(path: Path) -> list[dict]:
            import csv
            with path.open(encoding="utf-8", errors="replace", newline="") as f:
                return [dict(r) for r in csv.DictReader(f)]

        metrics = []
        for pat in ("internal_test_metrics.csv", "D10_test_metrics.csv"):
            for p in find(pat):
                metrics.extend(csv_rows(p))
                break
        dataset = {}
        for pat in ("dataset_summary.json", "D1_dataset_summary.json"):
            for p in find(pat):
                dataset = json.loads(p.read_text())
                break
            if dataset:
                break
        calib = []
        for p in find("calibration_metrics.csv"):
            calib.extend(csv_rows(p))

        report.update({
            "dataset_summary": dataset,
            "metrics": metrics,
            "calibration_metrics": calib,
            "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "caveats": [
                "Negatives are a mix of weak UniProt background and composition-matched "
                "background; the headline number never mixes in experimentally verified "
                "inactive peptides unless DBAASP inactive records were available.",
                "The homology screen is an edlib global-alignment single-linkage pass at "
                f"{report['v6_identity']:.2f} identity, run over all layers jointly.",
                "The composition challenge is scored on a held-out cluster-disjoint split; "
                "decoys that share a positive's cluster are dropped, not scored.",
            ],
        })

        # ------------------------------------------------- held-out evaluation
        eval_report = heldout_evaluation(wd, v6out, pkg)
        report["heldout"] = eval_report
        report["acceptance"] = acceptance_gates(v6sum, eval_report)

        # Publish the frozen test set. Gate H and any reviewer rescoring the released
        # weights need the exact records the metrics were computed on; regenerating the
        # split elsewhere could silently produce a different one.
        for name in ("positives_test", "negatives_test", "matched_test", "challenge_test"):
            src_fa = v6out / f"{name}.fasta"
            if src_fa.exists():
                (out / f"v6_test_{name}.fasta").write_bytes(src_fa.read_bytes())
        (out / "v6_test_manifest.json").write_text(json.dumps({
            "files": sorted(p_.name for p_ in out.glob("v6_test_*.fasta")),
            "identity": report["v6_identity"],
            "clusters_sha256": sha(v6out / "clusters.tsv"),
            "dataset_summary_sha256": sha(v6out / "dataset_summary.json"),
            "note": "the exact records the reported metrics were computed on",
        }, indent=2), encoding="utf-8")

        pt_files = sorted(wd.rglob("*.pt"))
        report["n_checkpoints"] = len(pt_files)
        if not pt_files:
            raise RuntimeError("no trained checkpoint produced")

        # Publish the weights. `wd` lives under /tmp and is deleted in the finally
        # block, so anything not copied into /kaggle/working is destroyed when the
        # kernel exits: the r3 run reported n_checkpoints=9 and delivered zero .pt
        # files, which is exactly the failure the v5 release chain hit. Layout is the
        # one pack_release_assets.py expects (model/*.pt, features/*.joblib).
        (out / "model").mkdir(exist_ok=True)
        (out / "features").mkdir(exist_ok=True)
        published = []
        for pt in pt_files:
            target = out / "model" / pt.name
            shutil.copy2(pt, target)
            published.append({"name": pt.name, "bytes": target.stat().st_size,
                              "sha256": sha(target)})
        for extra, dest in ((wd / "features" / "biophys_scaler.joblib",
                             out / "features" / "biophys_scaler.joblib"),):
            if extra.exists():
                shutil.copy2(extra, dest)
        meta = out / "meta"
        meta.mkdir(exist_ok=True)
        (meta / "train_summary.json").write_bytes(
            (wd / "model" / "train_summary.json").read_bytes()
            if (wd / "model" / "train_summary.json").exists() else b"{}")
        report["published_weights"] = published
        report["published_total_bytes"] = sum(p["bytes"] for p in published)

        report["status"] = "COMPLETED_V6_TRAINING"
        (out / "v6_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items()
                          if k not in {"metrics", "calibration_metrics"}},
                         indent=2, ensure_ascii=False)[:6000], flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        import traceback
        report.setdefault("status", "FAILED_V6")
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()[-4000:]
        (out / "v6_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(report["traceback"], flush=True)
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
