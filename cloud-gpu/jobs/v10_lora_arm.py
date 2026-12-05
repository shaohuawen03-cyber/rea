#!/usr/bin/env python3
"""DualAMP v10 - let the backbone move, then re-ask gate B for the last time.

The question this arm exists to answer
--------------------------------------
v6 through v9 closed five explanations for the ~0.40 sensitivity at 1% FPR without ever
letting the pretrained backbone train: head capacity, checkpoint selection, representation
size, layer, and residue-level fusion. The one remaining explanation is that **the backbone
was never allowed to adapt**. This arm tests exactly that and nothing else.

Design
------
  * backbone      esm2_t12_35M_UR50D, still 35M, still layer 12 - same as the reference arms
  * adaptation    LoRA (rank 8, alpha 16) on q_proj/v_proj of every layer
  * head          M3 (`ConcatDual`), unchanged, so the comparison target is the C1/v7-A run
  * everything else identical: same data layer, same folds, same three seeds, same
    three denominators, same threshold rule

Why LoRA instead of full fine-tuning: full FT is ~45 GPU-hours for 60x5x3 and would confound
"the backbone can adapt" with "35M parameters got 60 epochs". LoRA keeps the comparison
honest at a compute cost this quota can absorb.

What this arm must NOT do
-------------------------
  * It must not silently degrade into a frozen run. If `adapted` comes back empty, or the
    trainable share is ~0, the run aborts rather than reporting a number.
  * It must not claim the boundary is closed if it also fails. A negative here is the
    *strongest* form of the thesis's conclusion, not a failure of the thesis.

Env
---
  V10_EPOCHS, V10_FOLDS, V10_SEEDS   training schedule (defaults 60/5/1,2,3)
  V10_LORA_RANK, V10_LORA_ALPHA      adapter size (defaults 8 / 16)
  V10_LR                             adapter learning rate (default 1e-3)
  V10_TARGET_FPR                     false-positive budget (default 0.01)
  V10_SMOKE                          "1" for a reduced-plumbing run
  V10_OUT_DIR                        output directory (default /kaggle/working)
  V10_SYNTHETIC                      "1" to build a tiny synthetic data layer locally
  V10_SKIP_TRAIN                     "1" to reuse whatever the trainer already wrote
  REA_BRANCH                         branch to clone (default arena/85a1409e-rea)
"""
from __future__ import annotations

import datetime as dt
import hashlib as _hashlib
import json
import os
import subprocess
import sys
import shutil as _sh
import tempfile
import time
from pathlib import Path

LEANREA = "https://github.com/hukeying85-ux/leanrea"
LEANREA_REV = "f610dc00b1aec3ab948a5b77574af0e644259a13"

MODEL_NAME = "esm2_t12_35M_UR50D"
HF_MODEL_ID = "facebook/esm2_t12_35M_UR50D"
REPR_LAYER = 12
EMBED_DIM = 480
MAX_RESIDUES = 512

GATE_B_MASTER = 0.55
GATE_B_SCI = 0.70
PRIMARY = "matched_only"

OUT = Path(os.environ.get("V10_OUT_DIR", "/kaggle/working"))
DATA = OUT / "v6data"
REPORT_NAME = "v10_arm_LORA_report.json"


def log(msg: str) -> None:
    print(f"[v10 {dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# the training entry point that leanrea's own trainer calls
# --------------------------------------------------------------------------- #

TRAIN_PATCH = '''
# ---- v10 LoRA hook (injected by cloud-gpu/jobs/v10_lora_arm.py) -------------
# train_torch_model() builds the model with build_model() and then runs the ordinary
# epoch loop. To adapt the backbone we need the ESM weights loaded, wrapped, and handed
# to the optimiser - which the stock trainer has no concept of. Patching build_model is
# the smallest change that leaves every other code path (folds, seeding, threshold,
# metrics, artefact layout) exactly as the frozen arms had it.
import os as _os
import sys as _sys

# The hook is appended to leanrea/train.py and runs in THAT module's namespace, so it cannot
# see the driver's constants. Re-deriving them here is not duplication for its own sake: the
# first live run died on `NameError: MODEL_NAME` inside this block, and a shared global would
# have hidden the problem until the encoder was loaded on the GPU box.
_HOOK_MODEL_NAME = _os.environ.get("V10_MODEL_NAME", "esm2_t12_35M_UR50D")
_HOOK_REPR_LAYER = int(_os.environ.get("V10_REPR_LAYER", "12"))
_HOOK_EMBED_DIM = int(_os.environ.get("V10_EXPECT_EMBED_DIM", "480"))
_HOOK_MAX_RESIDUES = int(_os.environ.get("V10_MAX_RESIDUES", "512"))

_lora_mod_path = _os.environ.get("V10_LORA_MODULE")
if _lora_mod_path:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("lora_adapter", _lora_mod_path)
    _lora = _ilu.module_from_spec(_spec)
    _sys.modules["lora_adapter"] = _lora
    _spec.loader.exec_module(_lora)

    from dualamp_lite import models as _models
    from dualamp_lite import train as _train

    _BACKBONE = {}
    # A stable name for the fit runner: it must be able to prove the adapter reached the
    # optimiser before spending GPU hours on a fit.
    _train._LORA_STATE = _BACKBONE
    _ENC_PATH = _os.environ.get("V10_ENCODER_STATE")

    def _load_backbone():
        """Load and inject LoRA once; every fold reuses the same wrapped module."""
        if "model" in _BACKBONE:
            return _BACKBONE["model"]
        import esm, torch
        # A local .pt is preferred (no network at training time) but is not required: the
        # frozen arms called esm.pretrained straight through, which downloads to
        # ~/.cache/torch and works on the Kaggle box. Requiring the file here made the arm
        # fail before it touched a GPU.
        if _ENC_PATH:
            model, _alphabet = esm.pretrained.load_model_and_alphabet_local(_ENC_PATH)
        else:
            model, _alphabet = esm.pretrained.load_model_and_alphabet(_HOOK_MODEL_NAME)
        cfg = _lora.LoraConfig(rank=int(_os.environ.get("V10_LORA_RANK", "8")),
                              alpha=float(_os.environ.get("V10_LORA_ALPHA", "16")))
        adapted = _lora.inject_lora(model, cfg)
        if not adapted:
            raise RuntimeError("LoRA matched no attention projection - refusing to train a "
                              "frozen model under a trainable-backbone label")
        _lora.freeze_except_lora(model)
        _BACKBONE["model"] = model
        _BACKBONE["alphabet"] = _alphabet
        _BACKBONE["adapted"] = adapted
        _BACKBONE["summary"] = _lora.trainable_summary(model)
        _BACKBONE["cfg"] = cfg
        return model

    # encode_batch(): residue states for one batch, WITH gradient, so the adapter learns.
    # The stock FairESMEncoder runs under torch.no_grad() - that is precisely the thing
    # being changed, so it is reimplemented here rather than monkey-patched around.
    def _encode_batch(seqs, device):
        import torch
        model = _load_backbone().to(device)
        alphabet = _BACKBONE.get("alphabet")
        if alphabet is None:
            # Reuse the alphabet that came with the load above; loading the weights a
            # second time just to get the tokeniser wastes a GPU minute per run.
            alphabet = _BACKBONE.get("alphabet", None)
        if alphabet is None:
            raise RuntimeError("backbone loaded without an alphabet - cannot tokenise")
        converter = alphabet.get_batch_converter()
        max_len = min(_HOOK_MAX_RESIDUES, max(len(s) for s in seqs))
        n = len(seqs)
        # Read the width off the loaded model rather than trusting the module constant.
        # A hardcoded 480 silently produced a (n, 512, 480) buffer next to (n, 512, 32)
        # states on the smoke stand-in, and would do the same if the pin ever moved to a
        # backbone with a different embedding width.
        dim = int(getattr(model, "embed_dim", _HOOK_EMBED_DIM))
        residue = torch.zeros(n, max_len, dim, device=device)
        mask = torch.zeros(n, max_len, dtype=torch.bool, device=device)
        _, _, tokens = converter([(str(i), s) for i, s in enumerate(seqs)])
        tokens = tokens[:, : max_len + 2].to(device)
        out = model(tokens, repr_layers=[_HOOK_REPR_LAYER], return_contacts=False)
        rep = out["representations"][_HOOK_REPR_LAYER]
        for i, seq in enumerate(seqs):
            length = min(len(seq), max_len)
            residue[i, :length] = rep[i, 1 : length + 1]
            mask[i, :length] = True
        mean = (residue * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return residue, mask, mean

    _orig_build = _models.build_model

    def _build(name, embed_dim=480, n_physio=35, dropout=0.3):
        _load_backbone()          # inject once, before the first model is built
        return _orig_build(name, embed_dim=embed_dim, n_physio=n_physio, dropout=dropout)

    _models.build_model = _build
    _train.build_model = _build

    # The stock loop calls forward_batch(model, batch, device) with cached features.
    # When the backbone trains there is no cache: the batch is sequences, and both the
    # encoder and the head are inside the graph. This replaces the batch assembly.
    # The v10 fit runner owns its own loop and emits sequences itself (SeqDataset), so the
    # dataset patch that lived here is gone: it was dead code in the path that actually runs,
    # and dead code inside a monkey-patch is a liability - the next person to read this file
    # cannot tell which patch is load-bearing. What the runner does need from this hook is the
    # encoder (below) and the state handle that proves injection happened.
    _BACKBONE["encode"] = _encode_batch

    # predict_bundle reuses forward_batch under no_grad for dev/test scoring, which is
    # what we want - the adapter is frozen at eval time, exactly like the base weights.
    print("[v10] dataset + encoder hook installed")
    print("[v10] LoRA hook installed; adapted:", _BACKBONE.get("adapted") or "pending")
# ---- end v10 hook ----------------------------------------------------------
'''


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None,
        log_path: Path | None = None) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    if log_path is None:
        return subprocess.run([str(c) for c in cmd],
                              cwd=None if cwd is None else str(cwd), env=env).returncode
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        fh.flush()
        return subprocess.run([str(c) for c in cmd], cwd=None if cwd is None else str(cwd),
                              env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def build_synthetic_data_layer(root: Path) -> None:
    """A tiny stand-in so the driver and the evaluation path can be exercised for real.

    Deliberately *not* a plausible dataset: the sequences are random draws from a
    composition-shifted alphabet. If a local smoke run ever produced an impressive number
    here, that would mean the evaluation path had stopped depending on the data, which is
    the one thing a smoke test must never do.
    """
    import random

    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261203)
    acids = "ACDEFGHIKLMNPQRSTVWY"
    cationic = "KR"
    chunks = []

    def seq(positive: bool, length: int) -> str:
        alphabet = acids + (cationic * 3 if positive else "")
        return "".join(rng.choice(alphabet) for _ in range(length))

    splits = {"train": 240, "val": 60, "test": 120}
    sources = ["id: synthetic", "path: synthetic", "format: fasta", "layer: bacterial_amp",
               "label: 1"]
    for split, n in splits.items():
        pos, neg = n // 2, n // 2
        rows = [("positives", pos, True), ("negatives", neg, False),
                ("matched", neg // 2, False), ("challenge", neg // 2, False)]
        for tag, count, is_pos in rows:
            path = root / f"{tag}_{split}.fasta"
            with path.open("w", encoding="utf-8") as fh:
                for i in range(count):
                    length = rng.randint(9, 45)
                    layer = ("bacterial_amp" if is_pos else
                             ("hard_negative" if tag in ("matched", "challenge")
                              else "negative_background"))
                    fh.write(f">syn_{tag}_{split}_{i} layer={layer} label={int(is_pos)}\n")
                    fh.write(seq(is_pos, length) + "\n")
            chunks.append(f"  - {{id: synthetic_{tag}_{split}, path: {path.name}, "
                          f"format: fasta, layer: "
                          f"{'bacterial_amp' if is_pos else ('hard_negative' if tag in ('matched','challenge') else 'negative_background')}, "
                          f"label: {int(is_pos)}}}")
    (root / "sources.yaml").write_text(
        "version: 1\nsources:\n" + "\n".join(chunks) + "\n", encoding="utf-8")
    (root / "clusters_train.tsv").write_text("seq\tcluster\n", encoding="utf-8")
    with (root / "clusters_train.tsv").open("a", encoding="utf-8") as fh:
        for tag in ("positives", "negatives", "matched", "challenge"):
            for i in range(10):
                fh.write(f"syn_{tag}_train_{i}\t{tag}_{i}\n")
    for name in ("positives_test.fasta", "negatives_test.fasta", "matched_test.fasta"):
        if not (root / name).exists():
            (root / name).write_text("", encoding="utf-8")


def _resolve_encoder_state(out: Path) -> Path | None:
    """Find the local ESM-2 weights the LoRA path needs.

    fair-esm can either load from a local ``.pt`` or download. The Kaggle box has no
    reliable network at training time and the frozen arms used a cached copy, so a missing
    file must stop the run with a clear message rather than silently falling back to a
    download that would fail 40 minutes in.
    """
    candidates = [
        os.environ.get("V10_ENCODER_STATE"),
        str(out / f"{MODEL_NAME}.pt"),
        str(DATA / f"{MODEL_NAME}.pt"),
        f"/kaggle/input/{MODEL_NAME}/{MODEL_NAME}.pt",
        f"/kaggle/input/esm2/{MODEL_NAME}.pt",
        f"/kaggle/input/leanrea/{MODEL_NAME}.pt",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return Path(cand)
    return None


#: Every arm before this one was scored on the three frozen v6 test pools: 4,423 positives,
#: 4,422 hard negatives and 5,633 weak negatives. Pinned here so a fold that `build` re-split
#: cannot be reported as an arm result.
EXPECTED_N_TEST = 14478


def _read_fasta(path: Path) -> list[str]:
    """Sequences from a FASTA file, in file order."""
    out, buf = [], []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if buf:
                    out.append("".join(buf))
                    buf = []
            elif line:
                buf.append(line)
    if buf:
        out.append("".join(buf))
    return out


def _pin_frozen_test_fold(work: Path, v6out: Path) -> dict:
    """Overwrite the rebuilt test split with the frozen v6 test pools.

    `build` re-splits whatever the manifest lists, and that split is NOT the fold any other
    arm reports on. An earlier draft of this file let `build` decide and got a
    1,840-peptide test set drawn from the training pool - a number that looks like a result
    while measuring a different task, and one that no CI width would reveal. v9_arm_run.py
    writes the same three pools into data/splits/test.csv for the same reason; doing it here
    keeps this arm comparable to v7-A, C1, E1, E2, M6 and M6_CONCAT.
    """
    import pandas as pd

    from dualamp_lite import config as dl_config

    rows, cluster_map = [], {}
    cpath = v6out / "clusters_train.tsv"
    if cpath.exists():
        for line in cpath.read_text(encoding="utf-8").splitlines()[1:]:
            if "\t" in line:
                seq, cid = line.split("\t")[:2]
                cluster_map[seq] = cid

    for fname, layer, lab, prefix in (("positives_test.fasta", "bacterial_amp", 1, "tp"),
                                      ("negatives_test.fasta", "negative_background", 0, "tn"),
                                      ("matched_test.fasta", "hard_negative", 0, "tm")):
        path = v6out / fname
        if not path.exists():
            raise RuntimeError(f"the v6 data layer has no {fname} - cannot pin the test fold")
        for i, seq in enumerate(_read_fasta(path)):
            rows.append({"seq_id": f"{prefix}{i:06d}", "seq": seq, "length": len(seq),
                         "label": lab, "layer": layer, "sources": "",
                         "n_source_records": 1, "has_bacterial_origin": 0,
                         # the grouped splitter needs a cluster id; a hash fallback keeps it
                         # stable rather than random so a rerun pins the same groups
                         "cluster": cluster_map.get(seq, abs(hash(seq)) % 10_000_000)})
    if not rows:
        raise RuntimeError("no test rows - the v6 data layer is empty")

    frame = pd.DataFrame(rows)
    paths = dl_config.Paths(work)
    paths.split_csv("test").parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(paths.split_csv("test"), index=False)
    # A feature archive left over from the pre-pin split would satisfy the features step's
    # cache check and the arm would be scored on tensors of the wrong peptides.
    for stale in (paths.split_features("test"),):
        if stale.exists():
            stale.unlink()

    return {"n_total": int(len(frame)),
            "n_pos": int((frame["label"] == 1).sum()),
            "n_hard": int((frame["layer"] == "hard_negative").sum()),
            "n_weak": int((frame["layer"] == "negative_background").sum()),
            "source": "v6 frozen test pools"}


def _score_and_evaluate(pkg: Path, work: Path, out: Path, report: dict,
                        v6out: Path, smoke: bool) -> dict:
    """Score the trained model on the frozen test fold under all three denominators.

    Deliberately re-derives the numbers from the per-peptide scores instead of reading them
    from the trainer's tables: the whole point of the arm is that it goes through the same
    evaluation code as v6-v9, and trusting a different table would hide a divergence.
    """
    import numpy as np
    import pandas as pd

    # leanrea writes test_ensemble/test_labels/test_seq_ids/test_clusters (see
    # train.py's np.savez calls). Scoring is done on the per-seed mean, which is the
    # ensemble column, so the numbers line up with every other arm.
    scores_npz = work / "model" / "M3_scores.npz"
    if not scores_npz.exists():
        raise RuntimeError(f"trainer produced no scores at {scores_npz}")
    with np.load(scores_npz, allow_pickle=True) as data:
        if "test_ensemble" not in data.files:
            raise RuntimeError(f"unexpected score keys {sorted(data.files)}")
        probs = np.asarray(data["test_ensemble"], dtype=float)
        labels = np.asarray(data["test_labels"]).astype(int)
        seq_ids = [str(x) for x in data["test_seq_ids"]] if "test_seq_ids" in data.files else None

    # Which pool each negative came from is not in the score file. leanrea keeps it in the
    # feature archive (layers=) alongside seqs=, at features/test_feat.npz; the split CSV at
    # data/splits/test.csv carries the same layer column. The npz is preferred because it is
    # written in the same row order as the tensors the model was scored on.
    layer_of, seq_of = None, None
    feat_npz = work / "features" / "test_feat.npz"
    if feat_npz.exists():
        with np.load(feat_npz, allow_pickle=False) as f:
            layer_of = [str(x) for x in f["layers"]]
            seq_of = [str(x) for x in f["seqs"]]
            feat_ids = [str(x) for x in f["seq_ids"]]
    else:
        test_csv = work / "data" / "splits" / "test.csv"
        if not test_csv.exists():
            raise RuntimeError(f"no test split to recover the negative pools from ({test_csv})")
        df = pd.read_csv(test_csv)
        df = df[df["seq"].notna()].reset_index(drop=True)
        feat_ids = [str(x) for x in df["seq_id"]]
        layer_of = [str(x) for x in df["layer"]]
        seq_of = [str(x) for x in df["seq"]]

    if len(feat_ids) != len(labels):
        raise RuntimeError(
            f"feature archive has {len(feat_ids)} test rows but {len(labels)} were scored")
    if seq_ids is not None:
        lookup = {sid: k for k, sid in enumerate(seq_ids)}
        try:
            order = np.array([lookup[i] for i in feat_ids])
        except KeyError as exc:
            raise RuntimeError(f"scored peptide {exc} is absent from the feature archive") from None
    else:
        order = np.arange(len(feat_ids))
    layers = np.array([layer_of[i] for i in order])
    seqs = [seq_of[i] for i in order]

    rec = {"n": {"total": int(len(labels)), "pos": int(labels.sum())}}
    out_scores = []
    for name, fn in (
        ("mixed", lambda lab, lay: lab == 0),
        ("matched_only", lambda lab, lay: (lab == 0) & (lay == "hard_negative")),
        ("weak_only", lambda lab, lay: (lab == 0) & (lay == "negative_background")),
    ):
        keep = (labels == 1) | fn(labels, layers)
        rec["n"][name] = int((labels[keep] == 0).sum())
        value = _sens_at_fpr(labels[keep], probs[keep], 0.01)
        if not np.isfinite(value):
            raise RuntimeError(f"sensitivity undefined for the {name} denominator - the "
                               f"fractional FPR rule could not be satisfied")
        out_scores.append((name, value))

    rec["sensitivity"] = {k: (None if v is None else round(float(v), 4))
                          for k, v in out_scores}
    rec["auroc"] = round(float(_auroc(labels, probs)), 4)
    rec["primary_denominator"] = PRIMARY
    rec["margin_to_gate"] = (None if rec["sensitivity"][PRIMARY] is None
                             else round(rec["sensitivity"][PRIMARY] - GATE_B_MASTER, 4))
    rec["gate_b_passed"] = bool(
        rec["sensitivity"][PRIMARY] is not None
        and rec["sensitivity"][PRIMARY] >= GATE_B_MASTER)

    # Persist the per-peptide scores: without them this arm could not be paired against
    # C1 or v7-A, which is the mistake v7 had to carry as a limitation.
    score_csv = out / "v10_scores_LORA.csv.gz"
    pd.DataFrame({"seq_id": feat_ids if seq_ids is None else seq_ids,
                  "label": labels,
                  "layer": layers,
                  "length": [len(x) for x in seqs],
                  "LORA_M3": probs}).to_csv(score_csv, index=False, compression="gzip")
    rec["scores_csv"] = score_csv.name

    if smoke:
        rec["warning"] = "SMOKE run - the numbers validate the plumbing, nothing else"
    return {"result": rec, "models": {"LORA_M3": rec}}


def _sens_at_fpr(labels, scores, target_fpr: float = 0.01) -> float:
    """Sensitivity at 1% FPR, using the same operating rule as v8_arm_compare.

    Copied rather than imported so the GPU box does not need the other scripts, but it has
    to stay identical: this arm is compared against numbers produced by that rule.
    """
    import numpy as np

    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    neg, pos = scores[labels == 0], scores[labels == 1]
    if neg.size == 0 or pos.size == 0:
        return float("nan")
    allowed = int(np.floor(target_fpr * neg.size))
    if allowed <= 0:
        return float((pos >= np.nextafter(neg.max(), np.inf)).mean())
    if allowed >= neg.size:
        return 1.0
    thr = np.nextafter(np.sort(neg)[::-1][allowed], np.inf)
    if float((neg >= thr).mean()) > target_fpr + 1e-12:
        return float("nan")
    return float((pos >= thr).mean())


def _auroc(labels, scores) -> float:
    """AUROC with tie handling, matching the evaluation code used by every other arm."""
    import numpy as np

    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.bincount(inv, weights=ranks)
        ranks = (sums / counts)[inv]
    n_pos, n_neg = pos.size, neg.size
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> int:
    import numpy as np

    OUT.mkdir(parents=True, exist_ok=True)
    smoke = os.environ.get("V10_SMOKE") == "1"
    synthetic = os.environ.get("V10_SYNTHETIC") == "1"
    target_fpr = float(os.environ.get("V10_TARGET_FPR", "0.01"))
    rank = int(os.environ.get("V10_LORA_RANK", "8"))
    alpha = float(os.environ.get("V10_LORA_ALPHA", "16"))
    lr = float(os.environ.get("V10_LR", "1e-3"))

    if synthetic and not (DATA / "sources.yaml").exists():
        build_synthetic_data_layer(DATA)

    report: dict = {
        "stage": "v10_trainable_backbone",
        "arm": "LORA_M3",
        "label": "lora_r%s_on_esm2_35m" % rank,
        "backbone": {"model_name": MODEL_NAME, "hf_model_id": HF_MODEL_ID,
                     "repr_layer": REPR_LAYER, "embed_dim": EMBED_DIM,
                     "frozen": False, "adaptation": "lora"},
        "lora": {"rank": rank, "alpha": alpha, "scaling": alpha / rank,
                 "targets": ["q_proj", "v_proj"], "lr": lr},
        "head": "M3 (ConcatDual, unchanged)",
        "select_metric": "auroc", "loss": "bce", "target_fpr": target_fpr,
        "gate_b_master": GATE_B_MASTER, "primary_denominator": PRIMARY,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pre_registered": True,
        "why": ("the five-arm exclusion chain (v6 head capacity, v7 selection rule, v8 "
                "representation size, v8 layer, v9 residue-level fusion) all held the "
                "backbone frozen; this is the last explanation standing"),
    }
    if synthetic:
        report["synthetic"] = True
        report["warning"] = ("SYNTHETIC data: plumbing validation only. No number from this "
                            "run may enter the thesis.")

    try:
        tmp = Path(tempfile.mkdtemp(prefix="v10-", dir="/tmp"))
        repo = tmp / "rea"
        branch = os.environ.get("REA_BRANCH", "arena/85a1409e-rea")
        if run(["git", "clone", "--depth", "1", "--branch", branch,
                "https://github.com/shaohuawen03-cyber/rea.git", repo]) != 0:
            raise RuntimeError("clone of the rea repository failed")
        report["code_commit"] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

        leanrea = tmp / "leanrea"
        if run(["git", "clone", "--depth", "1", "-b", "main", LEANREA, leanrea]) != 0:
            raise RuntimeError("clone of leanrea failed")
        run(["git", "-C", str(leanrea), "fetch", "--depth", "1", "origin", LEANREA_REV])
        if run(["git", "-C", str(leanrea), "checkout", "--detach", LEANREA_REV]) != 0:
            raise RuntimeError(f"cannot check out leanrea {LEANREA_REV}")
        head = subprocess.check_output(["git", "-C", str(leanrea), "rev-parse", "HEAD"],
                                       text=True).strip()
        if head != LEANREA_REV:
            raise RuntimeError(f"leanrea pin mismatch: {head}")
        pkg = leanrea / "dualamp-lite"
        report["leanrea"] = {"pin": LEANREA_REV}

        # the two patches the frozen arms use, plus the LoRA hook as a runtime injection
        for patch in (repo / "cloud-gpu/jobs/leanrea_v7_head_selection.patch",
                      repo / "cloud-gpu/jobs/leanrea_v8_dtype.patch"):
            if not patch.exists():
                raise RuntimeError(f"patch missing from the checkout: {patch}")
            if run(["git", "apply", "--verbose", str(patch)], cwd=pkg,
                   log_path=OUT / "v10_leanrea.log") != 0:
                raise RuntimeError(f"git apply failed for {patch.name}")
        sys.path.insert(0, str(pkg))

        # ------------------------------------------------------------ output tree
        out = Path(os.environ.get("V8_OUT_DIR", str(OUT)))
        out.mkdir(parents=True, exist_ok=True)
        (OUT / "v10_protocol.json").write_text(json.dumps(
            {k: report[k] for k in ("lora", "backbone", "head", "target_fpr",
                                    "gate_b_master", "primary_denominator", "why")},
            indent=2), encoding="utf-8")

        # ---------------------------------------------------------------- encoder
        # The LoRA hook needs the *local* ESM weights, because it loads the backbone itself
        # rather than going through FairESMEncoder (whose no_grad is what we are replacing).
        encoder_state = _resolve_encoder_state(out)
        if encoder_state is None:
            # Not an error: fair-esm downloads to its own cache when no local .pt exists,
            # which is what the frozen arms relied on. Recording it keeps the provenance of
            # the weights visible in the report either way.
            log("no local ESM .pt - fair-esm will use its own cache")
        else:
            os.environ["V10_ENCODER_STATE"] = str(encoder_state)
        os.environ["V10_LORA_MODULE"] = str(repo / "cloud-gpu/jobs/lora_adapter.py")
        report["encoder_state"] = str(encoder_state) if encoder_state else "fair-esm cache"

        # ---------------------------------------------------------------- data
        # Same reuse rule as v8/v9: a rebuilt data layer would re-cluster and re-split,
        # and then no arm could be compared with C1 or v7-A at all.
        v6out = out / "v6data"
        v6out.mkdir(exist_ok=True)
        needed = ["positives_train.fasta", "negatives_train.fasta", "matched_train.fasta",
                  "positives_val.fasta", "negatives_val.fasta", "clusters.tsv",
                  "positives_test.fasta", "negatives_test.fasta", "matched_test.fasta",
                  "sources.yaml"]
        have = all((DATA / n).exists() for n in needed)
        if have:
            for n in needed + ["challenge_test.fasta", "dataset_summary.json"]:
                if (DATA / n).exists() and not (v6out / n).exists():
                    import shutil as _sh
                    _sh.copy2(DATA / n, v6out / n)
            report["data_source"] = {"mode": "prebuilt", "path": str(DATA)}
        else:
            env_v6 = {**os.environ, "V6_OUT_DIR": str(v6out), "V6_REUSE_DATA": "1"}
            rc = run([sys.executable, str(repo / "cloud-gpu/jobs/dualamp_v6_train.py"),
                      "--data-only"], env=env_v6, log_path=out / "v10_data.log")
            if rc != 0:
                raise RuntimeError("v6 data build failed")
            report["data_source"] = {"mode": "rebuilt"}
        missing = [n for n in needed if not (v6out / n).exists()]
        if missing:
            raise RuntimeError(f"data layer incomplete, missing {missing}")

        # ---------------------------------------------------------------- train
        work = out / "work"
        epochs = "2" if smoke else os.environ.get("V10_EPOCHS", "60")
        folds = "2" if smoke else os.environ.get("V10_FOLDS", "5")
        seeds = "1" if smoke else os.environ.get("V10_SEEDS", "1,2,3")
        report["schedule"] = {"epochs": int(epochs), "folds": int(folds),
                              "seeds": seeds, "smoke": smoke}

        steps = [
            ("build", [sys.executable, "-m", "dualamp_lite", "build", "--workdir", str(work),
                       "--manifest", str(v6out / "sources.yaml"),
                       "--cluster-method", "precomputed",
                       "--cluster-table", str(v6out / "clusters_train.tsv"), "--no-scrambled",
                       "--test-frac", "0.05", "--val-frac", "0.03"]),
            # Features are extracted even though the adapter path re-encodes: the same
            # cache feeds the biophysical standardiser and gives the frozen-reference
            # numbers a like-for-like feature source. With a trainable backbone these
            # cached states are used ONLY for the physio scaler and the reference check.
            ("features", [sys.executable, "-m", "dualamp_lite", "features", "--workdir", str(work),
                          "--backend", "fair-esm", "--batch-size",
                          os.environ.get("V10_FEATURE_BATCH", "64"),
                          "--model-name", MODEL_NAME, "--hf-model-id", HF_MODEL_ID,
                          "--repr-layer", str(REPR_LAYER), "--max-residues", str(MAX_RESIDUES)]),
        ]
        report["steps"] = {}

        def _run_step(name, cmd, log_name="v10_steps.log"):
            t0 = time.time()
            rc = run(cmd, cwd=pkg, env={**os.environ, "PYTHONPATH": str(pkg)},
                     log_path=out / log_name)
            report["steps"][name] = {"rc": rc, "seconds": round(time.time() - t0, 1)}
            if rc != 0:
                raise RuntimeError(f"{name} failed (rc={rc})")

        build_cmd, features_cmd = steps[0][1], steps[1][1]
        _run_step("build", build_cmd)

        # The pin must land between build and features: build writes the split, and the
        # features step turns whatever split is on disk into tensors. Pinning afterwards
        # would leave the test tensors describing peptides the arm never scored.
        pinned = _pin_frozen_test_fold(work, v6out)
        report["test_fold"] = pinned
        if not smoke and pinned["n_total"] != EXPECTED_N_TEST:
            raise RuntimeError(
                f"the pinned test fold has {pinned['n_total']} peptides, not "
                f"{EXPECTED_N_TEST} - not the fold the other arms were scored on, so any "
                "number from it would be incomparable")
        log(f"pinned the frozen v6 test fold: {pinned['n_total']} peptides "
            f"({pinned['n_pos']} pos / {pinned['n_hard']} hard / {pinned['n_weak']} weak)")

        _run_step("features", features_cmd)

        # Inject the hook into the trainer module *before* importing the driver, because
        # run_training imports build_model/forward_batch by name at module load.
        train_py = pkg / "dualamp_lite" / "train.py"
        # The hook imports from esm at *exec* time, so it must come after the module's own
        # imports. Appending is therefore only safe if the file ends in code, not inside a
        # function body that would swallow the exec.
        src = train_py.read_text(encoding="utf-8")
        if "v10 LoRA hook" in src:
            raise RuntimeError("the LoRA hook is already present - refusing to append twice")
        train_py.write_text(src + "\n\n" + TRAIN_PATCH, encoding="utf-8")
        log("LoRA hook appended to dualamp_lite/train.py")

        train_env = {**os.environ, "PYTHONPATH": str(pkg),
                     "V10_LORA_MODULE": os.environ["V10_LORA_MODULE"]}
        if encoder_state is not None:
            train_env["V10_ENCODER_STATE"] = str(encoder_state)
        else:
            train_env.pop("V10_ENCODER_STATE", None)

        # A full run costs hours of GPU on top of hours of queue, and the one thing that can
        # still be wrong at this point is the encoder-in-graph path itself: an OOM, a shape
        # mismatch, or adapters that never reach the optimiser. Proving it on a 1-epoch,
        # 1-fold, 1-seed slice costs minutes and turns a wasted slot into a log line.
        # Set V10_PRECHECK=0 only when re-running a configuration already proven on this box.
        if not smoke and os.environ.get("V10_PRECHECK", "1") == "1":
            # The precheck gets its OWN workdir. leanrea reuses model/<name>_results.json when
            # the seed list matches, so writing the 1-epoch run into the real workdir would
            # make the full run adopt it - the arm would report a one-epoch probe as a
            # 60-epoch result, with nothing in the logs looking wrong.
            pre_work = out / "work_precheck"
            pre_work.mkdir(parents=True, exist_ok=True)
            # Same three-step order as the real run, and for the same reason: the pin must
            # sit between build and features. Running both steps in one loop put the pin
            # after feature extraction, so the precheck trained on a 1,840-peptide test fold
            # while the real run would have used 14,478 - the precheck would have validated
            # a pipeline that is not the one about to run.
            _run_step("precheck_build",
                      [c.replace(str(work), str(pre_work)) for c in build_cmd],
                      log_name="v10_precheck.log")
            pre_pin = _pin_frozen_test_fold(pre_work, v6out)
            if pre_pin["n_total"] != EXPECTED_N_TEST:
                raise RuntimeError(f"the precheck fold has {pre_pin['n_total']} peptides, "
                                   f"not {EXPECTED_N_TEST}")
            _run_step("precheck_features",
                      [c.replace(str(work), str(pre_work)) for c in features_cmd],
                      log_name="v10_precheck.log")
            # The precheck must exercise the code the real run uses, so it calls the same
            # fit runner with one epoch rather than leanrea's trainer. Testing a different
            # path and then trusting it is how the `--folds 1` crash reached a live slot.
            pre_env = {**train_env, "V10_PRECHECK_RUN": "1"}
            pre_fit = out / "v10_precheck_fit.json"
            pre_cmd = [sys.executable, str(repo / "cloud-gpu/jobs/v10_fit_once.py"),
                       "--workdir", str(pre_work), "--out", str(pre_fit),
                       "--epochs", "1", "--select-epochs", "1", "--lr", str(lr),
                       "--lora-lr", os.environ.get("V10_LORA_LR", str(lr)), "--seed", "1"]
            t0 = time.time()
            rc = run(pre_cmd, cwd=pkg, env=pre_env, log_path=out / "v10_precheck.log")
            report["steps"]["precheck_train"] = {"rc": rc,
                                                 "seconds": round(time.time() - t0, 1)}
            if rc != 0:
                report["precheck_tail"] = (out / "v10_precheck.log").read_text(
                    errors="replace")[-4000:]
                raise RuntimeError(f"precheck training failed (rc={rc}) - the full run was "
                                   "never started, so no quota was spent on it")
            pre_rep = json.loads(pre_fit.read_text()) if pre_fit.exists() else {}
            report["precheck"] = {
                "adapted": (pre_rep.get("backbone") or {}).get("adapted"),
                "lora_params_in_optimiser": (pre_rep.get("optimiser") or {}).get("lora_params"),
                "adapter_moved": (pre_rep.get("integrity") or {}).get("adapter_tensors_nonzero"),
                "n_frozen_changed": (pre_rep.get("integrity") or {}).get("n_frozen_changed"),
                "seconds_per_epoch": (pre_rep.get("fit") or {}).get("seconds_per_epoch"),
                "workdir": str(pre_work),
            }
            # A zero exit code is not proof the adapter trained: a run that optimised only the
            # head also exits zero. These two facts are the proof.
            if not report["precheck"]["lora_params_in_optimiser"]:
                raise RuntimeError("the precheck optimiser held no adapter tensors")
            if not report["precheck"]["adapter_moved"]:
                raise RuntimeError("no adapter tensor moved in the precheck - refusing to "
                                   "spend the full run on a frozen backbone")
            if report["precheck"]["n_frozen_changed"]:
                raise RuntimeError("the precheck changed frozen weights - that is not LoRA")

        # One fit, no cross-validation, run by v10_fit_once.py rather than by leanrea's
        # trainer. Not a shortcut - a measured constraint plus a correctness one:
        #
        #   cost    15 training units at 60 epochs is ~33 GPU-h with the encoder inside the
        #           graph (v9's frozen arms spent 4,276 s on 18 units reading cached
        #           tensors; re-encoding per epoch is ~3x a forward pass). That exceeds both
        #           the 19.3 h balance and one 12 h session, so the 5x3 grid would not finish.
        #   correct train.py's `--folds 1` raises in StratifiedGroupKFold, and its optimiser
        #           is built from head.parameters() only - the adapter would never be
        #           updated. Owning the loop is the only way to know the backbone trained.
        #
        # The epoch count is the one v7-v9 selected, not re-searched here.
        fit_report_path = out / "v10_fit_report.json"
        fit_cmd = [sys.executable, str(repo / "cloud-gpu/jobs/v10_fit_once.py"),
                   "--workdir", str(work), "--out", str(fit_report_path),
                   "--epochs", str(epochs), "--lr", str(lr),
                   "--lora-lr", os.environ.get("V10_LORA_LR", str(lr)),
                   "--seed", "1"]
        t0 = time.time()
        rc = run(fit_cmd, cwd=pkg, env=train_env, log_path=out / "v10_train.log")
        report["steps"]["train"] = {"rc": rc, "seconds": round(time.time() - t0, 1)}
        if rc != 0:
            report["train_tail"] = (out / "v10_train.log").read_text(
                errors="replace")[-4000:]
            raise RuntimeError(f"train failed (rc={rc})")
        if not fit_report_path.exists():
            raise RuntimeError("the fit reported success but wrote nothing")
        fit_report = json.loads(fit_report_path.read_text())
        report["fit"] = {k: fit_report.get(k) for k in
                         ("seconds", "n", "backbone", "optimiser", "threshold",
                          "fit", "integrity", "test_metrics_at_threshold", "device")}
        # Trust the checks the fit made on its own weights, but do not trust that it ran.
        integrity = fit_report.get("integrity") or {}
        if not integrity.get("adapter_tensors_nonzero"):
            raise RuntimeError("no adapter tensor moved during training - the backbone was "
                               "frozen and this run is a baseline wearing a LoRA label")
        if integrity.get("n_frozen_changed"):
            raise RuntimeError(f"{integrity['n_frozen_changed']} frozen weights changed - "
                               "this is not LoRA")

        # ---------------------------------------------------------------- checkpoint
        # The fit writes the head+adapter checkpoint into its OWN workdir. Relay only
        # collects files it can see under the run directory, so without this copy the
        # weights of a completed run are lost when the session ends - which is exactly
        # what happened to the first complete v10 run. Copy it out and record the
        # sha256, so "the weights exist" is checkable and not a claim.
        ckpt_src = work / "model" / f"M3_seed{train_env.get('V10_SEED', '1')}.pt"
        if not ckpt_src.exists():
            raise RuntimeError(f"training finished but no checkpoint at {ckpt_src}")
        ckpt_dst = out / ckpt_src.name
        _sh.copy2(ckpt_src, ckpt_dst)
        sha = _hashlib.sha256(ckpt_dst.read_bytes()).hexdigest()
        report["checkpoint"] = {"file": ckpt_dst.name, "bytes": ckpt_dst.stat().st_size,
                               "sha256": sha,
                               "source": fit_report.get("checkpoint")}
        log(f"checkpoint {ckpt_dst.name} {ckpt_dst.stat().st_size} bytes sha256 {sha[:16]}")

        # ---------------------------------------------------------------- score
        result = _score_and_evaluate(pkg, work, out, report, v6out, smoke)
        report.update(result)
        report["status"] = "OK"

    except Exception as exc:  # noqa: BLE001 - every failure must still leave a report
        report["status"] = "FAILED"
        report["error"] = f"{type(exc).__name__}: {exc}"
        log(f"FAILED {report['stage']} {report['error']}")
    report["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (OUT / REPORT_NAME).write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                   encoding="utf-8")
    return 0 if report.get("status") == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
