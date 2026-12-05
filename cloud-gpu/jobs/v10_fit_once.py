#!/usr/bin/env python3
"""Train the v10 arm once with the adapter live, and write the archives leanrea's scorer reads.

Why not `python -m dualamp_lite train`
-------------------------------------
Two independent reasons, both fatal:

1. `--folds 1` raises in StratifiedGroupKFold before a single batch runs, and
   `--folds 5 --seeds 3` costs ~33 GPU-h once the encoder is inside the graph - more than
   the remaining balance (19.3 h) and more than one Kaggle session (12 h).
2. The optimiser. leanrea's `_run_epochs` builds `AdamW(model.parameters())` where `model`
   is the head. The adapter lives on the backbone, a different module, so the stock loop
   would train the head for hours and report a frozen backbone as a trainable-backbone arm.
   Monkey-patching torch.optim from outside does not reach it reliably: `_run_epochs` does
   `import torch` in its own body and resolves `torch.optim.AdamW` at call time. Owning the
   loop is the only way to be sure the adapter is optimised, and this file fails loudly if
   it is not.

What is deliberately identical to v7-v9
--------------------------------------
The frozen v6 test fold, M3 head, BCE with pos_weight, dropout, weight decay, the epoch
count those arms selected, the 1%-FPR operating rule, and the three denominators - which
are applied by the driver's scoring step, on the archive written here.

What differs
------------
The backbone adapts through LoRA (rank 8, alpha 16) on q_proj/v_proj only. That is the
entire point of the arm; everything else is held fixed so the difference can only come
from it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _load_adapter(path: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location("lora_adapter_fit", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lora_adapter_fit"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lora-lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--select-epochs", type=int, default=8,
                    help="epochs for the dev-holdout threshold fit")
    args = ap.parse_args()

    from dualamp_lite import config as dl_config
    from dualamp_lite import evaluate as dl_eval
    from dualamp_lite import models as dl_models
    from dualamp_lite import train as dl_train

    lora = _load_adapter(os.environ["V10_LORA_MODULE"])
    model_name = os.environ.get("V10_MODEL_NAME", "esm2_t12_35M_UR50D")
    repr_layer = int(os.environ.get("V10_REPR_LAYER", "12"))
    max_residues = int(os.environ.get("V10_MAX_RESIDUES", "512"))

    work, out = Path(args.workdir), Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = dl_config.Paths(work)
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict = {"stage": "v10_fit", "device": str(device),
                    "epochs_requested": args.epochs, "lr": args.lr,
                    "lora_lr": args.lora_lr, "seed": args.seed,
                    "model_name": model_name, "repr_layer": repr_layer}

    # ------------------------------------------------------------------ data
    train_b = dl_train.load_bundle(paths, "train")
    val_b = dl_train.load_bundle(paths, "val")
    test_b = dl_train.load_bundle(paths, "test")
    dev = dl_train.concat_bundles([train_b, val_b])
    if len(test_b) == 0:
        raise RuntimeError("the pinned test split did not survive the features step")
    embed_dim = int(train_b.residue.shape[-1])
    n_physio = int(train_b.physio.shape[-1])
    report["n"] = {"train": len(train_b), "val": len(val_b), "test": len(test_b),
                   "dev": len(dev)}
    report["feature_dim"] = {"embed_dim": embed_dim, "n_physio": n_physio}
    expected_dim = int(os.environ.get("V10_EXPECT_EMBED_DIM", "480"))
    # The override exists only so a smoke run can use a stand-in encoder. On the GPU box the
    # variable is unset and a width other than 480 stops the run: the other arms' features
    # are 480-wide, and a silent fallback would make this arm incomparable while looking fine.
    if embed_dim != expected_dim:
        raise RuntimeError(f"residue width is {embed_dim}, not the {expected_dim} the other "
                           "arms used")

    # -------------------------------------------------------------- backbone
    import esm

    state = os.environ.get("V10_ENCODER_STATE")
    if state:
        backbone, alphabet = esm.pretrained.load_model_and_alphabet_local(state)
    else:
        backbone, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    cfg_lora = lora.LoraConfig(rank=int(os.environ.get("V10_LORA_RANK", "8")),
                               alpha=float(os.environ.get("V10_LORA_ALPHA", "16")))
    adapted = lora.inject_lora(backbone, cfg_lora)
    if not adapted:
        raise RuntimeError("LoRA matched no attention projection - refusing to train a "
                           "frozen model under a trainable-backbone label")
    lora.freeze_except_lora(backbone)
    backbone = backbone.to(device)
    report["backbone"] = {"adapted": adapted, "summary": lora.trainable_summary(backbone),
                          "rank": cfg_lora.rank, "alpha": cfg_lora.alpha}
    def snapshot_frozen(module) -> dict:
        """Copies of every non-adapter tensor, keyed by name.

        Taken from the module that will actually train, immediately after injection. An
        earlier draft snapshotted once and then rebuilt the backbone for the final fit, so
        the comparison paired one module's keys with another's tensors and reported 13
        "changed" frozen weights - a false alarm that would have hidden a real one.
        """
        return {n: p.detach().clone() for n, p in module.named_parameters()
                if "lora_" not in n}

    frozen_before = snapshot_frozen(backbone)

    converter = alphabet.get_batch_converter()

    def encode(seqs: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Residue states for one batch, WITH gradient, so the adapter learns."""
        max_len = min(max_residues, max(len(s) for s in seqs))
        _, _, tokens = converter([(str(i), s) for i, s in enumerate(seqs)])
        tokens = tokens[:, : max_len + 2].to(device)
        with torch.autocast("cuda", enabled=torch.cuda.is_available()):
            res = backbone(tokens, repr_layers=[repr_layer], return_contacts=False)
        states = res["representations"][repr_layer][:, 1 : 1 + max_len].float()
        # ESM pads every peptide to the longest sequence in its own batch, so the mask is a
        # property of the token widths, not of a fixed length.
        mask = torch.zeros(states.shape[:2], dtype=torch.bool, device=device)
        for i, s in enumerate(seqs):
            mask[i, : min(len(s), max_len)] = True
        mean = (states * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return states, mask, mean

    # ------------------------------------------------------------------ fit
    head = dl_models.build_model("M3", embed_dim=embed_dim, n_physio=n_physio,
                                 dropout=0.3).to(device)
    head_params = [p for p in head.parameters() if p.requires_grad]
    lora_params = lora.lora_parameters(backbone)
    # Two groups, both explicit. `head.parameters()` alone is the trap this file exists for.
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": args.lr},
         {"params": lora_params, "lr": args.lora_lr}],
        weight_decay=1e-4,
    )
    report["optimiser"] = {"head_params": sum(p.numel() for p in head_params),
                           "lora_params": sum(p.numel() for p in lora_params),
                           "groups": len(optimizer.param_groups)}
    if report["optimiser"]["lora_params"] == 0:
        raise RuntimeError("the optimiser holds no adapter tensors")

    cfg = dl_config.TrainConfig()
    cfg.batch_size = args.batch_size
    cfg.num_workers = 0
    n_pos, n_neg = int(dev.labels.sum()), int(len(dev) - dev.labels.sum())
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))

    class SeqDataset(torch.utils.data.Dataset):
        """Yields the raw sequence, not cached residue states.

        leanrea's PeptideDataset hands the head precomputed states, which are stale the
        moment the adapter steps. Sequences are what this arm needs, because the encoder
        runs inside the graph - and a dataset that forgot to emit them would silently fall
        back to the frozen cache, which is the exact failure this arm exists to rule out.
        """

        def __init__(self, bundle):
            self.bundle = bundle

        def __len__(self):
            return len(self.bundle)

        def __getitem__(self, i):
            b = self.bundle
            return {"_seqs": str(b.seqs[i]),
                    "physio": b.physio[i].astype(np.float32),
                    "label": float(b.labels[i])}

    def score_bundle(bundle, batch_cap: int | None = None) -> np.ndarray:
        # Reads head/backbone from the enclosing scope at call time, so a rebind between the
        # selection pass and the final fit is visible here.
        was_training = head.training
        head.eval()
        backbone.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(bundle), batch_cap or cfg.batch_size * 2):
                sub = bundle.take(np.arange(start, min(start + (batch_cap or cfg.batch_size * 2),
                                                    len(bundle))))
                r, m, mn = encode(list(sub.seqs))
                logits = head(r, m, torch.as_tensor(sub.physio, dtype=torch.float32,
                                                    device=device), mn)
                out.append(torch.sigmoid(logits.float()).cpu().numpy())
        head.train(was_training)
        backbone.train(was_training)
        return np.concatenate(out) if out else np.array([])

    def fit(n_epochs: int, bundle, tag: str, watch=None, patience: int = 12) -> dict:
        """Train with per-epoch validation, keeping the best epoch by validation AUROC.

        The epoch count is NOT a free parameter to fix by hand. The first live run trained
        the full 60 epochs and the training loss fell to 1e-5: the head memorised the
        development set, every prediction saturated at 1.0 or 0.0, the 1%-FPR threshold
        landed on the saturated maximum, and the strict-denominator sensitivity came back as
        exactly 0.0 while AUROC stayed at 0.899. That is an artefact of overfitting, not a
        result - and it is the shape of failure that would have "closed the exclusion chain"
        on a bug. C1's own early stopping picked epoch 9-11 out of 60, so the same rule is
        applied here.
        """
        ds = SeqDataset(bundle)
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0,
                            drop_last=False)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(n_epochs, 1))
        head.train()
        backbone.train()
        losses, val_aurocs = [], []
        best_state, best_auroc, best_epoch, bad = None, -np.inf, 0, 0
        t0 = time.time()
        for epoch in range(1, n_epochs + 1):
            total, seen = 0.0, 0
            for batch in loader:
                labels = batch["label"].float().to(device)
                optimizer.zero_grad(set_to_none=True)
                residue, mask, mean = encode(list(batch["_seqs"]))
                physio = batch["physio"].to(device, dtype=torch.float32)
                logits = head(residue, mask, physio, mean)
                loss = loss_fn(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_params + lora_params, 5.0)
                optimizer.step()
                total += float(loss.detach()) * len(labels)
                seen += len(labels)
            losses.append(round(total / max(seen, 1), 5))

            auroc = None
            if watch is not None and len(watch):
                scores = score_bundle(watch)
                auroc = float(dl_eval.binary_metrics(watch.labels, scores)["auroc"])
                val_aurocs.append(round(auroc, 5))
                # Selection metric is AUROC, as in every earlier arm - not the loss, which is
                # exactly the mismatch v7 was built to test and found not to matter.
                if auroc > best_auroc:
                    best_auroc, best_epoch, bad = auroc, epoch, 0
                    best_state = ({k: v.detach().cpu().clone()
                                   for k, v in head.state_dict().items()},
                                  {k: v.detach().cpu().clone()
                                   for k, v in backbone.state_dict().items()})
                else:
                    bad += 1
            print(f"[v10 {tag}] epoch {epoch}/{n_epochs} loss {losses[-1]:.4f}"
                  + (f" val_auroc {auroc:.4f} best {best_epoch}" if auroc is not None else "")
                  + f" ({time.time() - t0:.0f}s)", flush=True)
            sched.step()
            if watch is not None and bad >= patience:
                print(f"[v10 {tag}] early stop at epoch {epoch} "
                      f"(no improvement for {patience})", flush=True)
                break

        if best_state is not None:
            head.load_state_dict(best_state[0])
            backbone.load_state_dict(best_state[1])
            head.to(device)
            backbone.to(device)
        return {"epochs_run": len(losses), "best_epoch": best_epoch or len(losses),
                "best_val_auroc": (round(best_auroc, 5) if np.isfinite(best_auroc) else None),
                "val_aurocs": val_aurocs, "losses": losses,
                "seconds": round(time.time() - t0, 1)}

    # ------------------------------------------------------------------ select
    # One held-out slice does double duty: it picks the epoch count AND the threshold, from
    # predictions on peptides the model was never fitted on. This is C1's rule at a smaller
    # scale - C1 used StratifiedGroupKFold(5) x 3 seeds and picked epochs 9, 9 and 11, which
    # is why fixing 60 epochs by hand was wrong: it drove the training loss to 1e-5, saturated
    # every prediction, put the 1%-FPR threshold on the saturated maximum and returned a
    # strict-denominator sensitivity of exactly 0.0.
    rng = np.random.default_rng(args.seed)
    # 15% held out, floored so a threshold is still estimable, but never so large that the
    # training slice disappears. An earlier version used max(10%, 256), which on a small
    # development set takes everything and hands the DataLoader zero samples.
    n_holdout = min(max(int(0.15 * len(dev)), 64), max(len(dev) // 5, 1))
    if n_holdout >= len(dev):
        raise RuntimeError(f"cannot hold out {n_holdout} of {len(dev)} peptides")
    holdout = rng.permutation(len(dev))[:n_holdout]
    in_mask = np.ones(len(dev), dtype=bool)
    in_mask[holdout] = False
    select_bundle, watch_bundle = dev.take(np.flatnonzero(in_mask)), dev.take(holdout)

    t0 = time.time()
    sel = fit(args.epochs, select_bundle, "select", watch=watch_bundle,
              patience=int(os.environ.get("V10_PATIENCE", "12")))
    ho_scores = score_bundle(watch_bundle)
    threshold = dl_eval.best_threshold(watch_bundle.labels, ho_scores,
                                       cfg.threshold_rule)
    epoch_pick = max(int(sel["best_epoch"]), 1)
    report["selection"] = {
        "method": "single held-out slice; epoch by validation AUROC, threshold from the same "
                  "held-out scores",
        "n_holdout": int(n_holdout),
        "epoch_pick": epoch_pick,
        "best_val_auroc": sel["best_val_auroc"],
        "epochs_run": sel["epochs_run"],
        "val_aurocs": sel["val_aurocs"],
        "losses": sel["losses"],
        "threshold": float(threshold),
        "threshold_rule": cfg.threshold_rule,
        "holdout_mean_score": float(np.mean(ho_scores)),
        "holdout_frac_saturated": float(np.mean((ho_scores >= 0.999) | (ho_scores <= 0.001))),
        "wall_seconds": round(time.time() - t0, 1),
    }
    # A saturated holdout means the threshold cannot be estimated at all, and the arm would
    # report a number that reflects the saturation rather than the model.
    if report["selection"]["holdout_frac_saturated"] > 0.5:
        raise RuntimeError(
            f"{report['selection']['holdout_frac_saturated']:.0%} of held-out scores are "
            "saturated at 0/1 - the 1%-FPR threshold is not identifiable and any strict "
            "sensitivity computed from it would be an artefact")

    # ------------------------------------------------------------------ final fit
    # Fresh head AND fresh adapter, so nothing the selection pass learned can leak into the
    # reported model. Re-loading is the only honest reset: mutating the trained adapter back
    # to zeros would leave the optimiser's moments pointing at the previous run.
    head = dl_models.build_model("M3", embed_dim=embed_dim, n_physio=n_physio,
                                 dropout=0.3).to(device)
    if state:
        backbone, _ = esm.pretrained.load_model_and_alphabet_local(state)
    else:
        backbone, _ = esm.pretrained.load_model_and_alphabet(model_name)
    lora.inject_lora(backbone, cfg_lora)
    lora.freeze_except_lora(backbone)
    backbone = backbone.to(device)
    head_params = [p for p in head.parameters() if p.requires_grad]
    lora_params = lora.lora_parameters(backbone)
    frozen_before = snapshot_frozen(backbone)
    # Both groups, explicitly. `head.parameters()` alone is the trap this file exists for:
    # it would train the head for hours while the adapter sat idle.
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": args.lr},
         {"params": lora_params, "lr": args.lora_lr}],
        weight_decay=1e-4,
    )
    if not lora_params:
        raise RuntimeError("the final optimiser holds no adapter tensors")
    t0 = time.time()
    # Refit on the whole development set at the epoch count the selection pass chose, which
    # is what C1 does with the median of its fold picks. No watch bundle: the epoch count is
    # already fixed, and watching dev here would leak the test-adjacent labels back in.
    final_info = fit(epoch_pick, dev, "final")
    per_epoch = final_info["seconds"] / max(final_info["epochs_run"], 1)
    report["fit"] = {**final_info, "seconds_per_epoch": round(per_epoch, 1)}
    if time.time() - started > 10.5 * 3600:
        report["budget"] = {"near_session_cap": True}

    # The adapter moved and the base did not: the two facts the claim rests on.
    moved = sum(1 for n, p in backbone.named_parameters()
                if "lora_" in n and p.detach().abs().sum().item() > 0)
    drifted = [n for n, before in frozen_before.items()
               if not torch.equal(before.cpu(), backbone.get_parameter(n).detach().cpu())]
    report["integrity"] = {"adapter_tensors_nonzero": moved,
                           "frozen_weights_changed": drifted[:5],
                           "n_frozen_changed": len(drifted)}
    if drifted:
        raise RuntimeError(f"{len(drifted)} frozen weights changed - this is not LoRA")

    # ------------------------------------------------------------------ score
    head.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(test_b), cfg.batch_size * 2):
            sub = test_b.take(np.arange(start, min(start + cfg.batch_size * 2, len(test_b))))
            r, m, mn = encode(list(sub.seqs))
            logits = head(r, m, torch.as_tensor(sub.physio, dtype=torch.float32,
                                                device=device), mn)
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.concatenate(probs) if probs else np.array([])
    if len(probs) != len(test_b):
        raise RuntimeError(f"scored {len(probs)} of {len(test_b)} test peptides")

    # Named for the arm, not for the head: every earlier arm writes "M3_seedN.pt" into its own
    # workdir, and the release packer dedupes by basename and aborts when two copies differ.
    # A distinct name keeps v10's adapter from colliding with the frozen-arm checkpoints that
    # share the results tree.
    ckpt = paths.model / f"LORA_M3_seed{args.seed}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    # The adapter tensors are what makes this arm reproducible; a head-only checkpoint would
    # load into a frozen backbone and silently score something else. Keep them separate from
    # the head so a loader cannot confuse the two, and record the config needed to rebuild
    # the injection points.
    adapter_state = {n: v.detach().cpu() for n, v in backbone.state_dict().items()
                     if "lora_" in n}
    if not adapter_state:
        raise RuntimeError("no adapter tensors to export - the checkpoint would be head-only")
    torch.save({"state_dict": head.state_dict(), "embed_dim": embed_dim,
                "n_physio": n_physio, "model": "M3", "lora": report["backbone"],
                "adapter_state_dict": adapter_state,
                "adapter_config": {"rank": cfg_lora.rank, "alpha": cfg_lora.alpha,
                                   "scaling": (cfg_lora.alpha / cfg_lora.rank),
                                   "targets": list(cfg_lora.targets),
                                   "model_name": model_name,
                                   "repr_layer": repr_layer},
                "threshold": float(threshold),
                "threshold_rule": cfg.threshold_rule}, ckpt)
    report["checkpoint"] = {"path": ckpt.name, "n_adapter_tensors": len(adapter_state),
                            "n_head_tensors": len(head.state_dict()),
                            "threshold_embedded": float(threshold),
                            "bytes": ckpt.stat().st_size}

    # The archive shape leanrea writes, so the driver's scoring step is the same code path
    # the earlier arms went through.
    np.savez(paths.model / "M3_scores.npz",
             test_scores=probs.reshape(1, -1),
             test_ensemble=probs,
             test_labels=test_b.labels,
             test_clusters=test_b.clusters,
             test_seq_ids=test_b.seq_ids,
             dev_labels=dev.labels,
             dev_clusters=dev.clusters)

    metrics = dl_eval.binary_metrics(test_b.labels, probs, threshold)
    report["test_metrics_at_threshold"] = {
        k: (None if not np.isfinite(v) else float(v)) for k, v in metrics.items()}
    report["status"] = "OK"
    report["seconds"] = round(time.time() - started, 1)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "OK", "seconds": report["seconds"],
                      "seconds_per_epoch": report["fit"]["seconds_per_epoch"],
                      "auroc": metrics.get("auroc")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
