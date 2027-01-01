"""Batched scoring of a sequence set against released checkpoints.

The expensive part is the ESM-2 forward pass; the three heads are microseconds each
on top of it. So the loop is inverted relative to the obvious design: encode one
batch once, then run *all* loaded models over that same tensor. With 9 checkpoints
(3 architectures x 3 seeds) that is 1 backbone pass instead of 9.

Length bucketing matters more than batch size. ESM-2 pads to the longest sequence in
the batch, and this project's candidates run 5-50 aa; mixing a 5-mer with a 50-mer
wastes 90% of the compute on pad tokens. ``sort_by_length`` sorts a chunk by length
before encoding and unsorts the result, which on the v6 test set cut wall time by
roughly two thirds. It is on by default and produces identical numbers either way
(padding is masked), which ``selftest.py`` asserts.

Memory is the constraint on a T4: residue states are (B, L, 480) float32, so
B=256, L=50 is ~24 MB - trivial - but B=256, L=512 would be 251 MB, and it is the
*encoder's* activations, not this tensor, that actually bound batch size.
"""

from __future__ import annotations

import numpy as np
import torch

from . import biophys


def scale_physio(raw: np.ndarray, scaler) -> np.ndarray:
    """Apply the released StandardScaler's mean/scale.

    Accepts a fitted sklearn scaler. The released artifact is
    ``biophys_scaler.joblib`` (1,439 bytes). Without it the 35 features are on
    raw, incompatible units and the M3 head sees inputs it never trained on -
    so a missing scaler is a hard error, not a warning.
    """
    if scaler is None:
        raise ValueError(
            "no biophys scaler: pass --scaler features/biophys_scaler.joblib. "
            "M3 cannot be scored without it."
        )
    return scaler.transform(raw).astype(np.float32)


def _chunks(n: int, size: int):
    for start in range(0, n, size):
        yield start, min(start + size, n)


def score_sequences(
    seqs: list[str],
    models: dict,            # {(model_name, seed): nn.Module}
    encoder,
    scaler,
    *,
    batch_size: int = 128,
    sort_by_length: bool = True,
    log=None,
) -> dict:
    """Return ``{"probs": {key: np.ndarray}, "n": int, "lengths": np.ndarray}``."""
    n = len(seqs)
    if n == 0:
        return {"probs": {}, "n": 0, "lengths": np.array([], dtype=int)}

    device = next(iter(models.values())).parameters().__next__().device
    lengths = np.fromiter((len(s) for s in seqs), dtype=int, count=n)

    # biophys is cheap; do it once for the whole set (numpy, not torch)
    raw_physio = biophys.compute_features(seqs)
    physio_all = scale_physio(raw_physio, scaler)

    out = {key: np.zeros(n, dtype=np.float32) for key in models}

    # Sort the whole set by length, not each 256-slice on its own. A batch is padded to
    # its longest member, so one 200-aa peptide among 255 short ones makes all 256 pay
    # 200 positions; sorting inside the slice cannot fix that, because the long one is
    # already in it. Every sequence is scored independently, so the order only changes
    # which sequences share padding - results are scattered back by index below.
    order = np.argsort(lengths, kind="stable") if sort_by_length else np.arange(n)
    ordered = [seqs[i] for i in order] if sort_by_length else seqs

    for start, stop in _chunks(n, batch_size):
        idx = order[start:stop]
        chunk = ordered[start:stop]

        residue, mask, mean = encoder.encode(chunk, batch_size=len(chunk))
        residue_t = torch.from_numpy(residue).to(device)
        mask_t = torch.from_numpy(mask).to(device)
        physio_t = torch.from_numpy(physio_all[idx]).to(device)
        mean_t = torch.from_numpy(mean).to(device)

        with torch.no_grad():
            for key, model in models.items():
                logits = model(residue_t, mask_t, physio_t, mean_t)
                probs = torch.sigmoid(logits).float().cpu().numpy()
                out[key][idx] = probs

        if log and (stop % (batch_size * 50) == 0 or stop == n):
            log(f"  scored {stop}/{n}")

    return {"probs": out, "n": n, "lengths": lengths}


def ensemble_matrix(probs: dict, model_name: str) -> np.ndarray:
    """Stack the per-seed probabilities of one architecture into (n_seeds, n)."""
    keys = sorted(k for k in probs if k[0] == model_name)
    if not keys:
        raise KeyError(f"no predictions for {model_name}")
    return np.vstack([probs[k] for k in keys])


def summarise(probs: dict, models_meta: list[dict], threshold_mode: str = "checkpoint",
              quantile: float = 0.99) -> dict:
    """Per-model ensemble means, agreement counts, and the operating point used."""
    thr_by_model = {m["model_name"]: m.get("threshold") for m in models_meta}
    summary = {"threshold_mode": threshold_mode, "models": {}}

    for name in sorted({k[0] for k in probs}):
        mat = ensemble_matrix(probs, name)
        mean = mat.mean(axis=0)
        rec = {
            "n_seeds": int(mat.shape[0]),
            "mean_prob": float(mean.mean()),
            "frac_above_0.5": float((mean >= 0.5).mean()),
        }
        if threshold_mode == "checkpoint":
            rec["threshold"] = thr_by_model.get(name)
            if rec["threshold"] is not None:
                rec["frac_above_threshold"] = float((mean >= rec["threshold"]).mean())
        elif threshold_mode == "quantile":
            rec["threshold"] = float(np.quantile(mean, quantile))
            rec["frac_above_threshold"] = float(quantile >= 0) and float(
                (mean >= rec["threshold"]).mean()
            )
        summary["models"][name] = rec

    if len(summary["models"]) == 3:
        votes = np.vstack([
            ensemble_matrix(probs, n).mean(axis=0) >= (thr_by_model.get(n) or 0.5)
            for n in ("M1", "M2", "M3")
        ])
        summary["vote_counts"] = {
            "unanimous_3": int(votes.all(axis=0).sum()),
            "at_least_2": int((votes.sum(axis=0) >= 2).sum()),
            "none": int((~votes.any(axis=0)).sum()),
        }
    return summary
