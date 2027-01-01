"""Checkpoint loading and validation.

A released ``.pt`` is a dict, not a bare ``state_dict``:

    state_dict   the head weights
    model_name   "M1" | "M2" | "M3"
    embed_dim    480
    n_physio     35  (only M3 consumes it)
    seed, epochs, threshold

``threshold`` in the file is the *training-time* operating point. It is carried
through to the output so predictions are interpretable without guessing, but it is
not transferable: it was chosen on the training distribution. On a new cohort (e.g.
gut microbiomes from AD patients) the score distribution shifts, and re-using 0.9224
as if it were calibrated would be a quiet, serious error. ``--threshold-mode`` makes
that choice explicit: ``checkpoint`` (default, uses the file), ``raw`` (no calls,
probabilities only), or ``quantile`` (data-driven, reported alongside the fraction
retained so the cost is visible).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .models import build_model, count_parameters

REQUIRED_KEYS = ("state_dict", "model_name", "embed_dim", "n_physio")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_checkpoint(path: str | Path, device="cpu"):
    """Load and validate one released checkpoint; returns (model, meta)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    blob = torch.load(path, map_location=device, weights_only=False)
    missing = [k for k in REQUIRED_KEYS if k not in blob]
    if missing:
        raise ValueError(f"{path.name} is missing {missing}; not a DualAMP v6 checkpoint")

    name = str(blob["model_name"]).upper()
    model = build_model(name, embed_dim=int(blob["embed_dim"]),
                        n_physio=int(blob["n_physio"]))
    try:
        model.load_state_dict(blob["state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{path.name}: state_dict does not match the {name} architecture - "
            f"the file and this package disagree about the model. Underlying: {exc}"
        ) from exc
    model.to(device).eval()

    meta = {
        "file": path.name,
        "model_name": name,
        "embed_dim": int(blob["embed_dim"]),
        "n_physio": int(blob["n_physio"]),
        "seed": blob.get("seed"),
        "epochs": blob.get("epochs"),
        "threshold": blob.get("threshold"),
        "n_parameters": count_parameters(model),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    return model, meta


def discover_checkpoints(directory: str | Path) -> list[Path]:
    """All ``*.pt`` under ``directory``, sorted so M1/M2/M3 and seeds are stable."""
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"weights directory not found: {directory}")
    return sorted(directory.glob("*.pt"))


def verify_sha256sums(weights_dir: str | Path, sums_file: str | Path | None = None) -> dict:
    """Check files against a ``SHA256SUMS.txt`` (format: ``<hex>  <name>``).

    Returns a report rather than raising, because a partially-downloaded release is a
    common and recoverable state: the caller wants to know *which* file to re-fetch,
    not just that something is wrong.
    """
    weights_dir = Path(weights_dir)
    sums_file = Path(sums_file) if sums_file else weights_dir / "SHA256SUMS.txt"
    report = {"checked": 0, "ok": [], "mismatch": [], "missing": [], "sums_file": str(sums_file)}
    if not sums_file.exists():
        report["error"] = "SHA256SUMS.txt not found; cannot verify"
        return report
    for line in sums_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        expect, name = parts[0].lower(), parts[-1].lstrip("*")
        target = weights_dir / name
        report["checked"] += 1
        if not target.exists():
            report["missing"].append(name)
            continue
        got = sha256_file(target)
        (report["ok"] if got == expect else report["mismatch"]).append(
            name if got == expect else {"name": name, "expected": expect, "actual": got}
        )
    return report
