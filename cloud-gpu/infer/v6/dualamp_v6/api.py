"""High-level entry points: load a bundle once, score many sequences.

The split between this module and ``runner.py`` exists because the two have very
different lifetimes. Loading the ESM-2 backbone takes ~3 s and the checkpoints ~0.2 s;
scoring takes minutes to hours. So a caller working through 12 million sequences wants
to pay the load cost once and call ``predict_sequences`` repeatedly. The CLI does
exactly that.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from . import checkpoint as ckpt
from . import encoders, runner

STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


# --------------------------------------------------------------------------- #
# FASTA ingestion
# --------------------------------------------------------------------------- #


def open_text(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Parse a (optionally gzipped) FASTA into ``[(id, seq)]``.

    Whitespace inside a sequence is stripped rather than treated as a boundary: sORF
    dumps from different tools wrap at different widths and a wrapped 11-mer split in
    two would silently become two 6-mers. Terminal ``*`` is removed. Sequences that
    are empty after cleaning are dropped, and the count is reported by the caller.
    """
    records: list[tuple[str, str]] = []
    name, buf = None, []
    with open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    seq = "".join(buf).replace("*", "")
                    if seq:
                        records.append((name, seq))
                name, buf = line[1:].split()[0] if len(line) > 1 else f"seq{len(records)}", []
            else:
                buf.append(line)
    if name is not None:
        seq = "".join(buf).replace("*", "")
        if seq:
            records.append((name, seq))
    return records


def iter_fasta_blocks(path: str | Path, block: int = 200_000) -> Iterator[list[tuple[str, str]]]:
    """Stream a FASTA in blocks, so 160M-record files never need to be resident.

    A block is allowed to overshoot ``block`` to finish a record; it never splits one.
    """
    batch: list[tuple[str, str]] = []
    name, buf = None, []
    with open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    seq = "".join(buf).replace("*", "")
                    if seq:
                        batch.append((name, seq))
                name, buf = (line[1:].split()[0] if len(line) > 1 else None), []
                if len(batch) >= block:
                    yield batch
                    batch = []
            else:
                buf.append(line)
    if name is not None:
        seq = "".join(buf).replace("*", "")
        if seq:
            batch.append((name, seq))
    if batch:
        yield batch


def validate_sequences(records: Iterable[tuple[str, str]], min_len: int = 5,
                       max_len: int = 512) -> tuple[list[tuple[str, str]], dict]:
    """Drop what the models cannot consume, and count why.

    Rejections are counted by reason rather than silently discarded because the
    rejection rate is itself a result: if 40% of a candidate set is non-standard
    residues, that says something about the upstream sORF caller, and a thesis needs
    to be able to state it.
    """
    kept: list[tuple[str, str]] = []
    stats = {"total": 0, "kept": 0, "non_standard": 0, "too_short": 0, "too_long": 0}
    for name, seq in records:
        stats["total"] += 1
        # terminal '*' is a stop marker, not a residue; a caller passing raw ORF
        # translations straight in should not have them rejected as non-standard
        upper = seq.strip().rstrip("*").upper()
        if len(upper) < min_len:
            stats["too_short"] += 1
            continue
        if len(upper) > max_len:
            stats["too_long"] += 1
            continue
        if not set(upper) <= STANDARD_AA:
            stats["non_standard"] += 1
            continue
        kept.append((name, upper))
        stats["kept"] += 1
    return kept, stats


# --------------------------------------------------------------------------- #
# bundle
# --------------------------------------------------------------------------- #


class Bundle:
    """Checkpoints + encoder + scaler, loaded once and reusable."""

    def __init__(self, models: dict, meta: list[dict], encoder, scaler,
                 device, threshold_mode: str = "checkpoint"):
        self.models = models
        self.meta = meta
        self.encoder = encoder
        self.scaler = scaler
        self.device = device
        self.threshold_mode = threshold_mode

    @property
    def names(self) -> list[str]:
        return sorted({m["model_name"] for m in self.meta})

    def score(self, seqs: list[str], batch_size: int = 128, log=None) -> dict:
        return runner.score_sequences(seqs, self.models, self.encoder, self.scaler,
                                      batch_size=batch_size, log=log)


def load_bundle(weights_dir: str | Path, scaler_path: str | Path, *,
                backend: str = "auto", device: str = "auto", batch_size: int = 128,
                max_residues: int = 512, allow_mock: bool = False,
                threshold_mode: str = "checkpoint", verify_sums: bool = True,
                esm_weights: str | None = None, log=None) -> Bundle:
    """Load every ``*.pt`` in ``weights_dir`` plus the scaler."""
    import joblib

    weights_dir = Path(weights_dir)
    scaler_path = Path(scaler_path)
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"scaler not found: {scaler_path}. M3 needs the StandardScaler that was "
            f"fitted with these weights (biophys_scaler.joblib); scores without it are wrong."
        )

    if verify_sums:
        report = ckpt.verify_sha256sums(weights_dir)
        if log:
            if report.get("error"):
                log(f"  WARNING: {report['error']}")
            else:
                log(f"  sha256: {len(report['ok'])} ok, {len(report['mismatch'])} mismatch, "
                    f"{len(report['missing'])} missing")
        if report["mismatch"]:
            raise RuntimeError(f"sha256 mismatch: {report['mismatch']}")

    files = ckpt.discover_checkpoints(weights_dir)
    if not files:
        raise FileNotFoundError(f"no *.pt in {weights_dir}")

    dev = encoders.resolve_device(device)
    models, meta = {}, []
    for path in files:
        model, m = ckpt.load_checkpoint(path, dev)
        seed = m.get("seed")
        key = (m["model_name"], int(seed) if seed is not None else len(models))
        if key in models:
            raise ValueError(f"duplicate checkpoint for {key} in {weights_dir}")
        models[key] = model
        meta.append(m)
        if log:
            log(f"  loaded {m['file']}: {m['model_name']} seed={seed} "
                f"{m['n_parameters']:,} params, threshold={m['threshold']}")

    enc = encoders.build_encoder(backend, dev, max_residues=max_residues,
                                 weights=esm_weights or encoders.esm_checkpoint_path(
                                     Path.home() / ".cache/torch/hub/checkpoints"))
    if enc.name == "mock" and not allow_mock:
        raise RuntimeError(
            "feature backend resolved to MOCK - not fair-esm. Scores would be "
            "meaningless. Install fair-esm, or pass --allow-mock if you only want to "
            "test the plumbing."
        )
    if log:
        log(f"  encoder: {enc.name} (dim={getattr(enc, 'dim', '?')}), device={dev}")

    scaler = joblib.load(scaler_path)
    return Bundle(models, meta, enc, scaler, dev, threshold_mode)


def predict_sequences(bundle: Bundle, seqs: list[str], batch_size: int = 128,
                      log=None) -> dict:
    """Score already-cleaned sequences; returns probs + summary."""
    scored = bundle.score(seqs, batch_size=batch_size, log=log)
    summary = runner.summarise(scored["probs"], bundle.meta,
                              threshold_mode=bundle.threshold_mode)
    scored["summary"] = summary
    return scored


def predict_fasta(bundle: Bundle, fasta: str | Path, batch_size: int = 128,
                  min_len: int = 5, max_len: int = 512, limit: int | None = None,
                  log=None) -> dict:
    """Convenience path for files that fit in memory; the CLI streams instead."""
    records = read_fasta(fasta)
    if limit:
        records = records[:limit]
    kept, stats = validate_sequences(records, min_len=min_len, max_len=max_len)
    out = predict_sequences(bundle, [s for _, s in kept], batch_size=batch_size, log=log)
    out["ids"] = [i for i, _ in kept]
    out["seqs"] = [s for _, s in kept]
    out["filter"] = stats
    return out
