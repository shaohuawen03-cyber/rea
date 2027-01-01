"""ESM-2 feature extraction for inference.

The released checkpoints do **not** contain the ESM-2 backbone - only the task heads
(2.03 MB for M3). This module is the missing half: it loads ``esm2_t12_35M_UR50D``
from `fair-esm` and produces the exact tensors the heads were trained on.

Two backends exist because the two are not interchangeable in availability:

``fair-esm``    the official FAIR package, ``esm2_t12_35M_UR50D``, layer 12.
                This is what produced the training features, so this is the default
                and the only backend whose outputs are bit-comparable to training.
``transformers`` HuggingFace ``facebook/esm2_t12_35M_UR50D``. Same weights, same
                architecture, but tokenisation and the hidden-state indexing differ
                by one position (HF includes the embedding layer in
                ``hidden_states[0]``). Kept for environments where fair-esm will not
                install; it must be validated against the fair-esm path before use.
``mock``        deterministic random projection, for plumbing tests only. The
                numbers it produces are meaningless and the code says so loudly.

The one subtlety worth stating: residue states start at index 1 (index 0 is the
<cls> token) and are stored only for the true length, then right-padded to the
batch max. ``max_residues`` caps this; it is 512 by default and every candidate in
this project is <= 50 aa, so the cap never binds here - but it would silently
truncate longer inputs rather than erroring, which is why ``encode`` returns the
lengths it actually used.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"


class MockEncoder:
    """Deterministic projection of one-hot residues. NO biological meaning.

    Exists so the model, checkpoint loader, CSV writer and resume logic can be
    tested without a 140 MB download. Composition is preserved, so a model can
    appear to "work" - which is precisely why the CLI refuses to run this backend
    unless ``--allow-mock`` is passed.
    """

    name = "mock"

    def __init__(self, dim: int = 480, seed: int = 20261109, max_residues: int = 512) -> None:
        rng = np.random.default_rng(seed)
        self.projection = rng.normal(0.0, 1.0 / np.sqrt(len(STANDARD_AA)),
                                     size=(len(STANDARD_AA), dim))
        self.dim = dim
        self.max_residues = max_residues

    def encode(self, seqs: Sequence[str], batch_size: int = 256):
        max_len = min(self.max_residues, max(len(s) for s in seqs))
        n = len(seqs)
        residue = np.zeros((n, max_len, self.dim), dtype=np.float32)
        mask = np.zeros((n, max_len), dtype=bool)
        for i, seq in enumerate(seqs):
            seq = seq[:max_len]
            idx = [STANDARD_AA.index(aa) for aa in seq]
            vec = self.projection[idx]
            rng = np.random.default_rng(int(hashlib.sha1(seq.encode()).hexdigest()[:8], 16))
            residue[i, : len(seq)] = vec + rng.normal(0, 0.05, size=vec.shape)
            mask[i, : len(seq)] = True
        mean = (residue * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
        return residue, mask, mean.astype(np.float32)


class FairESMEncoder:
    name = "fair-esm"

    def __init__(self, device, model_name: str = "esm2_t12_35M_UR50D",
                 repr_layer: int = 12, max_residues: int = 512,
                 weights: str | None = None) -> None:
        import argparse

        import esm  # type: ignore
        import torch

        # fair-esm saves its checkpoints as a dict holding an argparse.Namespace, and
        # torch >= 2.6 loads with weights_only=True by default. The first call downloads
        # and works; every later call reads the hub cache and dies with
        # "Unsupported global: GLOBAL argparse.Namespace". That asymmetry is invisible
        # until something runs predict.py twice in one kernel - e.g. pilot then full run.
        allow = getattr(getattr(torch, "serialization", None), "add_safe_globals", None)
        if allow is not None:
            try:
                allow([argparse.Namespace])
            except Exception:  # pragma: no cover - older/newer torch without support
                pass

        self.torch = torch
        if weights:
            self.model, self.alphabet = esm.pretrained.load_model_and_alphabet_local(weights)
        else:
            loader = getattr(esm.pretrained, model_name, None)
            if loader is None:
                raise ValueError(f"fair-esm has no loader {model_name!r}")
            self.model, self.alphabet = loader()
        self.model.eval().to(device)
        self.device = device
        self.repr_layer = repr_layer
        self.max_residues = max_residues
        self.batch_converter = self.alphabet.get_batch_converter()
        self.dim = int(getattr(self.model, "embed_dim", 480))

    def encode(self, seqs: Sequence[str], batch_size: int = 32):
        torch = self.torch
        max_len = min(self.max_residues, max(len(s) for s in seqs))
        n = len(seqs)
        residue = np.zeros((n, max_len, self.dim), dtype=np.float32)
        mask = np.zeros((n, max_len), dtype=bool)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                chunk = seqs[start: start + batch_size]
                _, _, tokens = self.batch_converter(
                    [(str(i), s) for i, s in enumerate(chunk)]
                )
                tokens = tokens[:, : max_len + 2].to(self.device)
                out = self.model(tokens, repr_layers=[self.repr_layer],
                                 return_contacts=False)
                rep = out["representations"][self.repr_layer]
                for i, seq in enumerate(chunk):
                    length = min(len(seq), max_len)
                    residue[start + i, :length] = rep[i, 1: length + 1].float().cpu().numpy()
                    mask[start + i, :length] = True
        mean = (residue * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
        return residue, mask, mean.astype(np.float32)


class HFEncoder:
    name = "transformers"

    def __init__(self, device, hf_model_id: str = "facebook/esm2_t12_35M_UR50D",
                 repr_layer: int = 12, max_residues: int = 512,
                 local_files_only: bool = False) -> None:
        from transformers import AutoModel, AutoTokenizer
        import torch

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_id,
                                                       local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(hf_model_id,
                                               local_files_only=local_files_only
                                               ).eval().to(device)
        self.device = device
        self.repr_layer = repr_layer
        self.max_residues = max_residues
        self.dim = int(self.model.config.hidden_size)

    def encode(self, seqs: Sequence[str], batch_size: int = 32):
        torch = self.torch
        max_len = min(self.max_residues, max(len(s) for s in seqs))
        n = len(seqs)
        residue = np.zeros((n, max_len, self.dim), dtype=np.float32)
        mask = np.zeros((n, max_len), dtype=bool)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                chunk = seqs[start: start + batch_size]
                batch = self.tokenizer(list(chunk), return_tensors="pt", padding=True,
                                       truncation=True, max_length=max_len + 2)
                batch = {k: v.to(self.device) for k, v in batch.items()}
                out = self.model(**batch, output_hidden_states=True)
                hidden = out.hidden_states[self.repr_layer]
                for i, seq in enumerate(chunk):
                    length = min(len(seq), max_len)
                    residue[start + i, :length] = hidden[i, 1: length + 1].float().cpu().numpy()
                    mask[start + i, :length] = True
        mean = (residue * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
        return residue, mask, mean.astype(np.float32)


def resolve_device(spec: str):
    import torch

    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def build_encoder(backend: str, device, *, model_name: str = "esm2_t12_35M_UR50D",
                  hf_model_id: str = "facebook/esm2_t12_35M_UR50D",
                  repr_layer: int = 12, max_residues: int = 512,
                  weights: str | None = None):
    if backend == "auto":
        import importlib.util

        backend = "fair-esm" if importlib.util.find_spec("esm") is not None else \
                  ("transformers" if importlib.util.find_spec("transformers") is not None
                   else "mock")
    if backend == "fair-esm":
        return FairESMEncoder(device, model_name=model_name, repr_layer=repr_layer,
                              max_residues=max_residues, weights=weights)
    if backend == "transformers":
        return HFEncoder(device, hf_model_id=hf_model_id, repr_layer=repr_layer,
                         max_residues=max_residues)
    if backend == "mock":
        return MockEncoder(max_residues=max_residues)
    raise ValueError(f"unknown backend {backend!r}")


def esm_checkpoint_path(weights_dir: str | Path, model_name: str = "esm2_t12_35M_UR50D"):
    """Local ESM weights if present, else None (fair-esm then downloads them)."""
    candidate = Path(weights_dir).expanduser() / f"{model_name}.pt"
    return str(candidate) if candidate.exists() else None
