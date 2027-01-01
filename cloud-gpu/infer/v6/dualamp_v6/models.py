"""Torch model zoo for the released v6 checkpoints: M1, M2, M3.

Vendored from leanrea's ``dualamp_lite/models.py``. Only the three architectures that
were actually trained and released are kept; M4/M5/M0 are dropped because no released
checkpoint uses them and carrying dead code into a reproducibility package is a
liability, not a service.

Contract shared by all three (this is what the checkpoint expects, no more):

    residue  (B, L, 480) float   ESM-2 t12 final-layer states, CLS/EOS stripped
    mask     (B, L)      bool    True for real residues
    physio   (B, 35)     float   standardised biophysical block

    -> single logit per peptide

Two details that are easy to get wrong and that this file preserves:

* ``masked_max`` uses the dtype minimum as the fill, so an all-padding row would
  return that sentinel; it is zeroed afterwards. With L>=1 guaranteed upstream this
  never fires, but the guard stays because silent -3.4e38 inputs to a GELU produce
  exactly the kind of NaN that looks like a data problem for a week.
* BatchNorm1d in ``MultiScaleCNN`` runs in eval mode only. In train mode a batch of
  one peptide would raise, and a batch of few would corrupt the running statistics -
  which is why ``runner.py`` calls ``model.eval()`` unconditionally.

Note that M1 and M2 deliberately take ``n_physio = 0``: they were trained without the
biophysical branch, and the checkpoint's stored ``n_physio`` is ignored for them.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i + 1 for i, aa in enumerate(STANDARD_AA)}  # 0 = padding


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """x: (B, L, C), mask: (B, L) -> (B, C)."""
    neg = torch.finfo(x.dtype).min
    x = x.masked_fill(~mask.unsqueeze(-1), neg)
    out = x.max(dim=1).values
    return out.masked_fill(~mask.any(dim=1, keepdim=True), 0.0)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(1) / weights.sum(1).clamp_min(1.0)


class MultiScaleCNN(nn.Module):
    """k = 3/5/7 convolutions over residue states -> 128-d motif vector."""

    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = 128,
                 kernels: Sequence[int] = (3, 5, 7), dropout: float = 0.1) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv1d(in_dim, hidden, kernel_size=k, padding=k // 2) for k in kernels
        )
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in kernels)
        self.proj = nn.Linear(hidden * len(kernels), out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, residue: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = residue.transpose(1, 2)  # (B, D, L)
        pooled = []
        for conv, norm in zip(self.convs, self.norms):
            z = F.gelu(norm(conv(h)))  # (B, hidden, L)
            z = z.transpose(1, 2)      # (B, L, hidden)
            pooled.append(masked_max(z, mask))
        return self.dropout(F.gelu(self.proj(torch.cat(pooled, dim=-1))))


class PhysioEncoder(nn.Module):
    """Biophysical priors -> 64-d embedding (no BatchNorm: F is small and noisy)."""

    def __init__(self, in_dim: int, out_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, physio: torch.Tensor) -> torch.Tensor:
        return self.net(physio)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# --------------------------------------------------------------------------- #
# peptide models
# --------------------------------------------------------------------------- #


class MeanPoolMLP(nn.Module):
    """M1 - ESM-2 masked-mean + shallow MLP (the honest baseline)."""

    def __init__(self, embed_dim: int = 480, n_physio: int = 0, hidden: int = 256,
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.use_physio = n_physio > 0
        self.physio = PhysioEncoder(n_physio, 64, dropout) if self.use_physio else None
        in_dim = embed_dim + (64 if self.use_physio else 0)
        self.head = MLPHead(in_dim, hidden, dropout)

    def forward(self, residue, mask, physio, mean=None):
        if mean is None:
            mean = masked_mean(residue, mask)
        x = mean
        if self.use_physio:
            x = torch.cat([x, self.physio(physio)], dim=-1)
        return self.head(x)


class ResidueCNN(nn.Module):
    """M2 - ESM-2 residue states + multi-scale CNN (no biophysical branch)."""

    def __init__(self, embed_dim: int = 480, n_physio: int = 0, cnn_dim: int = 128,
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.use_physio = n_physio > 0
        self.cnn = MultiScaleCNN(embed_dim, hidden=64, out_dim=cnn_dim, dropout=dropout * 0.5)
        self.head = MLPHead(cnn_dim, 64, dropout)

    def forward(self, residue, mask, physio, mean=None):
        return self.head(self.cnn(residue, mask))


class ConcatDual(nn.Module):
    """M3 - the main model: 128-d CNN branch + 64-d biophys branch -> MLP.

    Concat is deliberate: stable, cheap, and ablatable (``use_physio=False`` gives the
    "M3 minus biophysical priors" arm that must be compared before claiming the dual
    branch helps).
    """

    def __init__(self, embed_dim: int = 480, n_physio: int = 35, cnn_dim: int = 128,
                 physio_dim: int = 64, dropout: float = 0.3, use_physio: bool = True) -> None:
        super().__init__()
        self.use_physio = use_physio and n_physio > 0
        self.cnn = MultiScaleCNN(embed_dim, hidden=64, out_dim=cnn_dim, dropout=dropout * 0.5)
        self.physio = PhysioEncoder(n_physio, physio_dim, dropout) if self.use_physio else None
        fused = cnn_dim + (physio_dim if self.use_physio else 0)
        self.fusion_dim = fused
        self.head = MLPHead(fused, 64, dropout)

    def forward(self, residue, mask, physio, mean=None):
        parts = [self.cnn(residue, mask)]
        if self.use_physio:
            parts.append(self.physio(physio))
        return self.head(torch.cat(parts, dim=-1))


def build_model(name: str, embed_dim: int = 480, n_physio: int = 35,
                dropout: float = 0.3) -> nn.Module:
    """Instantiate a released architecture.

    ``n_physio`` comes from the checkpoint, but is only *used* by M3. M1 and M2 were
    trained without the biophysical branch; passing 35 to them would build a module
    whose state_dict does not match the file.
    """
    name = name.upper()
    if name == "M1":
        return MeanPoolMLP(embed_dim=embed_dim, n_physio=0, dropout=dropout)
    if name == "M2":
        return ResidueCNN(embed_dim=embed_dim, n_physio=0, dropout=dropout)
    if name == "M3":
        return ConcatDual(embed_dim=embed_dim, n_physio=n_physio, dropout=dropout,
                          use_physio=True)
    raise ValueError(
        f"unknown model {name!r}; this package ships inference for M1, M2, M3 only"
    )


TORCH_MODELS = ("M1", "M2", "M3")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
