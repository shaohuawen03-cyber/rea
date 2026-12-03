"""LoRA on the frozen ESM-2 backbone: the last untested explanation.

Every prior arm held the backbone frozen. v6 excluded head capacity, v7 the checkpoint
selection rule, v8 the representation size and layer, v9 the residue-level fusion. That
leaves exactly one standing explanation for the ~0.40 boundary at 1% FPR: *the backbone was
never allowed to move*. This module is the smallest honest test of it.

Why LoRA and not full fine-tuning: a 35M backbone fully unrolled at 60 epochs x 5 folds x
3 seeds is ~45 GPU-hours, more than the weekly allowance, and it would confound "the
backbone can learn" with "35M parameters got 60 epochs of updates". LoRA leaves the
pretrained weights intact and adds a low-rank correction to the attention projections, so a
difference is attributable to the backbone's *capacity to adapt* rather than to a wholesale
re-fit.

Where the adapter goes: on `q_proj`/`v_proj` of every transformer layer. That is the same
choice the original LoRA paper made for attention, and it keeps the parameter count small
enough that a null result cannot be blamed on "not enough trainable capacity".

What must NOT change: the evaluation path. The features are still produced by the same
`FairESMEncoder` code path, the same 35 biophysical descriptors, the same three
denominators. If the adapter helps, it must help on `matched_only`, the strict one.

Caveat that this module does not resolve, recorded here so it cannot be forgotten: with the
backbone trainable, features can no longer be cached per peptide. Every epoch re-encodes the
batch. That is ~10x the compute of a frozen run and is why this is one arm and not a sweep.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class LoraConfig:
    """LoRA hyper-parameters. Fixed before the run; not tuned on the test fold."""

    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    #: Attention projections to adapt. ESM-2 names them q_proj/k_proj/v_proj/out_proj;
    #: adapting q and v only is the setting that keeps the parameter count honest.
    targets: tuple[str, ...] = ("q_proj", "v_proj")

    @property
    def scaling(self) -> float:
        """alpha / rank, the factor LoRA applies to the low-rank update."""
        return self.alpha / self.rank


class LoraLinear(nn.Module):
    """A frozen Linear plus a trainable rank-r correction.

    ``out = W x + (alpha/r) * B(A x)`` where ``W`` is frozen and ``B`` is zero-initialised,
    so the model is *exactly* the pretrained model at step 0. That property matters for the
    thesis: it means any change in the metric is caused by the adaptation, not by a random
    perturbation of a working backbone.
    """

    def __init__(self, base: nn.Linear, cfg: LoraConfig) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoraLinear needs nn.Linear, got {type(base).__name__}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = cfg.rank
        self.scaling = cfg.scaling
        self.lora_A = nn.Parameter(torch.empty(cfg.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, cfg.rank))
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        # kaiming for A, zeros for B: the product is zero at init, so step 0 == pretrained
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return out + self.scaling * delta

    def extra_repr(self) -> str:
        return f"rank={self.rank}, scaling={self.scaling:.3f}"


def inject_lora(model: nn.Module, cfg: LoraConfig) -> list[str]:
    """Replace every targeted attention projection in-place. Returns the adapted names.

    The returned list is what the report records; a run that silently adapted nothing would
    otherwise look identical to a successful one until the numbers came back unchanged.
    """
    adapted: list[str] = []
    for module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            short = child_name.split(".")[-1]
            if short not in cfg.targets:
                continue
            if not isinstance(child, nn.Linear):
                continue
            setattr(module, child_name, LoraLinear(child, cfg))
            adapted.append(f"{module_name}.{child_name}")
    return adapted


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Only the adapter tensors - what the optimiser is allowed to see."""
    return [p for n, p in model.named_parameters() if "lora_" in n]


def trainable_summary(model: nn.Module) -> dict:
    """Counts for the report, so "we fine-tuned the backbone" is checkable.

    ``trainable_share`` is the number a reader should look at: if it were ~1.0 the run would
    be full fine-tuning wearing a LoRA label.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora = sum(p.numel() for p in lora_parameters(model))
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "lora_params": int(lora),
        "trainable_share": round(trainable / total, 6) if total else 0.0,
    }


def freeze_except_lora(model: nn.Module) -> None:
    """Freeze everything that is not an adapter. Call after inject_lora."""
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name)
