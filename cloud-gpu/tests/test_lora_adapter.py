"""Tests for the LoRA adapter added for the v10 (trainable-backbone) arm.

The adapter is small enough to look obviously correct and still be wrong in the two ways that
would silently invalidate the experiment: the model at step 0 differing from the pretrained
model, and a run that adapts nothing while reporting success.

Run: python -m pytest cloud-gpu/tests/test_lora_adapter.py -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[2]
MOD = REPO / "cloud-gpu/jobs/lora_adapter.py"


def _load():
    """Load the module and register it in sys.modules.

    Without the registration, ``@dataclass`` cannot resolve the defining module when it
    builds the class, and every test fails with an AttributeError that looks like a bug in
    the adapter rather than in the loader. The first version of this file did exactly that.
    """
    if "lora_adapter" in sys.modules:
        return sys.modules["lora_adapter"]
    spec = importlib.util.spec_from_file_location("lora_adapter", MOD)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lora_adapter"] = mod
    spec.loader.exec_module(mod)
    return mod


class Tiny(torch.nn.Module):
    """A miniature stand-in with the same child naming as ESM-2 attention blocks."""

    def __init__(self, dim: int = 16, layers: int = 2) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for _ in range(layers):
            block = torch.nn.Module()
            block.q_proj = torch.nn.Linear(dim, dim)
            block.k_proj = torch.nn.Linear(dim, dim)
            block.v_proj = torch.nn.Linear(dim, dim)
            block.out_proj = torch.nn.Linear(dim, dim)
            self.layers.append(block)

    def forward(self, x):
        for layer in self.layers:
            q, k, v = layer.q_proj(x), layer.k_proj(x), layer.v_proj(x)
            x = x + layer.out_proj(q * torch.sigmoid(k * v))
        return x


def test_step_zero_equals_the_pretrained_model():
    """B is zero-initialised, so injecting LoRA must not change any output.

    This is the property that makes the arm interpretable: any metric change is the
    adaptation, not a random perturbation.
    """
    mod = _load()
    torch.manual_seed(0)
    model = Tiny()
    x = torch.randn(4, 16)
    before = model(x).detach().clone()
    mod.inject_lora(model, mod.LoraConfig(rank=4))
    after = model(x).detach()
    assert torch.allclose(before, after, atol=1e-6), "LoRA changed the model at initialisation"


def test_only_targeted_projections_are_wrapped():
    mod = _load()
    model = Tiny()
    adapted = mod.inject_lora(model, mod.LoraConfig(rank=4, targets=("q_proj", "v_proj")))
    assert len(adapted) == 4, adapted          # 2 layers x (q, v)
    assert all(n.endswith(("q_proj", "v_proj")) for n in adapted)
    assert not any("k_proj" in n or "out_proj" in n for n in adapted)


def test_injection_that_matches_nothing_is_visible_in_the_return_value():
    """A silent no-op is the failure mode; the caller must be able to detect it."""
    mod = _load()
    model = Tiny()
    adapted = mod.inject_lora(model, mod.LoraConfig(rank=4, targets=("nonexistent",)))
    assert adapted == []


def test_trainable_share_is_small_and_clearly_not_full_finetuning():
    mod = _load()
    model = Tiny(dim=64, layers=4)
    mod.inject_lora(model, mod.LoraConfig(rank=4))
    mod.freeze_except_lora(model)
    summary = mod.trainable_summary(model)
    assert summary["lora_params"] > 0
    assert summary["trainable_params"] == summary["lora_params"], "something outside LoRA stayed trainable"
    assert summary["trainable_share"] < 0.25, summary


def test_base_weights_receive_no_gradient():
    mod = _load()
    torch.manual_seed(0)
    model = Tiny()
    mod.inject_lora(model, mod.LoraConfig(rank=4))
    mod.freeze_except_lora(model)
    model(torch.randn(3, 16)).sum().backward()
    base_grads = [p.grad for n, p in model.named_parameters() if "lora_" not in n]
    assert all(g is None for g in base_grads), "a frozen base weight accumulated a gradient"
    lora_grads = [p.grad for n, p in model.named_parameters() if "lora_" in n]
    assert any(g is not None and g.abs().sum() > 0 for g in lora_grads)


def test_scaling_matches_alpha_over_rank():
    mod = _load()
    cfg = mod.LoraConfig(rank=8, alpha=16.0)
    assert cfg.scaling == pytest.approx(2.0)
    layer = mod.LoraLinear(torch.nn.Linear(8, 8), cfg)
    assert layer.scaling == pytest.approx(2.0)


def test_rejects_a_non_linear_base():
    mod = _load()
    with pytest.raises(TypeError):
        mod.LoraLinear(torch.nn.Conv1d(3, 3, 3), mod.LoraConfig())
