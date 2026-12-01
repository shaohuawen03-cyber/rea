"""Tests for the three-denominator FPR reporting that v7 introduces.

The point these pin down: a sensitivity number is meaningless unless the pool its
threshold was derived from is the same pool its FPR is measured on. v6 derived the
threshold from the mixed pool and reported the mixture's sensitivity, which is
internally consistent but says nothing about the hard negatives - and on those the
attained FPR was roughly 1.7x the stated budget.
"""
from __future__ import annotations

import numpy as np
import pytest


def sens_at(pos, neg, target_fpr):
    thr = float(np.quantile(neg, 1 - target_fpr))
    return float((pos >= thr).mean()), float((neg >= thr).mean())


def test_mixed_threshold_understates_fpr_on_hard_negatives():
    rng = np.random.default_rng(5)
    pos = rng.beta(5, 3, 4423)
    weak = rng.beta(2, 5, 5633)
    mat = rng.beta(4, 5, 4422)
    mixed = np.r_[weak, mat]

    _, fpr_mixed = sens_at(pos, mixed, 0.01)
    # The threshold belongs to the mixture, so it hits 1% there by construction.
    assert fpr_mixed == pytest.approx(0.01, abs=0.002)

    # Applied to the hard negatives alone, that same threshold spends well over budget.
    thr = float(np.quantile(mixed, 0.99))
    fpr_on_matched = float((mat >= thr).mean())
    assert fpr_on_matched > 0.01 * 1.3, (
        "if this ever stops holding, the v6 mixed denominator is no longer the "
        "flattering choice and the caveat can be revisited")


def test_per_pool_threshold_honours_its_own_budget():
    rng = np.random.default_rng(9)
    pos = rng.beta(5, 3, 1000)
    for neg in (rng.beta(2, 5, 3000), rng.beta(4, 5, 3000)):
        sens, fpr = sens_at(pos, neg, 0.01)
        assert fpr <= 0.01 + 1e-9
        assert 0 <= sens <= 1


def test_matched_only_never_exceeds_mixed_when_matched_is_harder():
    """A harder negative pool cannot make the task easier at a fixed FPR budget."""
    rng = np.random.default_rng(11)
    pos = rng.beta(5, 3, 4423)
    weak = rng.beta(2, 5, 5633)      # easy negatives
    mat = rng.beta(4, 5, 4422)       # harder: closer to the positives
    s_mixed, _ = sens_at(pos, np.r_[weak, mat], 0.01)
    s_mat, _ = sens_at(pos, mat, 0.01)
    assert s_mixed > s_mat, "the easy layer must be inflating the mixed number"
