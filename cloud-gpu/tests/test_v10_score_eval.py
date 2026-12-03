"""End-to-end test of the v10 scoring path against a synthetic leanrea workdir.

The scoring function reads four things written by code this repo does not own: the trainer's
score archive, the feature archive that carries the negative pools, the split layout, and the
1%-FPR operating rule. Every one of those was wrong on the first draft (wrong npz keys,
wrong split path, numpy-quantile threshold instead of the paper's ordinal rule), and each
failure was silent rather than loud. This test runs the real function on a real layout.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
JOB = ROOT / "cloud-gpu" / "jobs" / "v10_lora_arm.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("v10_lora_arm_test", JOB)
    m = importlib.util.module_from_spec(spec)
    sys.modules["v10_lora_arm_test"] = m
    spec.loader.exec_module(m)
    return m


def _workdir(tmp_path: Path, n_pos=40, n_hard=40, n_bg=60):
    """Build the minimum a leanrea run leaves behind, in its real on-disk layout."""
    work = tmp_path / "work"
    (work / "model").mkdir(parents=True)
    (work / "features").mkdir()
    rng = np.random.default_rng(7)
    labels = np.array([1] * n_pos + [0] * n_hard + [0] * n_bg)
    layers = np.array(["bacterial_amp"] * n_pos + ["hard_negative"] * n_hard
                      + ["negative_background"] * n_bg)
    ids = np.array([f"s{i:05d}" for i in range(len(labels))])
    seqs = np.array(["ACDEFGHIKL"[:5 + (i % 6)] for i in range(len(labels))])
    probs = np.concatenate([rng.uniform(0.75, 0.99, n_pos),
                            rng.uniform(0.20, 0.60, n_hard),
                            rng.uniform(0.00, 0.15, n_bg)])
    np.savez(work / "model" / "M3_scores.npz", test_ensemble=probs, test_labels=labels,
             test_seq_ids=ids, test_clusters=np.zeros(len(labels), dtype=int),
             test_scores=np.vstack([probs, probs]))
    np.savez(work / "features" / "test_feat.npz", layers=layers, seqs=seqs, seq_ids=ids,
             residue=np.zeros((len(labels), 3, 4)), mask=np.zeros((len(labels), 3)),
             mean=np.zeros((len(labels), 4)), physio=np.zeros((len(labels), 2)),
             physio_names=np.array(["a", "b"]), labels=labels,
             clusters=np.zeros(len(labels), dtype=int))
    return work, labels, probs


def test_score_and_evaluate_produces_the_three_denominators(mod, tmp_path):
    work, labels, probs = _workdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    res = mod._score_and_evaluate(tmp_path, work, out, {}, tmp_path, smoke=False)["result"]

    assert res["n"]["mixed"] == 100
    assert res["n"]["matched_only"] == 40
    assert res["n"]["weak_only"] == 60
    # The synthetic scores separate cleanly, so every denominator should be high.
    for name in ("mixed", "matched_only", "weak_only"):
        assert res["sensitivity"][name] > 0.8
    assert res["primary_denominator"] == "matched_only"
    assert res["gate_b_passed"] is True

    csv_path = out / res["scores_csv"]
    assert csv_path.exists()
    lines = csv_path.read_bytes()  # gzip magic, not plain text
    assert lines[:2] == b"\x1f\x8b"


def test_score_rows_are_reordered_to_the_scored_order(mod, tmp_path):
    """The feature archive's row order is not the trainer's; the join must fix that."""
    work, labels, probs = _workdir(tmp_path, n_pos=10, n_hard=10, n_bg=10)
    feat = work / "features" / "test_feat.npz"
    with np.load(feat, allow_pickle=False) as f:
        blob = {k: f[k] for k in f.files}
    perm = np.arange(len(blob["labels"]))[::-1]         # reverse the archive
    for key in ("layers", "seqs", "seq_ids", "labels"):
        blob[key] = blob[key][perm]
    np.savez(feat, **blob)

    out = tmp_path / "out"
    out.mkdir()
    res = mod._score_and_evaluate(tmp_path, work, out, {}, tmp_path, smoke=False)["result"]
    # Same peptides, so the numbers must be identical despite the reshuffle.
    assert res["n"]["matched_only"] == 10
    assert res["sensitivity"]["matched_only"] > 0.8


def test_missing_score_archive_is_fatal(mod, tmp_path):
    work, *_ = _workdir(tmp_path)
    (work / "model" / "M3_scores.npz").unlink()
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(RuntimeError, match="no scores"):
        mod._score_and_evaluate(tmp_path, work, out, {}, tmp_path, smoke=False)


def test_sens_at_fpr_matches_the_paper_rule(mod):
    """Budget of one false positive on 100 negatives -> threshold above the top negative."""
    y = np.array([1] * 5 + [0] * 100)
    s = np.array([0.9] * 5 + [0.5] * 100)
    assert mod._sens_at_fpr(y, s) == 1.0
    s2 = np.array([0.4] * 5 + [0.5] * 100)
    assert mod._sens_at_fpr(y, s2) == 0.0
