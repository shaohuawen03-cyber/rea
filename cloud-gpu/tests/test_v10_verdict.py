"""Tests for the v10 verdict rule and its paired bootstrap.

Both are the kind of code that fails silently: a verdict that reads the wrong key says
NOT_EVALUABLE, and a bootstrap that resamples the wrong unit returns a tight interval
around the wrong difference. These tests pin the behaviour with numbers whose answers can
be computed by hand.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "cloud-gpu" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    # dataclasses/inspect look the module up by name while it executes.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def verdict():
    return _load("v10_verdict")


def _scores(labels_layers, values):
    return {f"s{i}": (lab, layer, val) for i, ((lab, layer), val) in
            enumerate(zip(labels_layers, values))}


def test_paired_bootstrap_identical_models_give_zero(verdict):
    """The same scores twice must produce a zero difference with a zero-width-ish CI."""
    pairs = [(1, "bacterial_amp")] * 20 + [(0, "hard_negative")] * 20
    values = [0.9] * 20 + [0.1] * 20
    a = _scores(pairs, values)
    b = _scores(pairs, values)
    out = verdict.paired_bootstrap(a, b, n_boot=200)
    assert out["delta_matched"] == 0.0
    assert out["ci95"] == [0.0, 0.0]


def test_paired_bootstrap_detects_a_better_model(verdict):
    """A model that separates perfectly beats one that cannot, and the CI says so."""
    pairs = [(1, "bacterial_amp")] * 50 + [(0, "hard_negative")] * 50
    better = [0.95] * 50 + [0.05] * 50
    worse = [0.5] * 100
    out = verdict.paired_bootstrap(_scores(pairs, better), _scores(pairs, worse), n_boot=200)
    assert out["delta_matched"] > 0.5
    assert out["ci95"][0] > 0


def test_paired_bootstrap_uses_the_strict_pool_only(verdict):
    """Background negatives must not enter: that would change the denominator silently.

    100 strict negatives give an allowed false-positive budget of 1, so the operating rule
    can actually separate the two models. With a smaller pool the budget floors to zero and
    the threshold sits above every negative, which makes any two models look identical -
    that is the rule working, not a bug, but it makes a poor test of pooling.
    """
    strict = [(1, "bacterial_amp")] * 50 + [(0, "hard_negative")] * 100
    easy = [(0, "negative_background")] * 200
    vals_a = [0.9] * 50 + [0.5] * 100 + [0.99] * 200
    vals_b = [0.45] * 50 + [0.5] * 100 + [0.99] * 200
    out = verdict.paired_bootstrap(_scores(strict + easy, vals_a),
                                  _scores(strict + easy, vals_b), n_boot=100)
    assert out["n_paired"] == 150
    assert out["n_neg"] == 100          # the 200 easy negatives stayed out
    # A's positives clear the 0.5 threshold (budget of one); B's sit just under it. Scores
    # are kept away from the boundary: with tied values the strict rule puts the threshold
    # just above the negative stack and two different models can both score zero.
    assert out["delta_matched"] > 0


def test_verdict_reads_the_nested_result_models(verdict, tmp_path, monkeypatch, capsys):
    """The numbers live at result.models; a flat lookup would read as 'no data'."""
    import json

    report = {
        "status": "OK",
        "schedule": {"smoke": False},
        "result": {"scores_csv": "x.csv.gz",
                   "models": {"LORA_M3": {"auroc": 0.9,
                                          "sensitivity": {"matched_only": 0.3722,
                                                          "mixed": 0.41,
                                                          "weak_only": 0.56}}}},
    }
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report))
    out_json = tmp_path / "v.json"
    monkeypatch.setattr(sys, "argv",
                        ["v10_verdict.py", str(path), "--json", str(out_json)])
    assert verdict.main() == 0
    out = json.loads(out_json.read_text())
    assert out["verdict"] == "FAIL"
    assert out["margin_master"] == pytest.approx(-0.1778, abs=1e-4)
    assert out["problems"] == []


def test_smoke_report_cannot_produce_a_verdict(verdict, tmp_path, monkeypatch):
    """A smoke run that happens to look good must not be graded as an experiment."""
    import json

    report = {"status": "OK", "schedule": {"smoke": True},
              "result": {"scores_csv": "x", "models": {"LORA_M3": {
                  "sensitivity": {"matched_only": 0.99}}}}}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report))
    out_json = tmp_path / "v.json"
    monkeypatch.setattr(sys, "argv", ["v10_verdict.py", str(path), "--json", str(out_json)])
    verdict.main()
    out = json.loads(out_json.read_text())
    assert out["verdict"] == "SMOKE_ONLY"
    assert "any comparison to v6-v9" in out["may_not_claim"]


def test_missing_scores_are_reported_not_skipped(verdict, tmp_path, monkeypatch):
    """An arm without persisted per-peptide scores cannot be paired; say so."""
    import json

    report = {"status": "OK", "schedule": {"smoke": False},
              "result": {"models": {"LORA_M3": {
                  "sensitivity": {"matched_only": 0.40}}}}}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report))
    out_json = tmp_path / "v.json"
    monkeypatch.setattr(sys, "argv", ["v10_verdict.py", str(path), "--json", str(out_json)])
    verdict.main()
    out = json.loads(out_json.read_text())
    assert any("paired" in p for p in out["problems"])
