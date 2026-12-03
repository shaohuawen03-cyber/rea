"""Tests for the thesis number audit.

The audit exists because the same denominator mix-up was found by hand in four chapters.
A hand-check does not stop the fifth. These tests make sure the audit fails when it should,
so that its green result is worth something.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
AUDIT = REPO / "cloud-gpu/scripts/audit_thesis_numbers.py"


def _load():
    spec = importlib.util.spec_from_file_location("audit_thesis_numbers", AUDIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dig_walks_nested_dicts_and_stops_at_missing():
    mod = _load()
    obj = {"a": {"b": {"c": 1.0}}}
    assert mod.dig(obj, ("a", "b", "c")) == 1.0
    assert mod.dig(obj, ("a", "b", "d")) is None
    assert mod.dig(obj, ("a", "x", "c")) is None
    assert mod.dig({"a": None}, ("a", "b")) is None


def test_audit_passes_on_the_current_tree():
    mod = _load()
    problems, checked = mod.run()
    assert problems == []
    assert checked >= 15


def test_a_wrong_value_fails_the_audit(monkeypatch):
    """Tamper with one expected value: the audit must notice, not shrug."""
    mod = _load()
    claim, path, jpath, expected, tol, quoters = mod.CLAIMS[0]
    tampered = [("bogus", path, jpath, expected + 0.01, tol, quoters)] + list(mod.CLAIMS[1:])
    monkeypatch.setattr(mod, "CLAIMS", tampered)
    problems, _checked = mod.run()
    assert any(p.startswith("bogus") for p in problems)


def test_a_denominator_slot_is_per_denominator(monkeypatch, capsys):
    """matched_only and mixed for the same model must be separate registry entries.

    This is the exact bug the audit was written for: one table row held v6's mixed value
    next to v8's matched_only value. If the registry ever collapsed the two into one claim,
    that row would pass.
    """
    mod = _load()
    by_model = {}
    for claim, path, jpath, expected, _tol, _q in mod.CLAIMS:
        if jpath[-1] in ("matched_only", "mixed") and path.name.endswith(
                "arm_A_v7_arm_A_report.json"):
            by_model.setdefault(jpath[1], {})[jpath[-1]] = expected
    assert by_model["M3"] == {"mixed": 0.4072, "matched_only": 0.3746}
    assert by_model["M3"]["mixed"] != by_model["M3"]["matched_only"]


def test_v6_must_not_silently_grow_a_matched_only_field(monkeypatch):
    """If v6 ever computes matched_only, three chapters become wrong; fail loudly."""
    mod = _load()
    real_load = mod.load
    fake = {"heldout": {"models": {"M3": {"sensitivity": {"matched_only": 0.5}}}}}

    def fake_load(path):
        if Path(path).name == "v6_report.json":
            return fake
        return real_load(path)

    monkeypatch.setattr(mod, "load", fake_load)
    problems: list[str] = []
    mod.check_v6_has_no_matched_only(problems)
    assert any("matched_only" in p for p in problems)


def test_c1_reproducibility_guard_fires_when_v7_drifts(monkeypatch):
    """4.12 claims C1 and v7 arm A agree bit for bit.

    That is a strong claim about determinism, and it is only true because the two runs are
    the same configuration. If a later report changes, the paragraph silently becomes false;
    this guard is what makes it fail loudly instead.
    """
    mod = _load()
    real_load = mod.load

    def fake_load(path):
        rep = real_load(path)
        if Path(path).name == "arm_A_v7_arm_A_report.json" and isinstance(rep, dict):
            rep = json.loads(json.dumps(rep))
            rep["models"]["M3"]["auroc"] = 0.9
        return rep

    monkeypatch.setattr(mod, "load", fake_load)
    problems: list[str] = []
    mod.check_c1_reproduces_v7(problems)
    assert any("reproducibility broken for M3" in p for p in problems)


def test_integer_claims_match_thousands_separators():
    """Parameter counts appear as 537,927 in prose; the audit must look for that form."""
    mod = _load()
    problems, _checked = mod.run()
    assert not any("M6_CONCAT params" in p for p in problems)
