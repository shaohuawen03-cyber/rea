"""Pin the v9 decision rules.

The v9 report is only worth pre-registering if the reading of it is mechanical. These tests
fix the three things that decide the verdict - the threshold, the attribution margin, and
what may be claimed when the control is missing - plus the paired bootstrap's pairing rules,
because a mismatched pairing produces a confident number for a comparison that never
happened.

Run: python -m pytest cloud-gpu/tests/test_v9_verdict.py -q
"""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
VERDICT = REPO / "cloud-gpu/scripts/v9_verdict.py"


def load_verdict():
    spec = importlib.util.spec_from_file_location("v9_verdict", VERDICT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_report(arm: str, model: str, matched: float, use_attention: bool,
                backbone: str = "esm2_t12_35M_UR50D", backend: str = "fair-esm") -> dict:
    return {
        "stage": "dualamp_v9_fusion",
        "protocol": {"ran": [arm]},
        "arms": {arm: {
            "spec": {"model": model, "label": "test"},
            "status": "ok",
            "result": {
                "status": "OK",
                "backbone": {"model_name": backbone, "repr_layer": 12, "embed_dim": 480},
                "feature_meta": {"backend": backend, "repr_layer": 12, "embed_dim": 480},
                "model": {"class": "BiophysAttendsResidues", "fusion_dim": 320,
                          "use_attention": use_attention, "n_params": 1},
                "models": {model: {
                    "auroc": 0.90, "auroc_ci": [0.88, 0.92], "pauc_at_target_fpr": 0.67,
                    "sensitivity": {"matched_only": matched, "mixed": matched + 0.02,
                                    "weak_only": 0.55}}},
            },
        }},
    }


def write_scores(path: Path, ids, labels, layers, scores, column="S") -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(f"seq_id,label,layer,length,{column}\n")
        for i, sid in enumerate(ids):
            fh.write(f"{sid},{labels[i]},{layers[i]},20,{scores[i]:.6f}\n")
    return path


def run_verdict(tmp_path: Path, reports: list[dict], extra: list[str] | None = None):
    paths = []
    for i, rep in enumerate(reports):
        p = tmp_path / f"report{i}.json"
        p.write_text(json.dumps(rep), encoding="utf-8")
        paths.append(str(p))
    out = tmp_path / "out.json"
    mod = load_verdict()
    import sys
    argv = sys.argv
    sys.argv = ["v9_verdict.py", *paths, "--json", str(out), *(extra or [])]
    try:
        rc = mod.main()
    finally:
        sys.argv = argv
    return rc, json.loads(out.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# the pre-registered branches
# --------------------------------------------------------------------------- #


def test_pass_with_attribution_when_the_twin_lags_by_more_than_the_margin(tmp_path):
    rc, out = run_verdict(tmp_path, [make_report("M6", "M6", 0.58, True),
                                     make_report("M6_CONCAT", "M6_CONCAT", 0.50, False)])
    assert rc == 0
    assert out["verdict"] == "PASS_ATTRIBUTED"
    assert out["reading"] == 1
    assert out["attribution"] == pytest.approx(0.08)
    assert any("explains the gain" in c for c in out["may_claim"])


def test_pass_without_attribution_when_the_twin_is_within_the_margin(tmp_path):
    """0.56 vs 0.54 passes gate B but says nothing about attention itself."""
    rc, out = run_verdict(tmp_path, [make_report("M6", "M6", 0.56, True),
                                     make_report("M6_CONCAT", "M6_CONCAT", 0.54, False)])
    assert rc == 0
    assert out["verdict"] == "PASS_UNATTRIBUTED"
    assert out["reading"] == 2
    assert any("attention" in c and "not shown" in c for c in out["may_not_claim"])


def test_pass_without_a_control_credits_nothing_beyond_the_pass(tmp_path):
    """No M6_CONCAT means the arm differs from M3 in width too - so no attribution at all."""
    rc, out = run_verdict(tmp_path, [make_report("M6", "M6", 0.60, True)])
    assert rc == 0
    assert out["verdict"] == "PASS_UNATTRIBUTED"
    assert out["attribution"] is None
    assert any("wider head" in c for c in out["may_not_claim"])


@pytest.mark.parametrize("value,verdict,reading", [
    (0.47, "FAIL_BUT_IMPROVED", 3),
    (0.40, "FAIL", 4),
    (0.5499, "FAIL_BUT_IMPROVED", 3),
    (0.55, "PASS_UNATTRIBUTED", 2),
])
def test_threshold_boundary_is_exact(tmp_path, value, verdict, reading):
    """0.55 passes and 0.5499 does not; the boundary is not "close enough"."""
    rc, out = run_verdict(tmp_path, [make_report("M6", "M6", value, True)])
    assert rc == 0
    assert out["verdict"] == verdict
    assert out["reading"] == reading


def test_failing_arm_may_not_claim_the_fusion_is_the_limit(tmp_path):
    rc, out = run_verdict(tmp_path, [make_report("M6", "M6", 0.40, True)])
    assert out["verdict"] == "FAIL"
    assert any("limiting factor" in c for c in out["may_not_claim"])


# --------------------------------------------------------------------------- #
# provenance checks that void a number
# --------------------------------------------------------------------------- #


def test_wrong_backbone_is_a_protocol_problem(tmp_path):
    rc, out = run_verdict(tmp_path,
                          [make_report("M6", "M6", 0.60, True,
                                       backbone="esm2_t33_650M_UR50D")])
    assert rc == 4
    assert any("esm2_t12_35M" in p for p in out["problems"])


def test_mock_backend_is_a_protocol_problem(tmp_path):
    rc, out = run_verdict(tmp_path,
                          [make_report("M6", "M6", 0.60, True, backend="mock")])
    assert rc == 4
    assert any("fair-esm" in p for p in out["problems"])


def test_control_with_attention_switched_on_is_a_problem(tmp_path):
    """M6_CONCAT with use_attention=True is not the control it claims to be."""
    rc, out = run_verdict(tmp_path, [make_report("M6_CONCAT", "M6_CONCAT", 0.50, True),
                                     make_report("M6", "M6", 0.58, True)])
    assert rc == 4
    assert any("use_attention" in p for p in out["problems"])


def test_missing_m6_is_not_evaluable(tmp_path):
    rc, out = run_verdict(tmp_path, [make_report("M6_CONCAT", "M6_CONCAT", 0.50, False)])
    assert out["verdict"] == "NOT_EVALUABLE"
    assert rc == 4


# --------------------------------------------------------------------------- #
# paired bootstrap
# --------------------------------------------------------------------------- #


def _score_pack(n_pos=100, n_hard=150, n_weak=150, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array([f"s{i:05d}" for i in range(n_pos + n_hard + n_weak)])
    labels = np.array([1] * n_pos + [0] * (n_hard + n_weak), dtype=np.int8)
    layers = np.array(["bacterial_amp"] * n_pos + ["hard_negative"] * n_hard
                      + ["negative_background"] * n_weak)
    return ids, labels, layers, rng


def test_paired_bootstrap_recovers_a_planted_improvement(tmp_path):
    mod = load_verdict()
    ids, labels, layers, rng = _score_pack()
    base = rng.normal(0, 1, ids.size)
    better = base.copy()
    better[labels == 1] += 1.5          # only the positives move
    a = write_scores(tmp_path / "a.csv.gz", ids, labels, layers, base)
    b = write_scores(tmp_path / "b.csv.gz", ids, labels, layers, better)
    res = mod.paired_bootstrap(mod.read_scores(str(a)), mod.read_scores(str(b)),
                               "matched_only", n=400)
    assert res["point"] > 0
    assert res["ci"][0] > 0, "a planted improvement should not straddle zero"
    assert "identical order" in res["note"]


def test_paired_bootstrap_aligns_on_seq_id_not_file_order(tmp_path):
    """The same peptides in a different order must give the same point estimate."""
    mod = load_verdict()
    ids, labels, layers, rng = _score_pack()
    base = rng.normal(0, 1, ids.size)
    better = base.copy()
    better[labels == 1] += 1.0
    a = write_scores(tmp_path / "a.csv.gz", ids, labels, layers, base)
    b = write_scores(tmp_path / "b.csv.gz", ids, labels, layers, better)
    perm = rng.permutation(ids.size)
    b_shuffled = write_scores(tmp_path / "b2.csv.gz", ids[perm], labels[perm],
                              layers[perm], better[perm])
    first = mod.paired_bootstrap(mod.read_scores(str(a)), mod.read_scores(str(b)),
                                 "matched_only", n=200)
    second = mod.paired_bootstrap(mod.read_scores(str(a)), mod.read_scores(str(b_shuffled)),
                                  "matched_only", n=200)
    assert second["point"] == pytest.approx(first["point"], abs=1e-9)
    assert "reordered" in second["note"]


def test_paired_bootstrap_refuses_disjoint_files(tmp_path):
    mod = load_verdict()
    ids, labels, layers, rng = _score_pack()
    a = write_scores(tmp_path / "a.csv.gz", ids, labels, layers, rng.normal(size=ids.size))
    other = np.array([f"x{i}" for i in range(ids.size)])
    b = write_scores(tmp_path / "b.csv.gz", other, labels, layers, rng.normal(size=ids.size))
    with pytest.raises(ValueError):
        mod.paired_bootstrap(mod.read_scores(str(a)), mod.read_scores(str(b)), "matched_only")


def test_sensitivity_matches_the_audited_helper_when_it_is_available(tmp_path):
    """The local copy exists so the verdict runs without the leanrea checkout.

    If both are importable they must agree, otherwise the verdict and the arm report would
    disagree about the same scores.
    """
    mod = load_verdict()
    ids, labels, layers, rng = _score_pack(n_pos=80, n_hard=120, n_weak=100)
    s = rng.normal(size=ids.size)
    keep = (labels == 1) | (layers == "hard_negative")
    local = mod.sens_at_fpr(labels[keep], s[keep], 0.01)
    try:
        import sys
        sys.path.insert(0, str(REPO / "cloud-gpu"))
        from dualamp_lite.headmetrics import sensitivity_at_fpr  # type: ignore
    except Exception:  # noqa: BLE001
        pytest.skip("leanrea is not on the path in this environment")
    assert local == pytest.approx(float(sensitivity_at_fpr(labels[keep], s[keep], 0.01)),
                                  abs=1e-9)


# --------------------------------------------------------------------------- #
# score-file shapes: v9 writes one arm per file, v8 wrote three models per file
# --------------------------------------------------------------------------- #


def test_multi_column_file_needs_the_column_named(tmp_path):
    """A three-model file must be refused rather than silently paired on the wrong column."""
    mod = load_verdict()
    ids, labels, layers, rng = _score_pack(n_pos=40, n_hard=60, n_weak=40)
    path = tmp_path / "v8.csv.gz"
    import gzip
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("seq_id,label,layer,length,M1,M2,M3\n")
        for i, sid in enumerate(ids):
            fh.write(f"{sid},{labels[i]},{layers[i]},20,0.1,0.2,0.3\n")
    with pytest.raises(ValueError, match="name one"):
        mod.read_scores(str(path))
    got = mod.read_scores(str(path), "M3")
    assert got["column"] == "M3"
    assert got["score"][0] == pytest.approx(0.3)


def test_single_column_file_still_works_without_a_name(tmp_path):
    mod = load_verdict()
    ids, labels, layers, rng = _score_pack(n_pos=40, n_hard=60, n_weak=40)
    path = write_scores(tmp_path / "v9.csv.gz", ids, labels, layers, rng.normal(size=ids.size),
                        column="M6")
    got = mod.read_scores(str(path))
    assert got["column"] == "M6"


def test_smoke_run_can_never_pass_as_a_result(tmp_path):
    """The driver writes a combined report; a synthetic run must be rejected by the verdict.

    This is the contract between v8_train.py (V9_STAGE=v9) and this script: the combined
    report has one arm per experiment, each carrying its own ``result``. A report built from
    a smoke run carries status SMOKE_ONLY and backend mock, and both must surface as
    protocol problems - otherwise a plumbing test could be quoted as a finding.
    """
    import json
    mod = load_verdict()
    combined = {"stage": "dualamp_v9_fusion", "protocol": {"ran": ["M6"]},
                "arms": {"M6": {"spec": {"model": "M6"}, "status": "ok",
                                "result": {"status": "SMOKE_ONLY",
                                           "feature_meta": {"backend": "mock",
                                                            "repr_layer": 12, "embed_dim": 480},
                                           "backbone": {"model_name": "esm2_t12_35M_UR50D"},
                                           "model": {"class": "BiophysAttendsResidues",
                                                     "use_attention": True},
                                           "models": {"M6": {"auroc": 0.9,
                                                             "sensitivity": {"matched_only": 0.99}}}}}}}
    path = tmp_path / "combined.json"
    path.write_text(json.dumps(combined), encoding="utf-8")
    problems = mod.protocol_problems([json.loads(path.read_text())])
    assert any("SMOKE_ONLY" in p for p in problems)
    assert any("mock" in p for p in problems)
    # and the number itself must not be quoted anywhere in the outcome
    numbers = mod.arm_numbers(json.loads(path.read_text()))
    assert numbers["M6"]["matched_only"] == 0.99   # read, but flagged
