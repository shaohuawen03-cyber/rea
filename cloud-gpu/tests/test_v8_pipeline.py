"""Regression tests for the three failures that would have silently broken v8.

Each of these was found by hand while preparing the v8 run. They are pinned here because
all three fail *quietly*: a wrong status reports a live kernel as dead, a wrong kernel ref
polls nothing until the timeout, and a misaligned score file produces a plausible number
for an experiment that never happened.

Run: python -m pytest cloud-gpu/tests/test_v8_pipeline.py -q
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
GPU_CTL = REPO / "cloud-gpu/scripts/gpu_ctl.py"
COMPARE = REPO / "cloud-gpu/scripts/v8_arm_compare.py"
QUEUE = REPO / "cloud-gpu/jobs/queue.json"


# --------------------------------------------------------------------------- #
# 1. kernel_ref resolution: a poll job must be able to name another job's kernel
# --------------------------------------------------------------------------- #

def _kernel_ref_resolver():
    """Extract gpu_ctl's kernel-ref logic and expose it as a callable.

    Importing gpu_ctl would pull in the Kaggle SDK, and the logic under test is five
    lines of pure string handling. Extracting it keeps the test hermetic while still
    testing the shipped source rather than a copy of it.
    """
    src = GPU_CTL.read_text(encoding="utf-8")
    start = src.index('    target = str(job.get("target_kernel_slug")')
    tail = 'kernel_ref = f"{username}/{slug}"'
    end = src.index(tail, start) + len(tail)
    # de-indent one level so the block can be exec'd at module scope
    chunk = "\n".join(line[4:] if line.startswith("    ") else line
                      for line in src[start:end].splitlines())

    def resolve(job: dict, mode: str, username: str = "someone") -> str:
        ns = {"re": re, "json": json, "job": job, "mode": mode,
              "username": username, "kernel_ref": None}
        exec(compile(chunk, "<gpu_ctl-kernel-ref>", "exec"), ns)  # noqa: S102
        return ns["kernel_ref"]

    return resolve


def test_run_job_resolves_to_its_own_slug():
    resolve = _kernel_ref_resolver()
    assert resolve({"id": "v8-e1-20261202",
                    "kernel_slug": "v8-e1-20261202"}, "run") == "someone/v8-e1-20261202"


def test_poll_job_can_target_the_run_kernel():
    """relay_submit.sh forces kernel_slug == job id, so a poll needs target_kernel_slug.

    Without this the status job reported on '<run-id>-s1', a kernel that never existed,
    and the poll loop sat there until its timeout.
    """
    resolve = _kernel_ref_resolver()
    ref = resolve({"id": "v8-e1-20261202-s3", "kernel_slug": "v8-e1-20261202-s3",
                   "target_kernel_slug": "v8-e1-20261202"}, "status")
    assert ref == "someone/v8-e1-20261202"


def test_run_job_may_not_target_another_kernel():
    """A run job pointing elsewhere is how one job overwrote another's kernel."""
    resolve = _kernel_ref_resolver()
    with pytest.raises(RuntimeError, match="target_kernel_slug"):
        resolve({"id": "x", "kernel_slug": "x", "target_kernel_slug": "other"}, "run")


def test_slugs_are_sanitised():
    resolve = _kernel_ref_resolver()
    assert resolve({"id": "j", "kernel_slug": "V8_E1.Weird"},
                   "status") == "someone/v8-e1-weird"


# --------------------------------------------------------------------------- #
# 2. queue bookkeeping: a live kernel must never be recorded as superseded
# --------------------------------------------------------------------------- #

def test_no_v8_run_job_is_marked_superseded():
    """A run job that reached 'pushed_async' has a live kernel on Kaggle.

    'superseded' means 'do not run this', and applying it to a live run is how a run
    disappears from view. Only poll jobs may be retired that way.
    """
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    offenders = [
        j["id"] for j in queue["jobs"]
        if j["id"].startswith("v8-")
        and j.get("mode") == "run"
        and j.get("status") == "superseded"
        and j.get("finished_at_utc")  # it was actually dispatched
    ]
    assert not offenders, f"live v8 run job(s) marked superseded: {offenders}"


def test_every_v8_job_has_a_unique_slug():
    """Two jobs sharing a slug overwrite each other's kernel - it has happened before."""
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    slugs = [j.get("kernel_slug") for j in queue["jobs"] if j["id"].startswith("v8-")]
    slugs = [s for s in slugs if s]
    assert len(slugs) == len(set(slugs)), "duplicate kernel_slug among v8 jobs"


def test_evidence_bundle_id_is_consistent():
    """A single mistyped character here fails the download hash check hours into a run."""
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    ids = {(j.get("env") or {}).get("EVIDENCE_AUDIT_ID") for j in queue["jobs"]
           if (j.get("env") or {}).get("EVIDENCE_AUDIT_ID")}
    assert len(ids) == 1, f"more than one EVIDENCE_AUDIT_ID in the queue: {ids}"


# --------------------------------------------------------------------------- #
# 3. score transport and the paired comparison
# --------------------------------------------------------------------------- #

def _compare_module():
    spec = importlib.util.spec_from_file_location("v8_arm_compare", COMPARE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v8_arm_compare"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_auroc_matches_sklearn_including_ties():
    """The comparison's own AUROC must not drift: it is used for every reported delta."""
    from sklearn.metrics import roc_auc_score

    mod = _compare_module()
    rng = np.random.default_rng(7)
    for trial in range(120):
        n = int(rng.integers(30, 200))
        y = rng.integers(0, 2, n)
        if len(np.unique(y)) < 2:
            continue
        s = rng.random(n)
        if trial % 3 == 0:
            s = np.round(s, 1)  # heavy ties
        assert mod.auroc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_sensitivity_at_fpr_respects_the_budget():
    """Never report a sensitivity whose threshold actually exceeds the FPR budget."""
    mod = _compare_module()
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(100, 600))
        y = rng.integers(0, 2, n)
        if len(np.unique(y)) < 2:
            continue
        s = rng.random(n)
        val = mod.sensitivity_at_fpr(y, s, 0.01)
        if not np.isfinite(val):
            continue
        neg, pos = s[y == 0], s[y == 1]
        allowed = int(np.floor(0.01 * neg.size))
        if allowed <= 0:
            continue
        thr = np.nextafter(np.sort(neg)[::-1][allowed], np.inf)
        assert (neg >= thr).mean() <= 0.01 + 1e-12
        assert val == pytest.approx((pos >= thr).mean())


def test_paired_bootstrap_is_exactly_zero_for_identical_arms():
    """Same scores twice must give delta 0 and a degenerate interval, not a small nonzero."""
    mod = _compare_module()
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    s = rng.random(400)
    out = mod.paired_bootstrap(y, s, s.copy(), mod.auroc, 200)
    assert out["delta"] == 0.0
    assert out["ci"] == [0.0, 0.0]


def test_paired_bootstrap_p_has_a_floor():
    """A bootstrap cannot resolve p below 1/(n+1); reporting 0.000 overstates it."""
    mod = _compare_module()
    rng = np.random.default_rng(5)
    y = np.r_[np.ones(200), np.zeros(200)].astype(int)
    good = np.r_[rng.uniform(0.6, 0.9, 200), rng.uniform(0.0, 0.4, 200)]
    bad = np.r_[rng.uniform(0.0, 0.4, 200), rng.uniform(0.6, 0.9, 200)]
    out = mod.paired_bootstrap(y, good, bad, mod.auroc, 500)
    assert out["p_two_sided"] >= 1 / 501
    assert out["p_two_sided"] <= 1.0


def test_compare_refuses_mismatched_arms(tmp_path):
    """Scoring different peptide sets and reporting a delta is the worst failure mode."""
    mod = _compare_module()
    a, b = tmp_path / "a.csv.gz", tmp_path / "b.csv.gz"
    import gzip

    header = "seq_id,label,layer,length,M3\n"
    with gzip.open(a, "wt", encoding="utf-8") as fh:
        fh.write(header)
        for i in range(10):
            fh.write(f"s{i},{i % 2},{'bacterial_amp' if i % 2 else 'hard_negative'},10,0.5\n")
    with gzip.open(b, "wt", encoding="utf-8") as fh:
        fh.write(header)
        for i in range(8):  # two peptides short
            fh.write(f"s{i},{i % 2},{'bacterial_amp' if i % 2 else 'hard_negative'},10,0.4\n")

    sys.argv = ["v8_arm_compare.py", str(a), str(b), "--n-boot", "10"]
    assert mod.main() == 3


def test_compare_refuses_arms_that_disagree_on_pools(tmp_path):
    """Same peptides, different pool assignment, must also be refused."""
    mod = _compare_module()
    import gzip

    header = "seq_id,label,layer,length,M3\n"
    a, b = tmp_path / "a.csv.gz", tmp_path / "b.csv.gz"
    with gzip.open(a, "wt", encoding="utf-8") as fh:
        fh.write(header)
        for i in range(10):
            fh.write(f"s{i},{i % 2},{'bacterial_amp' if i % 2 else 'hard_negative'},10,0.5\n")
    with gzip.open(b, "wt", encoding="utf-8") as fh:
        fh.write(header)
        for i in range(10):
            fh.write(f"s{i},{i % 2},{'bacterial_amp' if i % 2 else 'negative_background'},10,0.4\n")

    sys.argv = ["v8_arm_compare.py", str(a), str(b), "--n-boot", "10"]
    assert mod.main() == 3


# --------------------------------------------------------------------------- #
# 4. the verdict reader: pre-registered branches must actually be reachable
# --------------------------------------------------------------------------- #

VERDICT = REPO / "cloud-gpu/scripts/v8_verdict.py"


def _verdict_report(arm, layer, matched, mixed, auroc=0.90, backend="fair-esm", dim=1280):
    return {
        "stage": "dualamp_v8_representation",
        "protocol": {"ran": [arm]},
        "arms": {arm: {
            "spec": {"label": "x", "repr_layer": layer, "embed_dim": dim},
            "status": "ok",
            "result": {
                "status": "OK",
                "feature_meta": {"backend": backend, "repr_layer": layer, "embed_dim": dim},
                "models": {m: {"auroc": auroc, "auroc_ci": [auroc - 0.01, auroc + 0.01],
                               "sensitivity": {"mixed": mixed, "matched_only": matched,
                                               "weak_only": 0.6},
                               "pauc_at_target_fpr": 0.7}
                           for m in ("M1", "M2", "M3")},
            },
        }},
    }


def _run_verdict(tmp_path, reports):
    import subprocess

    paths = []
    for i, rep in enumerate(reports):
        p = tmp_path / f"rep{i}.json"
        p.write_text(json.dumps(rep), encoding="utf-8")
        paths.append(str(p))
    out = tmp_path / "verdict.json"
    proc = subprocess.run([sys.executable, str(VERDICT), *paths, "--json", str(out)],
                          capture_output=True, text=True)
    return proc, json.loads(out.read_text()) if out.exists() else {}


def test_verdict_reads_the_nested_arm_path(tmp_path):
    """report['arms'][arm]['result']['models'] - dropping a level made every arm unevaluable.

    This is not hypothetical: the first draft of v8_verdict.py did exactly that and the
    verdict silently collapsed to NOT_EVALUABLE with no error.
    """
    proc, verdict = _run_verdict(tmp_path, [_verdict_report("E1", 33, 0.58, 0.62)])
    assert "NOT EVALUABLE" not in proc.stdout
    assert verdict["best_matched_only"] == pytest.approx(0.58)


@pytest.mark.parametrize("matched,expected", [
    (0.58, "PASS"),
    (0.49, "FAIL_BUT_IMPROVED"),
    (0.42, "FAIL"),
])
def test_verdict_reaches_every_pre_registered_branch(tmp_path, matched, expected):
    """All three written-down outcomes must be reachable, or the pre-registration is empty."""
    _, verdict = _run_verdict(tmp_path, [_verdict_report("E1", 33, matched, matched + 0.04)])
    assert verdict["verdict"] == expected


def test_verdict_judges_matched_only_not_mixed(tmp_path):
    """A run that only clears the bar in the mixed pool must still fail gate B."""
    _, verdict = _run_verdict(tmp_path, [_verdict_report("E1", 33, matched=0.50, mixed=0.80)])
    assert verdict["verdict"] == "FAIL_BUT_IMPROVED"
    assert verdict["best_matched_only"] == pytest.approx(0.50)


def test_verdict_flags_a_wrong_layer(tmp_path):
    proc, verdict = _run_verdict(tmp_path, [_verdict_report("E1", 12, 0.60, 0.64)])
    assert proc.returncode == 4
    assert any("layer 12" in p for p in verdict["problems"])


def test_verdict_flags_a_mock_backend(tmp_path):
    proc, verdict = _run_verdict(
        tmp_path, [_verdict_report("E1", 33, 0.60, 0.64, backend="mock")])
    assert proc.returncode == 4
    assert any("mock" in p for p in verdict["problems"])


def test_verdict_reports_the_layer_effect(tmp_path):
    _, verdict = _run_verdict(tmp_path, [
        _verdict_report("E1", 33, 0.46, 0.50),
        _verdict_report("E2", 24, 0.53, 0.57),
    ])
    assert verdict["layer_effect_E2_minus_E1"] == pytest.approx(0.07, abs=1e-6)


def test_verdict_does_not_claim_a_layer_it_did_not_test(tmp_path):
    """A one-arm result must not be summarised as 'at two layers'.

    This is a wording bug that survived the first pass: the branch-3 text was fixed in
    advance and said 'two layers, two scales' regardless of how many arms reported. The
    sentence is now built from the arms actually present.
    """
    _, verdict = _run_verdict(tmp_path, [_verdict_report("E1", 33, 0.40, 0.44)])
    claim = " ".join(verdict["may_claim"])
    assert "layer 33 only" in claim
    assert "layers 33, 24" not in claim
    assert verdict["layers_evaluated"] == ["33"]


def test_verdict_mentions_both_layers_when_both_ran(tmp_path):
    _, verdict = _run_verdict(tmp_path, [
        _verdict_report("E1", 33, 0.40, 0.44),
        _verdict_report("E2", 24, 0.41, 0.45),
    ])
    claim = " ".join(verdict["may_claim"])
    assert "layers 24, 33" in claim
    assert verdict["layers_evaluated"] == ["24", "33"]
