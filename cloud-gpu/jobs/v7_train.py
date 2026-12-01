#!/usr/bin/env python3
"""DualAMP v7 - does head-of-curve checkpoint selection move gate B?

This job reuses the v6 data layer verbatim and changes exactly two things, both
declared in ``cloud-gpu/jobs/v7_training_protocol.md`` before any run:

  arm A ``repro``          bce loss, checkpoints chosen by validation AUROC (v6)
  arm B ``headsel``        bce loss, checkpoints chosen by sensitivity at 1% FPR
  arm C ``headsel_focal``  arm B plus focal loss (gamma=2, alpha=0.75)

Everything else - data, clusters, scaler, ESM-2 backbone, seeds, folds, epoch cap,
patience - is held fixed, so a difference between arms is attributable to the arm.

Two reporting changes matter as much as the training changes:

1. **Three FPR denominators, not one.** v6 computed sensitivity against the mixed
   negative pool (5,633 weak + 4,422 composition-matched). Because weak-background
   negatives score far lower, the 99th percentile of the mixture is set by the weak
   layer, so at that threshold the FPR *on the hard negatives* is well above 1% -
   the stated 1% FPR was not being honoured on the negatives that matter. v7 reports
   ``mixed`` (for bit-comparable continuity), ``matched_only`` (the honest one) and
   ``weak_only``.

2. **The selection trajectory is kept.** Every arm records the per-epoch validation
   sensitivity at target FPR alongside AUROC, so a reader can see whether the chosen
   checkpoint was in fact the best at the operating point instead of taking it on
   faith, and how much the two criteria disagree.

The leanrea changes are applied as a patch committed to this repository rather than
by cloning a modified fork, so the exact diff that produced a result is auditable and
the upstream pin stays at the v6 commit.

Env
---
  V7_ARMS              comma list from {A,B,C}          (default A,B)
  V7_EPOCHS, V7_FOLDS, V7_SEEDS
  V7_TARGET_FPR        the false-positive budget        (default 0.01)
  V7_FOCAL_GAMMA, V7_FOCAL_ALPHA
  V7_SMOKE             "1" for a reduced-plumbing run
  V7_OUT_DIR           output directory                 (default /kaggle/working)
  EVIDENCE_AUDIT_ID, REA_BRANCH, V6_IDENTITY, V6_INDEP_N
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

LEANREA = "https://github.com/hukeying85-ux/leanrea"
LEANREA_REV = "f610dc00b1aec3ab948a5b77574af0e644259a13"

# Arm definitions. The only knobs that differ from the v6 pipeline are select_metric
# and loss; anything else that varied would break the single-variable claim below.
ARMS = {
    "A": {"label": "repro", "select_metric": "auroc", "loss": "bce",
          "hypothesis": "control - must reproduce the v6 AUROC"},
    "B": {"label": "headsel", "select_metric": "sens_at_fpr", "loss": "bce",
          "hypothesis": "mechanism 1: selection criterion is the bottleneck"},
    "C": {"label": "headsel_focal", "select_metric": "sens_at_fpr", "loss": "focal",
          "hypothesis": "arm B plus a loss that up-weights hard positives"},
}

# The gate, fixed before any run. See v7_training_protocol.md section 4.
GATE_B_THRESHOLD = 0.70


def log(msg: str) -> None:
    print(f"[v7 {dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None,
        log_path: Path | None = None) -> int:
    """Run a step, echoing to a log file so a failed kernel still shows the tail."""
    log("$ " + " ".join(str(c) for c in cmd))
    if log_path is None:
        p = subprocess.run([str(c) for c in cmd], cwd=None if cwd is None else str(cwd), env=env)
        return p.returncode
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        fh.flush()
        p = subprocess.run([str(c) for c in cmd], cwd=None if cwd is None else str(cwd),
                           env=env, stdout=fh, stderr=subprocess.STDOUT)
    return p.returncode


def main() -> int:
    out = Path(os.environ.get("V7_OUT_DIR", "/kaggle/working"))
    out.mkdir(parents=True, exist_ok=True)
    target_fpr = float(os.environ.get("V7_TARGET_FPR", "0.01"))
    smoke = os.environ.get("V7_SMOKE") == "1"
    arms = [a.strip().upper() for a in os.environ.get("V7_ARMS", "A,B").split(",") if a.strip()]

    report: dict = {
        "stage": "dualamp_v7_training",
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol": {
            "arms": {k: ARMS[k] for k in ARMS},
            "ran": arms,
            "target_fpr": target_fpr,
            "gate_b_threshold": GATE_B_THRESHOLD,
            "primary_denominator": "mixed (matches v6, for continuity)",
            "pre_registered": True,
            "note": ("Judgements in section 4 of v7_training_protocol.md were written "
                     "before this job started and are not adjusted afterwards."),
        },
    }
    (out / "v7_protocol.json").write_text(json.dumps(report["protocol"], indent=2),
                                          encoding="utf-8")

    try:
        tmp = Path(tempfile.mkdtemp(prefix="v7-", dir="/tmp"))
        repo = tmp / "rea"
        branch = os.environ.get("REA_BRANCH", "arena/85a1409e-rea")
        if run(["git", "clone", "--depth", "1", "--branch", branch,
                f"https://github.com/shaohuawen03-cyber/rea.git", repo]) != 0:
            raise RuntimeError("clone of the rea repository failed")
        report["code_commit"] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        log(f"code commit {report['code_commit']}")

        # ---------------------------------------------------------------- leanrea
        # Pinned at the upstream commit v6 used, then the v7 patch is applied from our
        # own repository. Cloning a modified fork would work too, but then the diff that
        # produced a number would live outside the repository that reports it.
        leanrea = tmp / "leanrea"
        if run(["git", "clone", "--depth", "1", "-b", "main", LEANREA, leanrea]) != 0:
            raise RuntimeError("clone of leanrea failed")
        run(["git", "-C", leanrea, "fetch", "--depth", "1", "origin", LEANREA_REV])
        if run(["git", "-C", leanrea, "checkout", "--detach", LEANREA_REV]) != 0:
            raise RuntimeError(f"cannot check out leanrea {LEANREA_REV}")
        head = subprocess.check_output(["git", "-C", str(leanrea), "rev-parse", "HEAD"],
                                       text=True).strip()
        if head != LEANREA_REV:
            raise RuntimeError(f"leanrea pin mismatch: {head}")
        patch = repo / "cloud-gpu/jobs/leanrea_v7_head_selection.patch"
        if not patch.exists():
            raise RuntimeError("v7 patch missing from the repository")
        pkg = leanrea / "dualamp-lite"
        for step in (["git", "apply", "--verbose", str(patch)],
                     [sys.executable, "-m", "pytest", "tests/test_headmetrics.py", "-q"]):
            rc = run(step, cwd=pkg, log_path=out / "v7_leanrea.log")
            if rc != 0:
                raise RuntimeError(f"leanrea step failed (rc={rc}): {' '.join(step[:3])}")
        report["leanrea"] = {"pin": LEANREA_REV,
                             "patch_sha256": __import__("hashlib").sha256(
                                 patch.read_bytes()).hexdigest()}

        # The head-of-curve helpers are the thing being tested, so prove they behave
        # before spending three GPU-hours on an experiment that depends on them.
        sys.path.insert(0, str(pkg))
        from dualamp_lite.headmetrics import sensitivity_at_fpr  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        _y = np.r_[np.ones(200), np.zeros(2000)]
        _s = np.r_[np.full(200, 2.0), np.full(2000, 1.0)]
        if abs(sensitivity_at_fpr(_y, _s, 0.01) - 1.0) > 1e-9:
            raise RuntimeError("headmetrics self-check failed in the job environment")
        report["headmetrics_selfcheck"] = "ok"

        # ---------------------------------------------------------------- data
        # The v6 data layer is reused rather than rebuilt: rebuilding would change the
        # clusters, and then no arm could be compared with v6 at all.
        v6out = out / "v6data"
        v6out.mkdir(exist_ok=True)
        # Prefer the data layer that the v6 run actually used, if the caller pointed at
        # one. Rebuilding is not forbidden, but every rebuild re-clusters and re-splits,
        # so arms trained on a fresh build are only comparable with each other - not with
        # the v6 numbers they are supposed to explain.
        prebuilt = Path(os.environ.get("V7_PREBUILT_DATA", "") or v6out)
        needed = ["positives_train.fasta", "negatives_train.fasta", "matched_train.fasta",
                  "composition_train.fasta", "positives_val.fasta", "negatives_val.fasta",
                  "filler_train.fasta", "clusters.tsv", "positives_test.fasta",
                  "negatives_test.fasta", "matched_test.fasta"]
        if prebuilt != v6out and all((prebuilt / n).exists() for n in needed):
            log(f"reusing the v6 data layer from {prebuilt}")
            for n in needed + ["challenge_test.fasta", "dataset_summary.json"]:
                src = prebuilt / n
                if src.exists() and not (v6out / n).exists():
                    shutil.copy2(src, v6out / n)
            report["data_source"] = {"mode": "prebuilt", "path": str(prebuilt)}
        else:
            env_v6 = {**os.environ, "V6_OUT_DIR": str(v6out), "V6_REUSE_DATA": "1"}
            rc = run([sys.executable, str(repo / "cloud-gpu/jobs/dualamp_v6_train.py"),
                      "--data-only"], env=env_v6, log_path=out / "v7_data.log")
            if rc != 0:
                raise RuntimeError("v6 data build failed")
            report["data_source"] = {"mode": "rebuilt"}
        missing = [n for n in needed if not (v6out / n).exists()]
        if missing:
            raise RuntimeError(f"data layer incomplete, missing {missing}")

        # ---------------------------------------------------------------- arms
        results = {}
        for arm in arms:
            spec = ARMS[arm]
            report.setdefault("arms", {})[arm] = {"spec": spec, "status": "running"}
            (out / "v7_progress.json").write_text(json.dumps(report, indent=1, default=str),
                                                  encoding="utf-8")
            t0 = time.time()
            arm_out = out / f"arm_{arm}"
            arm_out.mkdir(exist_ok=True)
            env = {
                **os.environ,
                "V7_ARM": arm,
                "V7_ARM_LABEL": spec["label"],
                "V7_SELECT_METRIC": spec["select_metric"],
                "V7_LOSS": spec["loss"],
                "V7_TARGET_FPR": str(target_fpr),
                "V7_ARM_OUT": str(arm_out),
                "V6_OUT_DIR": str(v6out),
                "LEANREA_PKG": str(pkg),
                "REA_REPO_DIR": str(repo),
            }
            # The kernel executes this file on its own, so __file__ points at /tmp and
            # has no siblings. Resolve the per-arm runner from the cloned repository.
            arm_py = repo / "cloud-gpu/jobs/v7_arm_run.py"
            if not arm_py.exists():
                raise RuntimeError(f"per-arm runner missing from the checkout: {arm_py}")
            rc = run([sys.executable, str(arm_py)],
                     env=env, log_path=out / f"v7_arm_{arm}.log")
            arm_report = {}
            rp = arm_out / f"v7_arm_{arm}_report.json"
            if rp.exists():
                arm_report = json.loads(rp.read_text())
            report["arms"][arm].update({
                "status": "ok" if rc == 0 else f"failed rc={rc}",
                "seconds": round(time.time() - t0, 1),
                "result": arm_report,
            })
            results[arm] = arm_report
            (out / "v7_progress.json").write_text(json.dumps(report, indent=1, default=str),
                                                  encoding="utf-8")

        # ---------------------------------------------------------------- verdict
        # Computed from the pre-registered rule, and allowed to say "not supported".
        verdict = {}
        base = (results.get("A") or {}).get("models", {})
        for arm in arms:
            got = (results.get(arm) or {}).get("models", {})
            row = {}
            for name in ("M1", "M2", "M3"):
                m = got.get(name) or {}
                b = base.get(name) or {}
                row[name] = {
                    "sens_mixed": m.get("sensitivity", {}).get("mixed"),
                    "sens_matched_only": m.get("sensitivity", {}).get("matched_only"),
                    "auroc": m.get("auroc"),
                    "delta_vs_A_sens_mixed": (
                        None if not (m.get("sensitivity", {}).get("mixed") is not None
                                     and b.get("sensitivity", {}).get("mixed") is not None)
                        else round(m["sensitivity"]["mixed"]
                                   - b["sensitivity"]["mixed"], 4)),
                }
            verdict[arm] = row
        report["verdict_table"] = verdict

        m3_b = ((results.get("B") or {}).get("models", {}).get("M3") or {})
        sens_b = (m3_b.get("sensitivity") or {}).get("mixed")
        if sens_b is None:
            report["gate_b_outcome"] = {
                "status": "NOT_EVALUABLE",
                "reason": "arm B did not produce an M3 sensitivity; see arm status",
            }
        else:
            outcome = ("PASS" if sens_b >= GATE_B_THRESHOLD else "FAIL")
            if outcome == "PASS":
                reading = 1
                text = ("B passes when checkpoints are chosen at the operating point: "
                        "mechanism 1 was the bottleneck.")
            elif sens_b >= 0.55:
                reading = 2
                text = ("Partial: selection moved the number but not to the threshold. "
                        "B remains FAILED and is reported as such.")
            else:
                reading = 3
                text = ("Selection is not the bottleneck. The representation is the limit "
                        "at 1% FPR and the thesis conclusion must say so.")
            report["gate_b_outcome"] = {
                "status": outcome, "arm": "B", "sensitivity_mixed": sens_b,
                "threshold": GATE_B_THRESHOLD,
                "sensitivity_matched_only": (m3_b.get("sensitivity") or {}).get("matched_only"),
                "pre_registered_reading": reading, "text": text,
            }

        report["status"] = "COMPLETED_V7"
        report["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        for name in ("v7_report.json",):
            (out / name).write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str),
                                    encoding="utf-8")
        log("COMPLETED_V7")
        print(json.dumps(report.get("gate_b_outcome"), indent=1, ensure_ascii=False))
        return 0

    except Exception as exc:  # noqa: BLE001 - the report is the deliverable
        report["status"] = "FAILED_V7"
        report["error"] = f"{type(exc).__name__}: {exc}"
        (out / "v7_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False,
                                                       default=str), encoding="utf-8")
        log(f"FAILED_V7 {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
