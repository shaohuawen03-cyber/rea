#!/usr/bin/env python3
"""DualAMP v8 - swap the frozen representation, then re-ask gate B.

Pre-registered in ``cloud-gpu/jobs/v8_representation_protocol.md``. Everything except
the ESM-2 backbone and the layer it is read from is held at the v7 arm-A setting, so a
difference is attributable to the representation.

  arm E1  esm2_t33_650M_UR50D, layer 33 (the v6/v7 choice of layer, at 18x the size)
  arm E2  esm2_t33_650M_UR50D, layer 24 (the literature's claim: mid layers carry more
          structural signal than the last one)

Why this is worth a GPU run at all: v7 already showed the checkpoint-selection rule is
not the bottleneck, so "35M is too small" is the last untested explanation standing
between the thesis and a passing gate B. Note that v6's M1 -> M3 spread is only 0.03
AUROC for 4x the parameters, which says head capacity is not the limit - the
representation is.

Design decisions that came out of watching v7 fail four times:

  * features are extracted once and cached, because a rerun must not pay for them
  * one arm per job, so a failure in E2 cannot take E1 down with it
  * per-sequence test scores are persisted, so the arm comparison can be a paired
    bootstrap and the thesis no longer has to say "this test could not be run"
  * three empty-negative pools are still reported, and PASS is judged on
    ``matched_only`` - the strict denominator - not on the flattering one

Env
---
  V8_ARMS            comma list from {E1,E2}          (default E1)
  V8_EPOCHS, V8_FOLDS, V8_SEEDS
  V8_TARGET_FPR      false-positive budget            (default 0.01)
  V8_GATE_THRESHOLD  gate B master's threshold        (default 0.55)
  V8_SMOKE           "1" for a reduced-plumbing run
  V8_OUT_DIR         output directory                 (default /kaggle/working)
  V6_PREBUILT_DATA   a v6 data layer to reuse instead of rebuilding
  REA_BRANCH         branch to clone                  (default arena/85a1409e-rea)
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
from pathlib import Path

LEANREA = "https://github.com/hukeying85-ux/leanrea"
LEANREA_REV = "f610dc00b1aec3ab948a5b77574af0e644259a13"

#: Backbones. ``t33`` is the 33-layer 650M model; the head code is unchanged, only the
#: embedding width differs (480 -> 1280), and the head reads it from the checkpoint.
BACKBONE = {
    "E1": {"label": "esm2_650m_last", "model_name": "esm2_t33_650M_UR50D",
           "hf_model_id": "facebook/esm2_t33_650M_UR50D", "repr_layer": 33,
           "embed_dim": 1280,
           "hypothesis": "the 35M representation is the limit; 18x more capacity fixes it"},
    "E2": {"label": "esm2_650m_mid", "model_name": "esm2_t33_650M_UR50D",
           "hf_model_id": "facebook/esm2_t33_650M_UR50D", "repr_layer": 24,
           "embed_dim": 1280,
           "hypothesis": "mid layers carry more signal than the last (Rives 2021); "
                         "if E2 > E1 the layer, not the size, is what mattered"},
    # Control, added after E1 finished. Not a new question: v6's 0.4018 came from the
    # mixed pool, so without a matched_only number on the same fold - and per-peptide
    # scores - neither of the treatment arms can be paired against anything. Same recipe
    # as v7 arm A, which is what makes this the control rather than a re-run.
    "C1": {"label": "esm2_35m_last", "model_name": "esm2_t12_35M_UR50D",
           "hf_model_id": "facebook/esm2_t12_35M_UR50D", "repr_layer": 12,
           "embed_dim": 480,
           "hypothesis": "control: the v6/v7 representation through the identical pipeline"},
}

#: v9 arm table. The representation is fixed at v8's finding (35M / layer 12 is as good as
#: 650M) and only the fusion changes. M6_CONCAT exists so a win can be attributed to
#: attention rather than to a wider head - comparing M6 against M3 alone cannot do that.
FUSION = {
    "M6": {"label": "attn_fusion", "model": "M6",
           "hypothesis": "a residue-level interface is what lets the model read order, not "
                         "the representation"},
    "M6_CONCAT": {"label": "concat_twin", "model": "M6_CONCAT",
                  "hypothesis": "same fusion width, no attention - the attribution control"},
}

#: Gate B, master's level, fixed before the run. Judged on the strict denominator.
#:
#: 0.55 is the master's number from THESIS_STANDARD_MASTER_2026-12-01.md section 1. The
#: SCI number is 0.70, and v6's own gate_h used 0.70 - importing that here would have
#: silently applied the wrong standard and failed v8 on a bar this thesis never had to
#: clear. Both are reported so the reading cannot be gamed either way.
GATE_B_THRESHOLD = 0.55
GATE_B_THRESHOLD_SCI = 0.70
PRIMARY_DENOMINATOR = "matched_only"


def log(msg: str) -> None:
    print(f"[v8 {dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None,
        log_path: Path | None = None) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    if log_path is None:
        return subprocess.run([str(c) for c in cmd],
                              cwd=None if cwd is None else str(cwd), env=env).returncode
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        fh.flush()
        return subprocess.run([str(c) for c in cmd], cwd=None if cwd is None else str(cwd),
                              env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def main() -> int:
    out = Path(os.environ.get("V8_OUT_DIR", "/kaggle/working"))
    out.mkdir(parents=True, exist_ok=True)
    smoke = os.environ.get("V8_SMOKE") == "1"
    target_fpr = float(os.environ.get("V8_TARGET_FPR", "0.01"))
    # One driver for both sweeps. v9 only changes the fusion, so duplicating ~250 lines of
    # driver to get a second arm table would mean two copies drifting apart; instead the
    # arm table is selected by a single variable and everything else is shared.
    adapters = {
        "v8": {"stage": "dualamp_v8_representation", "table": BACKBONE,
               "arm_py": "cloud-gpu/jobs/v8_arm_run.py", "prefix": "v8",
               "report": "v8_report.json", "protocol": "v8_protocol.json"},
        "v9": {"stage": "dualamp_v9_fusion", "table": FUSION,
               "arm_py": "cloud-gpu/jobs/v9_arm_run.py", "prefix": "v9",
               "report": "v9_report.json", "protocol": "v9_protocol.json"},
    }
    version = os.environ.get("V9_STAGE", "v8").strip().lower()
    if version not in adapters:
        raise RuntimeError(f"unknown V9_STAGE {version!r}")
    ad = adapters[version]
    table = ad["table"]
    arms = [a.strip().upper() for a in
            os.environ.get("V8_ARMS", "E1").split(",") if a.strip()]

    report: dict = {
        "stage": ad["stage"],
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol": {
            "arms": table,
            "ran": arms,
            "target_fpr": target_fpr,
            "gate_b_threshold": GATE_B_THRESHOLD,
            "gate_b_threshold_sci": GATE_B_THRESHOLD_SCI,
            "primary_denominator": PRIMARY_DENOMINATOR,
            "select_metric": "auroc",
            "pre_registered": True,
            "note": ("v8_representation_protocol.md was written before this job started. "
                     "The pass criterion is matched_only >= 0.55, not the mixed pool."),
        },
    }
    (out / ad["protocol"]).write_text(json.dumps(report["protocol"], indent=2),
                                      encoding="utf-8")

    try:
        tmp = Path(tempfile.mkdtemp(prefix="v8-", dir="/tmp"))
        repo = tmp / "rea"
        branch = os.environ.get("REA_BRANCH", "arena/85a1409e-rea")
        if run(["git", "clone", "--depth", "1", "--branch", branch,
                "https://github.com/shaohuawen03-cyber/rea.git", repo]) != 0:
            raise RuntimeError("clone of the rea repository failed")
        report["code_commit"] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        log(f"code commit {report['code_commit']}")

        # ------------------------------------------------------------------ leanrea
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
        pkg = leanrea / "dualamp-lite"
        # Two patches, in this order. The second is what makes a 1280-dim backbone fit in
        # RAM at all; without it the 650M feature buffer is 8.1 GB.
        patches = [repo / "cloud-gpu/jobs/leanrea_v7_head_selection.patch",
                   repo / "cloud-gpu/jobs/leanrea_v8_dtype.patch"]
        if version == "v9":
            patches.append(repo / "cloud-gpu/jobs/leanrea_v9_attention.patch")
        for patch in patches:
            if not patch.exists():
                raise RuntimeError(f"patch missing from the checkout: {patch}")
            rc = run(["git", "apply", "--verbose", str(patch)], cwd=pkg,
                     log_path=out / "v8_leanrea.log")
            if rc != 0:
                raise RuntimeError(f"git apply failed for {patch.name}")
        tests = ["tests/test_headmetrics.py", "tests/test_encode_dtype.py"]
        if version == "v9":
            # the new fusion code is only trusted once its own tests pass on the box that
            # will train it - the same rule that caught two padding bugs locally
            tests.append("tests/test_attention_fusion.py")
        rc = run([sys.executable, "-m", "pytest", *tests, "-q"], cwd=pkg,
                 log_path=out / "v8_leanrea.log")
        if rc != 0:
            raise RuntimeError("the leanrea metric/dtype tests did not pass - refusing to "
                               "train on an unverified evaluation path")
        report["leanrea"] = {
            "pin": LEANREA_REV,
            "patches": {p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest()
                        for p in patches},
        }
        sys.path.insert(0, str(pkg))

        # -------------------------------------------------------------------- data
        # Reused, never rebuilt: a rebuild re-clusters and re-splits, and then no arm
        # could be compared with v6 or v7 at all.
        v6out = out / "v6data"
        v6out.mkdir(exist_ok=True)
        needed = ["positives_train.fasta", "negatives_train.fasta", "matched_train.fasta",
                  "composition_train.fasta", "positives_val.fasta", "negatives_val.fasta",
                  "filler_train.fasta", "clusters.tsv", "positives_test.fasta",
                  "negatives_test.fasta", "matched_test.fasta", "sources.yaml"]
        prebuilt = Path(os.environ.get("V6_PREBUILT_DATA", "") or v6out)
        if prebuilt != v6out and all((prebuilt / n).exists() for n in needed):
            log(f"reusing the v6 data layer from {prebuilt}")
            for n in needed + ["challenge_test.fasta", "dataset_summary.json"]:
                if (prebuilt / n).exists() and not (v6out / n).exists():
                    shutil.copy2(prebuilt / n, v6out / n)
            report["data_source"] = {"mode": "prebuilt", "path": str(prebuilt)}
        else:
            env_v6 = {**os.environ, "V6_OUT_DIR": str(v6out), "V6_REUSE_DATA": "1"}
            rc = run([sys.executable, str(repo / "cloud-gpu/jobs/dualamp_v6_train.py"),
                      "--data-only"], env=env_v6, log_path=out / "v8_data.log")
            if rc != 0:
                raise RuntimeError("v6 data build failed")
            report["data_source"] = {"mode": "rebuilt"}
        missing = [n for n in needed if not (v6out / n).exists()]
        if missing:
            raise RuntimeError(f"data layer incomplete, missing {missing}")

        # -------------------------------------------------------------------- arms
        results: dict = {}
        for arm in arms:
            spec = table[arm]
            report.setdefault("arms", {})[arm] = {"spec": spec, "status": "running"}
            (out / f"{ad['prefix']}_progress.json").write_text(
                json.dumps(report, indent=1, default=str), encoding="utf-8")
            t0 = time.time()
            arm_out = out / f"arm_{arm}"
            arm_out.mkdir(exist_ok=True)
            env = {
                **os.environ,
                "V8_ARM": arm,
                "V8_LABEL": spec["label"],
                "V8_TARGET_FPR": str(target_fpr),
                "V8_ARM_OUT": str(arm_out),
                "V6_OUT_DIR": str(v6out),
                "LEANREA_PKG": str(pkg),
                # v9's arm runner reads V9_ARM; keep both so one driver serves both sweeps
                "V9_ARM": spec.get("model", arm),
                "V9_ARM_OUT": str(arm_out),
            }
            if version == "v8":
                env.update({"V8_MODEL_NAME": spec["model_name"],
                            "V8_HF_MODEL_ID": spec["hf_model_id"],
                            "V8_REPR_LAYER": str(spec["repr_layer"]),
                            "V8_EMBED_DIM": str(spec["embed_dim"])})
            arm_py = repo / ad["arm_py"]
            if not arm_py.exists():
                raise RuntimeError(f"per-arm runner missing from the checkout: {arm_py}")
            rc = run([sys.executable, str(arm_py)], env=env,
                     log_path=out / f"v8_arm_{arm}.log")
            arm_report = {}
            rp = arm_out / f"{ad['prefix']}_arm_{arm}_report.json"
            if rp.exists():
                arm_report = json.loads(rp.read_text())
            report["arms"][arm].update({
                "status": "ok" if rc == 0 else f"failed rc={rc}",
                "seconds": round(time.time() - t0, 1),
                "result": arm_report,
            })
            results[arm] = arm_report
            (out / f"{ad['prefix']}_progress.json").write_text(
                json.dumps(report, indent=1, default=str), encoding="utf-8")

        # ----------------------------------------------------------------- verdict
        # Allowed to say "not supported". Judged on matched_only, per the protocol.
        rows = {}
        for arm in arms:
            got = (results.get(arm) or {}).get("models", {})
            if version == "v9":
                # one model per arm, keyed by the arm's own model name
                key = table[arm].get("model", arm)
                rows[arm] = {key: {"sensitivity": (got.get(key) or {}).get("sensitivity"),
                                   "auroc": (got.get(key) or {}).get("auroc")}}
            else:
                rows[arm] = {n: {"sensitivity": (got.get(n) or {}).get("sensitivity"),
                                 "auroc": (got.get(n) or {}).get("auroc")}
                             for n in ("M1", "M2", "M3")}
        report["verdict_table"] = rows

        def _primary_name(table, arm, version):
            return table[arm].get("model", "M3") if version == "v9" else "M3"

        best_arm, best_val = None, -1.0
        for arm, row in rows.items():
            name = _primary_name(table, arm, version)
            val = ((row.get(name) or {}).get("sensitivity") or {}).get(PRIMARY_DENOMINATOR)
            if val is not None and val > best_val:
                best_arm, best_val = arm, val

        if best_arm is None:
            report["gate_b_outcome"] = {
                "status": "NOT_EVALUABLE",
                "reason": "no arm produced an M3 sensitivity; see per-arm status",
            }
        else:
            passed = best_val >= GATE_B_THRESHOLD
            if passed:
                reading, verdict = 1, ("Representation size was the limit. Gate B passes on "
                                       "the strict denominator; the thesis gains a working model.")
            elif best_val >= 0.45:
                reading, verdict = 2, ("Partial: the boundary moved but gate B still fails. "
                                       "Report as FAILED with the gain quantified.")
            else:
                if version == "v9":
                    reading, verdict = 4, (
                        "The fusion is not the main factor: a residue-level interface with "
                        "attention still lands below 0.45 on the strict denominator. Report as "
                        "FAILED; the exclusion chain gains a further link.")
                else:
                    reading, verdict = 3, (
                        "Representation is not the main factor: at 18x the parameters the "
                        "strict-denominator sensitivity is still below 0.45. Report as FAILED; "
                        "the exclusion chain now has a third link.")
            # The master's document says B may fail *provided it is explained*, but A, C,
            # D, F, G, H, I, J must all pass. So gate B's verdict is recorded alongside the
            # criterion it is, and the thesis-level consequence is spelled out rather than
            # left for the reader to infer.
            report["gate_b_outcome"] = {
                "status": "PASS" if passed else "FAIL",
                "best_arm": best_arm,
                "sensitivity": best_val,
                "denominator": PRIMARY_DENOMINATOR,
                "threshold": GATE_B_THRESHOLD,
                "threshold_sci_reference": GATE_B_THRESHOLD_SCI,
                "margin_to_threshold": round(float(best_val - GATE_B_THRESHOLD), 4)
                if best_val is not None else None,
                "criterion": "B (1% FPR sensitivity, matched_only denominator)",
                "master_thesis_rule": ("B may be reported as not met provided it is "
                                       "explained; A, C, D, F, G, H, I, J must all pass"),
                "also_report": ["mixed", "weak_only"],
                "pre_registered_reading": reading,
                "text": verdict,
            }

        # v9's whole point: an improvement must be attributed. M6 vs M6_CONCAT isolates the
        # attention from the wider head; M6 vs M3 alone cannot, because M3 is narrower on
        # both counts. If the control did not run, say so instead of letting the number stand.
        if version == "v9":
            def _sens(arm, name="M6"):
                got = (results.get(arm) or {}).get("models", {})
                return ((got.get(name) or {}).get("sensitivity") or {}).get(PRIMARY_DENOMINATOR)

            a, b = _sens("M6"), _sens("M6_CONCAT")
            eff = round(a - b, 4) if (a is not None and b is not None) else None
            if eff is None:
                reading = ("M6_CONCAT did not run - no attribution is possible, so do not "
                           "claim that attention helped")
            elif eff > 0.03:
                reading = "attention contributes beyond the wider head (>0.03)"
            else:
                reading = ("the difference, if any, comes from the residue-level interface or "
                           "the wider head, NOT from attention itself (<=0.03)")
            report["attribution"] = {
                "m6_matched_only": a,
                "m6_concat_matched_only": b,
                "attention_effect": eff,
                "reading": reading,
            }

        report["status"] = "COMPLETED"
        report["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (out / ad["report"]).write_text(
            json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        log(f"COMPLETED {ad['stage']}")
        print(json.dumps(report.get("gate_b_outcome"), indent=1, ensure_ascii=False))
        return 0

    except Exception as exc:  # noqa: BLE001 - the report is the deliverable
        report["status"] = f"FAILED_{ad['stage']}"
        report["error"] = f"{type(exc).__name__}: {exc}"
        (out / ad["report"]).write_text(
            json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        log(f"FAILED {ad['stage']} {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
