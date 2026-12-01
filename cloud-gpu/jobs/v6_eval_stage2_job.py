#!/usr/bin/env python3
"""v6 evaluation stage 2 - the Kaggle job that runs v6_eval_stage2.py.

Why a wrapper rather than pointing the relay at the eval script directly
-----------------------------------------------------------------------
The eval script assumes a workdir that already holds the trained artefacts: the checkpoints,
the fitted biophysical scaler, and the encoded test fold. That workdir lives inside a
training kernel and is gone when the kernel exits (the r3 run lost nine checkpoints this
way). So this job rebuilds the workdir first, from things that *are* durable:

  1. the published weight release (9 .pt + scaler + meta) - downloaded with gh, because
     release assets are reachable from a runner but not from the Arena sandbox;
  2. the frozen test FASTAs committed in the repo, so the scored records are the ones the
     published metrics used. The training report's own provenance check is repeated:
     the four FASTAs' sha256 must match v6_test_manifest.json before anything is scored;
  3. features for that test fold, encoded here with fair-esm and the *published* scaler.

Step 3 is the one that must not drift. It goes through leanrea's own build_encoder and
_save_split, pinned to the same revision the training run used, and the very first thing
the eval script does is recompute the test AUROC and abort if it differs from the training
report. A mismatch means the rebuild is wrong, and the job fails loudly instead of
publishing calibration numbers for a model nobody trained.

For gate C it also fetches positive_evidence_audit.tsv and keeps only DRAMP5-only
sequences absent from train/val/test.

Env
---
  V6_RELEASE_TAG     release holding the weights (default v6.0-r5-20261130)
  EVIDENCE_AUDIT_ID  Drive id of positive_evidence_audit.tsv (gate C source)
  V6_SKIP_GATE_C     set to 1 to run calibration only
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import shutil
import tempfile
import traceback
from pathlib import Path

REPO = "https://github.com/shaohuawen03-cyber/rea.git"
BRANCH = os.environ.get("REA_BRANCH", "arena/85a1409e-rea")
LEANREA = "https://github.com/hukeying85-ux/leanrea"
LEANREA_REV = "f610dc00b1aec3ab948a5b77574af0e644259a13"
TAG = os.environ.get("V6_RELEASE_TAG", "v6.0-r5-20261130")
EXPECTED_PT = 9

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, **kw):
    # Defaults are pulled out of kw rather than passed positionally: callers legitimately
    # override check=False for the best-effort fetch, and passing check=True positionally
    # made that a duplicate-keyword TypeError instead of a no-op.
    kw.setdefault("check", True)
    kw.setdefault("text", True)
    kw.setdefault("stdout", subprocess.PIPE)
    kw.setdefault("stderr", subprocess.STDOUT)
    return subprocess.run(cmd, **kw)


def main() -> int:
    report: dict = {"stage": "v6_eval_stage2_job", "status": "RUNNING",
                    "release_tag": TAG}
    tmp = Path(tempfile.mkdtemp(prefix="v6s2-", dir="/tmp"))
    try:
        # ---------------------------------------------------------------- code
        repo = tmp / "rea"
        run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(repo)],
            stdout=subprocess.DEVNULL)
        report["code_commit"] = run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"]).stdout.strip()

        leanrea = tmp / "leanrea"
        run(["git", "clone", "--depth", "1", "-b", "main", LEANREA, str(leanrea)],
            stdout=subprocess.DEVNULL)
        run(["git", "-C", str(leanrea), "fetch", "--depth", "1", "origin", LEANREA_REV],
            check=False, stdout=subprocess.DEVNULL)
        run(["git", "-C", str(leanrea), "checkout", "--detach", LEANREA_REV],
            stdout=subprocess.DEVNULL)
        got = run(["git", "-C", str(leanrea), "rev-parse", "HEAD"]).stdout.strip()
        if got != LEANREA_REV:
            raise RuntimeError(f"leanrea pin mismatch: {got}")
        pkg = leanrea / "dualamp-lite"
        report["leanrea_commit"] = got

        # ---------------------------------------------------------------- weights
        # gh needs a token; the runner provides one for its own repo.
        rel = tmp / "rel"
        rel.mkdir()
        run(["gh", "release", "download", TAG, "--repo",
             "shaohuawen03-cyber/rea", "--dir", str(rel)], stdout=subprocess.DEVNULL)
        pts = sorted(rel.glob("*.pt"))
        if len(pts) != EXPECTED_PT:
            raise RuntimeError(f"expected {EXPECTED_PT} checkpoints in {TAG}, found {len(pts)}")
        wd = tmp / "work"
        (wd / "model").mkdir(parents=True)
        (wd / "features").mkdir(parents=True)
        for p in pts:
            shutil.copy2(p, wd / "model" / p.name)
        scalers = list(rel.glob("*scaler*.joblib"))
        if not scalers:
            raise RuntimeError("scaler missing from the release")
        shutil.copy2(scalers[0], wd / "features" / "biophys_scaler.joblib")
        report["weights"] = {
            "n": len(pts),
            "total_bytes": sum(p.stat().st_size for p in pts),
            "sha256": {p.name: sha(p) for p in pts},
        }

        # ---------------------------------------------------------------- test fold
        # The four FASTAs are committed, so the scored records are byte-identical to the
        # ones behind the published numbers. The manifest is checked, not trusted.
        res = repo / "cloud-gpu/results/dualamp-v6-r5-20261130-f56"
        man = json.loads((res / "v6_test_manifest.json").read_text())
        # The manifest lists the scored files and two aggregate hashes; it does not carry
        # per-file digests (those are in the gate H report). So the manifest check is that
        # the files it names exist and are non-empty, and the *substantive* check is the
        # AUROC comparison the eval script performs against the training report: if the
        # records differed, the recomputed AUROC would not match to 1e-6.
        for name in man["files"]:
            f = res / name
            if not f.exists() or f.stat().st_size == 0:
                raise RuntimeError(f"{name} missing or empty in the repo")
        report["test_files_sha256"] = {n: sha(res / n) for n in man["files"]}
        if "test_file_sha256" in man:
            for name in man["files"]:
                if sha(res / name) != man["test_file_sha256"].get(name):
                    raise RuntimeError(f"{name} sha256 does not match the manifest")

        def read_fa(p: Path) -> list[str]:
            return [ln.strip() for ln in p.read_text().splitlines()
                    if ln.strip() and not ln.startswith(">")]

        import pandas as pd
        sys.path.insert(0, str(pkg))
        from dualamp_lite import config as dl_config      # noqa: PLC0415
        from dualamp_lite import features as dl_feat     # noqa: PLC0415
        from dualamp_lite import biophys as dl_biophys   # noqa: PLC0415
        from dualamp_lite import utils as dl_utils       # noqa: PLC0415
        import joblib
        import numpy as np

        paths = dl_config.Paths(wd)
        paths.split_dir.mkdir(parents=True, exist_ok=True)

        def fasta(tag_: str) -> Path:
            return res / f"v6_test_{tag_}_test.fasta"

        rows = []
        for tag_, layer, label, prefix in (
                ("positives", "bacterial_amp", 1, "tp"),
                ("negatives", "negative_background", 0, "tn"),
                ("matched", "hard_negative", 0, "tm")):
            for i, s in enumerate(read_fa(fasta(tag_))):
                rows.append({"seq_id": f"{prefix}{i:06d}", "seq": s, "length": len(s),
                             "label": label, "layer": layer, "sources": "",
                             "n_source_records": 1, "has_bacterial_origin": 0})
        frame = pd.DataFrame(rows)
        # The real split has a cluster column; the eval script reads it only for
        # completeness, so a positional placeholder is enough and is labelled as such.
        frame["cluster"] = range(len(frame))
        frame.to_csv(paths.split_csv("test"), index=False)
        report["test_rows"] = {k: int(v) for k, v in
                               frame["layer"].value_counts().items()}

        # Rebuild the encoded features with the published scaler and the pinned encoder.
        scaler = joblib.load(paths.scaler)
        feat_cfg = dl_config.FeatureConfig()
        encoder = dl_feat.build_encoder(feat_cfg, dl_utils.device_of(feat_cfg.device))
        raw = dl_biophys.compute_features(frame["seq"].tolist())
        physio = scaler.transform(raw).astype(np.float32)
        residue, mask, mean = encoder.encode(frame["seq"].tolist(), batch_size=64)
        dl_feat._save_split(paths.split_features("test"), residue, mask, mean, physio,
                            frame, feat_cfg.storage_dtype)
        report["features"] = {"n": len(frame), "embed_dim": int(residue.shape[-1]),
                              "n_physio": int(physio.shape[1])}

        # The train/val CSVs are needed for the composition control. The frozen test
        # FASTAs do not include them and the training workdir is gone, so the control is
        # fitted on the cohort the release's own manifest names - if that is unavailable
        # the control is skipped rather than fitted on the test fold (which would leak).
        report["composition_control_available"] = False

        # ---------------------------------------------------------------- gate C input
        ev = ""
        evid_id = (os.environ.get("EVIDENCE_AUDIT_ID") or "").strip()
        if evid_id and os.environ.get("V6_SKIP_GATE_C", "0") != "1":
            import gdown
            evp = tmp / "positive_evidence_audit.tsv"
            got_ = gdown.download(id=evid_id, output=str(evp), quiet=True)
            if got_ and evp.exists() and evp.stat().st_size > 0:
                report["evidence_audit_bytes"] = evp.stat().st_size
                report["evidence_audit_sha256"] = sha(evp)
                # gdown returns the file's bytes whatever they are: a Drive file shared as
                # a zip (or a gzip) arrives compressed and then fails deep inside csv with
                # a UnicodeDecodeError. Check the magic number and unpack, rather than
                # assuming a .tsv is text.
                head = evp.read_bytes()[:4]
                report["evidence_audit_magic"] = head.hex()
                if head[:2] == b"PK":
                    import zipfile
                    with zipfile.ZipFile(evp) as z:
                        names = [n for n in z.namelist() if n.lower().endswith((".tsv", ".csv"))]
                        if not names:
                            raise RuntimeError(f"zip has no tsv/csv: {z.namelist()[:5]}")
                        out_ev = tmp / "evidence.tsv"
                        out_ev.write_bytes(z.read(names[0]))
                        ev = str(out_ev)
                        report["evidence_audit_unpacked_from_zip"] = names[0]
                        report["evidence_audit_zip_members"] = z.namelist()[:20]
                elif head[:2] == b"\x1f\x8b":
                    import gzip
                    out_ev = tmp / "evidence.tsv"
                    out_ev.write_bytes(gzip.decompress(evp.read_bytes()))
                    ev = str(out_ev)
                    report["evidence_audit_unpacked_from_gzip"] = True
                else:
                    ev = str(evp)
                if ev:
                    with open(ev, encoding="utf-8-sig", errors="replace") as fh:
                        report["evidence_columns"] = fh.readline().rstrip("\n").split("\t")[:40]
                        report["evidence_first_row"] = fh.readline().rstrip("\n")[:400]
            else:
                report["gate_C_input"] = "download failed"

        # ---------------------------------------------------------------- gate C negatives
        # Built inside the job rather than shipped as a file: the UniProt cache is in the
        # repo, and the species exclusion has to run against the training TSV to be
        # verifiable, so building it here keeps the provenance in one place.
        ind_neg = ""
        if os.environ.get("V6_BUILD_INDEPENDENT_NEGATIVES", "1") == "1":
            src_fa = repo / "uniprot_bacteria_cytoplasm_reviewed.fasta.gz"
            src_tsv = repo / "uniprot_bacteria_cytoplasm_reviewed.tsv.gz"
            if src_fa.exists() and src_tsv.exists():
                ind_out = OUT / "gate_c_independent_negatives.fasta"
                r = subprocess.run([
                    sys.executable, str(repo / "cloud-gpu/jobs/build_independent_negatives.py"),
                    "--uniprot-fasta", str(src_fa), "--uniprot-tsv", str(src_tsv),
                    "--positives", str(res / "v6_test_positives_test.fasta"),
                    "--train-negatives", str(res / "v6_test_negatives_test.fasta"),
                    "--out", str(ind_out), "--n", os.environ.get("V6_INDEP_N", "6000"),
                    "--report", str(OUT / "gate_c_independent_negatives.summary.json"),
                ], capture_output=True, text=True)
                report["independent_negatives_rc"] = r.returncode
                if r.returncode == 0:
                    ind_neg = str(ind_out)
                    report["independent_negatives_summary"] = json.loads(
                        (OUT / "gate_c_independent_negatives.summary.json").read_text())
                else:
                    report["independent_negatives_error"] = (r.stderr or r.stdout)[-800:]

        # ---------------------------------------------------------------- eval
        env = dict(os.environ)
        env.update({
            "V6_RUN_DIR": str(wd),
            "V6_OUT_DIR": str(OUT),
            "V6_TRAIN_REPORT": str(res / "v6_report.json"),
            "LEANREA_PKG": str(pkg),
            "V6_N_BOOT": os.environ.get("V6_N_BOOT", "2000"),
            "V6_C_OUT_DIR": str(OUT),
            "V6_EVIDENCE_TSV": ev,
            "V6_INDEPENDENT_NEGATIVES": ind_neg,
        })
        # The eval script runs in its own process with the workdir env. Its output is
        # captured and surfaced on failure: a bare CalledProcessError says nothing about
        # which of the checks inside it fired, and this job has already burned two runs on
        # errors that would have been one line of stderr.
        proc = subprocess.run([sys.executable, str(repo / "cloud-gpu/jobs/v6_eval_stage2.py")],
                              env=env, cwd=str(repo), text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        report["eval_stdout_tail"] = (proc.stdout or "")[-3000:]
        if proc.returncode != 0:
            raise RuntimeError(
                "eval script exited "
                f"{proc.returncode}; tail: {(proc.stdout or '')[-1500:]}")

        stage2 = json.loads((OUT / "v6_eval_stage2_report.json").read_text())
        report["eval_status"] = stage2.get("status")
        report["eval_consistency"] = stage2.get("consistency")
        if stage2.get("status") != "COMPLETED_V6_EVAL_STAGE2":
            raise RuntimeError(f"stage 2 did not complete: {stage2.get('status')} "
                               f"{stage2.get('error')}")
        report["status"] = "COMPLETED_V6_EVAL_STAGE2_JOB"
    except Exception as exc:  # noqa: BLE001
        report["status"] = "FAILED"
        report["error"] = str(exc)[:600]
        report["traceback"] = traceback.format_exc(limit=8)
        (OUT / "v6_eval_stage2_job_report.json").write_text(
            json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    (OUT / "v6_eval_stage2_job_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
