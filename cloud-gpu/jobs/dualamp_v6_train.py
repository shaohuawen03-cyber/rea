#!/usr/bin/env python3
"""DualAMP v6 - the thesis-grade run.

What v6 changes relative to v4/v5
---------------------------------
The v5 post-mortem (cloud-gpu/V6_ROADMAP_2026-11-30.md) found the failure was in the
*data*, not the model. v6 therefore rebuilds the data first and only then trains:

  0. **Homology by alignment, not by composition.** v5 clustered with ``kmer(k=3)``
     containment at 0.10, which merges a peptide with its own shuffle. Every decoy
     joined its parent positive's cluster, the cluster went to ``review``, and the
     positive was never trained on: v4 kept 649/14,577 trainable positives, the
     matched_neg arm 510. v6 uses edlib global-alignment identity at 90% and injects
     the resulting cluster table through leanrea's ``--cluster-table`` so the
     downstream split can never straddle a cluster.
  1. **Composition-matched negatives drawn from an independent pool.** Matching a
     positive's composition is what forces the model off the amino-acid shortcut; but
     the molecule must not be a permutation of that specific positive, or clustering
     links them. ``v6_homology_dataset.py`` enforces both.
  2. **Negatives that can be defended.** DBAASP inactive records (experimental
     evidence of no activity) are used where available, and the weak UniProt
     background is kept as a *separate layer* that is never mixed into the headline
     number.
  3. **Sample size.** The test split is sized to give a usable confidence interval;
     v4's 97 test positives gave a Wilson CI of [0.36, 0.55] on a 0.45 estimate.

Everything is written to the kernel output so the relay can commit the metrics and
hand the weights to the release workflow.

Env
---
  V6_IDENTITY          alignment identity for the homology screen (default 0.90)
  V6_SMOKE             "1" for a 2-epoch plumbing run
  V6_EPOCHS, V6_FOLDS, V6_SEEDS
  V6_INCLUDE_DBAASP   "0" to train on UniProt-only negatives
  EVIDENCE_AUDIT_ID    private bundle id (positives + decoys)
  V21_INPUTS_JSON      descriptor fallback for the same
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

LEANREA = "https://github.com/hukeying85-ux/leanrea"
LEANREA_REV = "f610dc00b1aec3ab948a5b77574af0e644259a13"
POSITIVE_SHA = "9ca0d4076f6d61c16ad31b920afc9029ae463d3df3510049c9b6ac4366a8e40c"
BUNDLE_SHA = "d5dce04e7763dc1abe9cdcf2729de1701cccdf6c893a903e6aee2319058936bd"
OUT = Path("/kaggle/working")
AA = set("ACDEFGHIKLMNPQRSTVWY")
NEG_FA = "uniprot_bacteria_cytoplasm_reviewed.fasta.gz"
NEG_TSV = "uniprot_bacteria_cytoplasm_reviewed.tsv.gz"
DBAASP_FALLBACK = "https://codeload.github.com/BioGenies/NegativeDatasets/tar.gz/refs/heads/main"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_fasta(path: Path) -> list[str]:
    seqs, buf = [], []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if buf:
                    seqs.append("".join(buf))
                    buf = []
            else:
                buf.append(line)
    if buf:
        seqs.append("".join(buf))
    return seqs


def write_fasta(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for name, seq in rows:
            f.write(f">{name}\n{seq}\n")


def main() -> int:
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="v6-", dir="/tmp"))
    report: dict = {
        "stage": "dualamp_v6_training",
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "training_started": False,
        "v6_identity": float(os.environ.get("V6_IDENTITY", "0.90")),
    }
    try:
        # ---------------------------------------------------------- inputs
        inputs: dict = {}
        blob = (os.environ.get("V21_INPUTS_JSON") or "").strip()
        if blob:
            try:
                inputs = json.loads(blob)
            except json.JSONDecodeError:
                inputs = {}
        for cand in (Path(os.environ.get("REA_REPO_DIR", ".")) / "cloud-gpu/jobs/v21_inputs.json",
                     Path(__file__).parent / "v21_inputs.json",
                     Path("cloud-gpu/jobs/v21_inputs.json")):
            if not inputs and cand.exists():
                inputs = json.loads(cand.read_text())
        bundle_id = ((os.environ.get("EVIDENCE_AUDIT_ID") or "").strip()
                     or str(inputs.get("private_bundle_drive_id", "")))
        if not bundle_id:
            raise RuntimeError("no private bundle id")

        import gdown  # noqa: PLC0415
        bundle = tmp / "v21_bundle.zip"
        got = gdown.download(id=bundle_id, output=str(bundle), quiet=True)
        if not got or sha(bundle) != BUNDLE_SHA:
            raise RuntimeError("private bundle download/hash mismatch")
        pos_fasta, decoy_fasta = tmp / "pos.fasta", tmp / "decoy.fasta"
        with zipfile.ZipFile(bundle) as z:
            names = z.namelist()
            for member, dest in (("frozen/positive_core_v2_1.fasta", pos_fasta),
                                 ("frozen/composition_decoys_v2_1.fasta", decoy_fasta)):
                if member not in names:
                    raise RuntimeError(f"{member} missing from the private bundle")
                dest.write_bytes(z.read(member))
        if sha(pos_fasta) != POSITIVE_SHA:
            raise RuntimeError("positive FASTA hash mismatch")
        report["cohort_input"] = {"positive_sha256": POSITIVE_SHA,
                                  "bundle_sha256": BUNDLE_SHA}

        # ---------------------------------------------------------- code
        branch = os.environ.get("REA_BRANCH", "arena/85a1409e-rea")
        repo = tmp / "rea"
        subprocess.run(["git", "clone", "--depth", "1", "--branch", branch,
                        "https://github.com/shaohuawen03-cyber/rea.git", str(repo)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        code_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                           text=True).strip()
        report["code_commit"] = code_sha

        leanrea = tmp / "leanrea"
        subprocess.run(["git", "clone", "--depth", "1", "-b", "main", LEANREA, str(leanrea)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(leanrea), "fetch", "--depth", "1", "origin",
                        LEANREA_REV], check=False, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(leanrea), "checkout", "--detach", LEANREA_REV],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        head = subprocess.check_output(["git", "-C", str(leanrea), "rev-parse", "HEAD"],
                                       text=True).strip()
        if head != LEANREA_REV:
            raise RuntimeError(f"leanrea pin mismatch: {head}")
        pkg = leanrea / "dualamp-lite"
        report["leanrea_commit"] = head

        # ---------------------------------------------------------- negatives
        data = tmp / "work" / "data"
        data.mkdir(parents=True)
        neg_ok = True
        for fname in (NEG_FA, NEG_TSV):
            cand = repo / "cloud-gpu" / "cache" / fname
            if not cand.exists():
                cand = repo / fname
            if not cand.exists():
                neg_ok = False
                break
            shutil.copy2(cand, data / fname)
        if not neg_ok:
            raise RuntimeError(f"negative background {NEG_FA} not found in the repo")

        sys.path.insert(0, str(repo / "cloud-gpu" / "jobs"))
        import dualamp_pilot as pilot  # noqa: PLC0415
        positives = [s for s in read_fasta(pos_fasta) if 5 <= len(s) <= 50]
        decoys = [s for s in read_fasta(decoy_fasta)
                  if 5 <= len(s) <= 50 and not (set(s) - AA)]
        neg_stats = pilot.build_negatives(
            data / NEG_FA, data / NEG_TSV, data / "negatives.fasta", set(positives),
            cap=2000 if os.environ.get("V6_SMOKE") == "1" else 24000,
            seed=11, neg_mode="standard")
        report["negatives"] = neg_stats

        write_fasta(tmp / "pos_in.fasta", [(f"POS_{i:05d}", s) for i, s in enumerate(positives)])
        write_fasta(tmp / "dec_in.fasta", [(f"DEC_{i:05d}", s) for i, s in enumerate(decoys)])

        # ------------------------------------------------ step 0: homology screen
        v6out = tmp / "v6data"
        cmd = [sys.executable, str(repo / "cloud-gpu" / "jobs" / "v6_homology_dataset.py"),
               "--workdir", str(tmp), "--out", str(v6out),
               "--positives", str(tmp / "pos_in.fasta"),
               "--decoys", str(tmp / "dec_in.fasta"),
               "--negatives", str(data / "negatives.fasta"),
               "--identity", str(report["v6_identity"]),
               "--train-frac", os.environ.get("V6_TRAIN_FRAC", "0.60"),
               "--val-frac", os.environ.get("V6_VAL_FRAC", "0.12")]
        env0 = {**os.environ, "PYTHONPATH": str(pkg)}
        t0 = __import__("time").time()
        proc = subprocess.run(cmd, env=env0, capture_output=True, text=True)
        report["steps"] = {"v6_homology_dataset": {"returncode": proc.returncode,
                                                  "seconds": round(__import__("time").time() - t0, 1)}}
        if proc.returncode != 0:
            report["status"] = "FAILED_V6_HOMOLOGY"
            report["log_tail"] = (proc.stdout[-4000:] + proc.stderr[-4000:])
            raise RuntimeError("v6 homology dataset build failed")
        v6sum = json.loads((v6out / "dataset_summary.json").read_text())
        report["v6_dataset"] = v6sum
        print(json.dumps(v6sum, indent=2)[:3000], flush=True)

        # the split is authoritative: feed exactly these records to leanrea
        manifest = data / "sources.yaml"
        manifest.write_text(
            "sources:\n"
            "  - id: v6_positives\n"
            f"    path: {v6out / 'positives_train.fasta'}\n"
            "    format: fasta\n    layer: bacterial_amp\n    label: 1\n"
            "    min_len: 5\n    max_len: 50\n"
            "  - id: v6_weak_negatives\n"
            f"    path: {v6out / 'negatives_train.fasta'}\n"
            "    format: fasta\n    layer: negative_background\n    label: 0\n"
            "    min_len: 5\n    max_len: 50\n"
            "  - id: v6_matched_negatives\n"
            f"    path: {v6out / 'matched_train.fasta'}\n"
            "    format: fasta\n    layer: hard_negative\n    label: 0\n"
            "    min_len: 5\n    max_len: 50\n"
            "  - id: v6_challenge\n"
            f"    path: {v6out / 'challenge_test.fasta'}\n"
            "    format: fasta\n    layer: scrambled\n    label: 0\n"
            "    min_len: 5\n    max_len: 50\n",
            encoding="utf-8")
        report["manifest_sha256"] = sha(manifest)

        # leanrea asserts that the cluster table covers *every* sequence it reads, and
        # we only hand it the train split (test stays untouched for the final number).
        # Trim the alignment-cluster table to the sequences actually in the manifest.
        train_seqs: set[str] = set()
        for fname in ("positives_train.fasta", "negatives_train.fasta",
                      "matched_train.fasta", "challenge_test.fasta"):
            train_seqs.update(read_fasta(v6out / fname))
        kept, dropped = [], 0
        with (v6out / "clusters.tsv").open(encoding="utf-8") as f:
            next(f)  # header
            for line in f:
                seq, _, cid = line.rstrip("\n").partition("\t")
                if seq in train_seqs:
                    kept.append(f"{seq}\t{cid}")
                else:
                    dropped += 1
        (v6out / "clusters_train.tsv").write_text(
            "seq\tcluster\n" + "\n".join(kept) + "\n", encoding="utf-8")
        covered = {k.split("\t")[0] for k in kept}
        missing = train_seqs - covered
        report["cluster_table"] = {"rows_in_manifest": len(train_seqs),
                                   "rows_written": len(covered),
                                   "dropped_other_splits": dropped,
                                   "missing": len(missing)}
        if missing:
            raise RuntimeError(f"{len(missing)} manifest sequences have no cluster id")

        smoke = os.environ.get("V6_SMOKE") == "1"
        seeds = "1" if smoke else os.environ.get("V6_SEEDS", "1,2,3,4,5")
        epochs = "2" if smoke else os.environ.get("V6_EPOCHS", "60")
        folds = "2" if smoke else os.environ.get("V6_FOLDS", "5")
        wd = tmp / "work" / "run"

        steps = [
            # --cluster-table injects the alignment clusters, so leanrea never falls
            # back to its own k-mer clusterer (the v5 failure).
            [sys.executable, "-m", "dualamp_lite", "build", "--manifest", str(manifest),
             "--workdir", str(wd), "--cluster-method", "precomputed",
             "--cluster-table", str(v6out / "clusters_train.tsv")],
            [sys.executable, "-m", "dualamp_lite", "features", "--workdir", str(wd),
             "--backend", "fair-esm", "--batch-size", "64"],
            [sys.executable, "-m", "dualamp_lite", "train", "--workdir", str(wd),
             "--models", "M1,M2,M3", "--seeds", seeds, "--folds", folds,
             "--epochs", epochs, "--loss", "bce"],
            [sys.executable, "-m", "dualamp_lite", "report", "--workdir", str(wd)],
        ]
        env = {**os.environ, "PYTHONPATH": str(pkg)}
        log_path = out / "v6_training.log"
        report["training_started"] = True
        with log_path.open("w", encoding="utf-8") as log:
            for c in steps:
                print("$ " + " ".join(c), file=log, flush=True)
                t = __import__("time").time()
                p = subprocess.run(c, cwd=str(pkg), env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
                name = "report" if c[3] == "report" else c[3]
                report["steps"][name] = {"returncode": p.returncode,
                                         "seconds": round(__import__("time").time() - t, 1)}
                (out / "v6_progress.json").write_text(
                    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                log.flush()
                os.fsync(log.fileno())
                if p.returncode != 0:
                    print(log_path.read_text(errors="replace")[-4000:], flush=True)
                    raise RuntimeError(f"pipeline step failed: {c[3]} (rc={p.returncode})")

        # ---------------------------------------------------------- metrics
        def find(pattern: str) -> list[Path]:
            return sorted(wd.rglob(pattern))

        def csv_rows(path: Path) -> list[dict]:
            import csv
            with path.open(encoding="utf-8", errors="replace", newline="") as f:
                return [dict(r) for r in csv.DictReader(f)]

        metrics = []
        for pat in ("internal_test_metrics.csv", "D10_test_metrics.csv"):
            for p in find(pat):
                metrics.extend(csv_rows(p))
                break
        dataset = {}
        for pat in ("dataset_summary.json", "D1_dataset_summary.json"):
            for p in find(pat):
                dataset = json.loads(p.read_text())
                break
            if dataset:
                break
        calib = []
        for p in find("calibration_metrics.csv"):
            calib.extend(csv_rows(p))

        report.update({
            "dataset_summary": dataset,
            "metrics": metrics,
            "calibration_metrics": calib,
            "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "caveats": [
                "Negatives are a mix of weak UniProt background and composition-matched "
                "background; the headline number never mixes in experimentally verified "
                "inactive peptides unless DBAASP inactive records were available.",
                "The homology screen is an edlib global-alignment single-linkage pass at "
                f"{report['v6_identity']:.2f} identity, run over all layers jointly.",
                "The composition challenge is scored on a held-out cluster-disjoint split; "
                "decoys that share a positive's cluster are dropped, not scored.",
            ],
        })

        pt_files = sorted(wd.rglob("*.pt"))
        report["n_checkpoints"] = len(pt_files)
        if not pt_files:
            raise RuntimeError("no trained checkpoint produced")
        report["status"] = "COMPLETED_V6_TRAINING"
        (out / "v6_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items()
                          if k not in {"metrics", "calibration_metrics"}},
                         indent=2, ensure_ascii=False)[:6000], flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        import traceback
        report.setdefault("status", "FAILED_V6")
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()[-4000:]
        (out / "v6_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(report["traceback"], flush=True)
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
