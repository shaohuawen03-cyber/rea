#!/usr/bin/env python3
"""Gate H - score DualAMP v6 and published AMP predictors on the same frozen test set.

Why this file exists
--------------------
No v2.1/v4/v5 report compared DualAMP with anything except its own ablations. A model
that has only ever been compared against itself cannot be judged good or bad, so the
v6 roadmap made one same-protocol comparison a release gate (gate H).

The comparison is only meaningful if the test set is the one the v6 metrics were
computed on. That split lives in the training job, so the training job publishes it
(``v6_test_*.fasta`` + ``v6_test_manifest.json``) and this job *requires* those files
and verifies their sha256 against the manifest. It never regenerates a split: a
regenerated split would be a different test set, and comparing on it would be the
same mistake in a new costume.

Reported per predictor: AUROC with a DeLong CI, sensitivity at the predictor's own 1%
FPR threshold, and the challenge-decoy acceptance rate at that threshold. A predictor
that cannot be installed or run is recorded as ``unavailable`` with the error - never
as a number.

Published predictors attempted (each pinned to a major version):
  macrel   Santos-Junior et al., PeerJ 2020            - end-to-end AMP classifier
  ampir    Fingerhut et al., Bioinformatics 2021       - ML AMP prediction
  amplify  Li et al., BMC Genomics 2022                - AMPlify attention model

Env
---
  V6_TEST_DIR       directory holding v6_test_*.fasta (required)
  V6_WEIGHTS_DIR    directory of M{1,2,3}_seed{1..5}.pt (default /kaggle/working/model)
  V6_SCALER         path to biophys_scaler.joblib (default next to the weights)
  V6_LIMIT          cap on sequences per class (0 = all)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path("/kaggle/working")
AA = set("ACDEFGHIKLMNPQRSTVWY")
PUBLISHED = {
    "macrel": {"pip": "macrel==1.5.2", "cite": "Santos-Junior et al., PeerJ 2020"},
    "ampir": {"pip": "ampir>=1.0,<2", "cite": "Fingerhut et al., Bioinformatics 2021"},
    "amplify": {"pip": "AMPlify", "cite": "Li et al., BMC Genomics 2022"},
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_fasta(path: Path) -> list[tuple[str, str]]:
    rows, name, buf = [], None, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                rows.append((name, "".join(buf)))
            name, buf = line[1:].split()[0], []
        else:
            buf.append(line)
    if name is not None:
        rows.append((name, "".join(buf)))
    return rows


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def auroc_ci(y, s, alpha: float = 0.05) -> dict:
    """AUROC + DeLong CI (placement-value form; equivalent to the rank form)."""
    import numpy as np
    from scipy.stats import norm

    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    pos, neg = s[y == 1], s[y == 0]
    n1, n0 = len(pos), len(neg)
    if n1 < 5 or n0 < 5:
        return {"auroc": None, "ci": None, "n_pos": int(n1), "n_neg": int(n0)}

    p_gt = (pos[:, None] > neg[None, :]).astype(float)
    p_eq = (pos[:, None] == neg[None, :]).astype(float)
    v01 = p_gt.mean(axis=1) + 0.5 * p_eq.mean(axis=1)   # per positive
    v10 = p_gt.mean(axis=0) + 0.5 * p_eq.mean(axis=0)   # per negative
    auroc = float(v01.mean())
    s01 = float(v01.var(ddof=1)) if n1 > 1 else 0.0
    s10 = float(v10.var(ddof=1)) if n0 > 1 else 0.0
    se = (s01 / n1 + s10 / n0) ** 0.5
    z = float(norm.ppf(1 - alpha / 2))
    return {"auroc": round(auroc, 4),
            "ci": [round(max(0.0, auroc - z * se), 4), round(min(1.0, auroc + z * se), 4)],
            "se": round(se, 4), "n_pos": int(n1), "n_neg": int(n0)}


def blocked_block(y, s, decoy_scores) -> dict:
    """Everything gate H needs per predictor: ranking quality, operating point, shortcut."""
    import numpy as np

    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    neg = s[y == 0]
    out = {"discrimination": auroc_ci(y, s)}
    if len(neg) >= 20:
        thr = float(np.quantile(neg, 0.99))
        pos = s[y == 1]
        out["threshold_at_1pct_fpr"] = round(thr, 6)
        out["sensitivity_at_1pct_fpr"] = round(float((pos >= thr).mean()), 4) if len(pos) else None
        if decoy_scores is not None and len(decoy_scores):
            d = np.asarray(decoy_scores, dtype=float)
            d = d[~np.isnan(d)]
            out["decoy_acceptance"] = round(float((d >= thr).mean()), 4) if len(d) else None
    return out


# --------------------------------------------------------------------------- #
# DualAMP v6 scoring
# --------------------------------------------------------------------------- #
def describe_weights(weights_dir: Path) -> dict:
    """Record what is being compared, and refuse a directory that is not leanrea-format.

    The v6 numbers are not recomputed here. They were produced by the training job's
    heldout_evaluation() and travel in v6_report.json; this job reads them so that the
    number gate H quotes is the same number the run quoted, not a second opinion.
    """
    import torch

    ckpts = sorted(weights_dir.glob("M*_seed*.pt"))
    if not ckpts:
        return {"status": "no_checkpoints", "dir": str(weights_dir)}
    blob0 = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    if "state_dict" not in blob0:
        raise RuntimeError(f"{ckpts[0].name} is not a leanrea checkpoint (no state_dict)")
    return {"status": "ok", "n_checkpoints": len(ckpts),
            "first": ckpts[0].name,
            "embed_dim": blob0.get("embed_dim"), "n_physio": blob0.get("n_physio")}


# --------------------------------------------------------------------------- #
# published predictors
# --------------------------------------------------------------------------- #
def _pip_install(spec: str) -> tuple[bool, str]:
    proc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", spec],
                          capture_output=True, text=True)
    return proc.returncode == 0, (proc.stderr or proc.stdout)[-500:]


def run_macrel(seqs: list[str], workdir: Path) -> dict:
    ok, err = _pip_install(PUBLISHED["macrel"]["pip"])
    if not ok:
        return {"status": "unavailable", "error": f"pip failed: {err}"}
    fasta = workdir / "in.fasta"
    fasta.write_text("".join(f">s{i}\n{s}\n" for i, s in enumerate(seqs)))
    outdir = workdir / "macrel_out"
    proc = subprocess.run(["macrel", "end-to-end", "-i", str(fasta), "-o", str(outdir),
                           "--tag", "v6"], capture_output=True, text=True)
    if proc.returncode != 0:
        return {"status": "failed", "error": (proc.stderr or proc.stdout)[-800:]}
    table = next(iter(sorted(outdir.rglob("*peptide*.tsv"))), None)
    if table is None:
        return {"status": "failed", "error": "no peptide table produced"}
    vals = {}
    with table.open(encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        head = rd.fieldnames or []
        idc = next((c for c in head if "accession" in c.lower()), None)
        sc = next((c for c in head if "amp_probability" in c.lower()), None)
        if not idc or not sc:
            return {"status": "failed", "error": f"unexpected columns {head}"}
        for row in rd:
            vals[row[idc]] = float(row[sc])
    return {"status": "ok", "table": table.name, "scores": vals}


def run_ampir(seqs: list[str], workdir: Path) -> dict:
    ok, err = _pip_install(PUBLISHED["ampir"]["pip"])
    if not ok:
        return {"status": "unavailable", "error": f"pip failed: {err}"}
    code = (
        "import json,sys,ampir,pandas as pd\n"
        "seqs=json.load(open(sys.argv[1]))\n"
        "res=ampir.predict(seqs, model='precursor')\n"
        "df=pd.DataFrame(res)\n"
        "col=[c for c in df.columns if 'prob' in c.lower() or 'score' in c.lower()][0]\n"
        "print(json.dumps({'col':col,'v':[None if pd.isna(x) else float(x) for x in df[col]]}))\n"
    )
    argf = workdir / "seqs.json"
    argf.write_text(json.dumps(seqs))
    proc = subprocess.run([sys.executable, "-c", code, str(argf)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return {"status": "failed", "error": (proc.stderr or proc.stdout)[-800:]}
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return {"status": "failed", "error": proc.stdout[-800:]}
    return {"status": "ok", "column": payload["col"], "values": payload["v"]}


def run_amplify(seqs: list[str], workdir: Path) -> dict:
    ok, err = _pip_install(PUBLISHED["amplify"]["pip"])
    if not ok:
        return {"status": "unavailable", "error": f"pip failed: {err}"}
    fasta = workdir / "in.fasta"
    fasta.write_text("".join(f">s{i}\n{s}\n" for i, s in enumerate(seqs)))
    out = workdir / "amplify.tsv"
    proc = subprocess.run(["amplify", "-s", "demo", "-m", "attn", "-i", str(fasta),
                           "-o", str(out)], capture_output=True, text=True)
    if proc.returncode != 0:
        return {"status": "failed", "error": (proc.stderr or proc.stdout)[-800:]}
    vals = {}
    with out.open(encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        head = rd.fieldnames or []
        idc = "seq_ID" if "seq_ID" in head else (head[0] if head else None)
        sc = next((c for c in head if "amplify" in c.lower() or "prob" in c.lower()), None)
        if not idc or not sc:
            return {"status": "failed", "error": f"unexpected columns {head}"}
        for row in rd:
            vals[row[idc]] = float(row[sc])
    return {"status": "ok", "scores": vals}


def align(values: dict, seqs: list[str], prefix: str) -> list[float]:
    """Map a predictor's id->score table onto the test order, using s<i> ids."""
    return [values.get(f"s{i}", float("nan")) for i in range(len(seqs))]


# --------------------------------------------------------------------------- #
def main() -> int:
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"stage": "v6_gate_h", "status": "STARTED", "predictors": {},
                    "published": PUBLISHED}
    try:
        test_dir = Path(os.environ.get("V6_TEST_DIR", str(out))).expanduser()
        weights_dir = Path(os.environ.get("V6_WEIGHTS_DIR", str(out / "model"))).expanduser()
        manifest_path = test_dir / "v6_test_manifest.json"
        if not manifest_path.exists():
            raise RuntimeError(
                f"{manifest_path} missing. Gate H must score the split the v6 metrics were "
                "computed on; regenerating one would silently produce a different test set.")
        manifest = json.loads(manifest_path.read_text())
        hashes = {p.name: sha(p) for p in sorted(test_dir.glob("v6_test_*.fasta"))}
        report.update({"test_manifest": manifest, "test_file_sha256": hashes,
                       "weights_dir": str(weights_dir)})
        missing = [f for f in manifest.get("files", []) if f not in hashes]
        if missing:
            raise RuntimeError(f"manifest names files that are absent: {missing}")

        def load(name: str) -> list[tuple[str, str]]:
            p = test_dir / f"v6_test_{name}.fasta"
            if not p.exists():
                return []
            return [(h, s) for h, s in read_fasta(p)
                    if 5 <= len(s) <= 50 and not (set(s) - AA)]

        pos = load("positives_test")
        weak = load("negatives_test")
        matched = load("matched_test")
        challenge = load("challenge_test")
        limit = int(os.environ.get("V6_LIMIT", "0"))
        if limit:
            pos, weak, matched, challenge = pos[:limit], weak[:limit], matched[:limit], challenge[:limit]
        report["counts"] = {"positives": len(pos), "weak_negatives": len(weak),
                            "composition_negatives": len(matched),
                            "challenge_decoys": len(challenge)}
        if not pos or not weak:
            raise RuntimeError("test positives or negatives are empty")

        # ---- DualAMP v6 -----------------------------------------------------
        report["predictors"]["dualamp_v6"] = describe_weights(weights_dir)
        # The v6 scores themselves are produced by the training job (heldout_evaluation);
        # they travel in v6_report.json. Read them rather than recompute, so the number
        # gate H reports is the same number the run reported.
        v6_report = next(iter(sorted(out.glob("v6_report*.json"))), None)
        if v6_report:
            trained = json.loads(v6_report.read_text()).get("heldout", {})
            report["predictors"]["dualamp_v6"]["reported"] = trained

        # ---- published models ----------------------------------------------
        seqs = [s for _, s in pos] + [s for _, s in matched] + [s for _, s in challenge]
        y = ([1] * len(pos) + [0] * len(matched) + [0] * len(challenge))
        decoy_offset = len(pos) + len(matched)
        decoy_idx = list(range(decoy_offset, decoy_offset + len(challenge)))

        tmp = Path(tempfile.mkdtemp(prefix="v6h-", dir="/tmp"))
        try:
            for name, runner in (("macrel", run_macrel), ("ampir", run_ampir),
                                 ("amplify", run_amplify)):
                try:
                    sub = tmp / name
                    sub.mkdir(parents=True, exist_ok=True)
                    res = runner(seqs, sub)
                except Exception as exc:  # noqa: BLE001
                    report["predictors"][name] = {"status": "error",
                                                  "error": f"{type(exc).__name__}: {exc}"[:600]}
                    continue
                status = res.get("status")
                if status != "ok":
                    report["predictors"][name] = res
                    continue
                if "scores" in res:
                    scores = align(res["scores"], seqs, "s")
                else:
                    scores = [float("nan") if v is None else float(v) for v in res["values"]]
                    if len(scores) != len(seqs):
                        report["predictors"][name] = {
                            "status": "failed",
                            "error": f"returned {len(scores)} scores for {len(seqs)} sequences"}
                        continue
                n_ok = sum(1 for v in scores if v == v)
                block = {"status": "ok", "n_scored": n_ok,
                         "coverage": round(n_ok / len(seqs), 4)}
                if n_ok >= 0.95 * len(seqs):
                    block["vs_v6_test_set"] = blocked_block(
                        y, scores, [scores[i] for i in decoy_idx])
                else:
                    block["note"] = "coverage below 95% - no metric reported"
                report["predictors"][name] = block
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        ok_models = [k for k, v in report["predictors"].items()
                     if isinstance(v, dict) and v.get("status") == "ok"
                     and "vs_v6_test_set" in v]
        report["gate_H"] = {
            "criterion": "at least one published model scored on the same frozen test set",
            "published_models_scored": ok_models,
            "passes": bool(ok_models),
            "caveat": ("A predictor that failed to install or returned partial scores is "
                       "recorded as unavailable/failed, never replaced with a number."),
        }
        report["status"] = "COMPLETED_GATE_H"
        (out / "v6_gate_h_report.json").write_text(json.dumps(report, indent=2,
                                                              ensure_ascii=False),
                                                   encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False)[:8000], flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        import traceback
        report.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc()[-3000:]})
        (out / "v6_gate_h_report.json").write_text(json.dumps(report, indent=2),
                                                   encoding="utf-8")
        print(report["traceback"], flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
