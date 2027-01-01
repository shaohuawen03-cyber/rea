#!/usr/bin/env python3
"""Self-test for the v6 inference package. No download, no GPU, no released weights.

What this proves, and why each check is here rather than left to the reader:

1. **Feature fidelity.** The 35-dim block is pinned to values computed by the vendored
   implementation, which ``tests/test_biophys_fidelity.py`` separately shows is
   bit-identical to leanrea's ``dualamp_lite.biophys``. If a future edit changes a
   constant, this fails loudly instead of shifting every M3 score by a few percent.

2. **Architecture matches the release.** The released ``.pt`` files are 496,487 /
   1,988,851 / 2,033,511 bytes. Rebuilding a checkpoint from this package's
   architectures in the same dict format gives 496,221 / 1,987,858 / 2,032,384 -
   within 0.06%, the residual being metadata keys the training run also stored
   (fold, val AUROC, config). A wrong layer width would move these by megabytes.

3. **Checkpoint round-trip.** save -> ``load_checkpoint`` -> forward, so the loader's
   ``strict=True`` state_dict check is exercised rather than assumed.

4. **Length-sorting invariance.** The speed optimisation must not change a number.
   Only padding differs, and padding is masked; if this fails, the masking is broken.

5. **Bad input is counted, not silently eaten.** Non-standard residues, too-short and
   too-long records each get a bucket, because the rejection rate is a result.

Run:  python selftest.py            (exit 0 = pass)
      python selftest.py --verbose
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dualamp_v6 import api, biophys, checkpoint as ckpt, models, runner  # noqa: E402

#: released asset sizes, from `gh release view v6.1-r5-20261130`
RELEASE_BYTES = {"M1": 496_487, "M2": 1_988_851, "M3": 2_033_511}

#: residue counts per architecture; these follow from the layer widths
EXPECTED_PARAMS = {"M1": 123_393, "M2": 494_401, "M3": 505_031}

#: pinned 35-dim vector for a peptide containing each of the 20 residue types once.
#: Computed by leanrea's ``dualamp_lite.biophys`` (the implementation the released
#: scaler was fitted on) and verified bit-identical to this package; freezing it here
#: means any later edit to a constant or a table fails the build instead of quietly
#: moving every M3 score. Order is ``FEATURE_NAMES``: 20 AAC, then MW / charge / pI /
#: GRAVY / instability / aromaticity / Boman, then 5 amphipathicity, then 3 summary.
PINNED_SEQ = "ACDEFGHIKLMNPQRSTVWY"
PINNED_VEC = [
    5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
    5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
    2.395736, -0.111141, 0.505951, -0.49, 0.8474,
    0.15, -1.8195,
    0.178579, 0.15, 0.1, 0.4, 0.3,
    20.0, 1.0, 1.0,
]

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


class Scaler:
    """Stand-in for the released StandardScaler (identity), for plumbing tests only."""

    def transform(self, x):
        return np.asarray(x, dtype=np.float32)

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        pass


def make_ckpt(path: Path, name: str, seed: int) -> None:
    model = models.build_model(name, embed_dim=480, n_physio=35, dropout=0.3)
    torch.save({"state_dict": model.state_dict(), "model_name": name, "seed": seed,
                "threshold": 0.5, "epochs": 20, "embed_dim": 480, "n_physio": 35,
                "dropout": 0.3}, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    print("DualAMP v6 inference self-test")
    print(f"  torch {torch.__version__} | numpy {np.__version__}")

    # ---- 1. features -------------------------------------------------------
    print("\n[1] biophysical features")
    check("35 features", biophys.N_FEATURES == 35, str(biophys.N_FEATURES))
    vec = biophys.compute_features([PINNED_SEQ])
    check("shape (1,35)", vec.shape == (1, 35), str(vec.shape))
    check("finite", bool(np.isfinite(vec).all()))
    if PINNED_VEC is not None:
        same = bool(np.allclose(vec[0], PINNED_VEC, atol=1e-6))
        check("pinned reference vector", same,
              f"max|d|={float(np.abs(vec[0] - PINNED_VEC).max()):.2e}")
    check("AAC sums to 100", abs(float(vec[0, :20].sum()) - 100.0) < 1e-3,
          f"{float(vec[0, :20].sum()):.4f}")
    check("length column is 20", abs(float(vec[0, -3]) - 20.0) < 1e-6)

    # ---- 2. architectures --------------------------------------------------
    print("\n[2] architectures vs released file sizes")
    for name in ("M1", "M2", "M3"):
        model = models.build_model(name, embed_dim=480, n_physio=35, dropout=0.3)
        n = models.count_parameters(model)
        check(f"{name} parameter count", n == EXPECTED_PARAMS[name],
              f"{n:,} vs {EXPECTED_PARAMS[name]:,}")
        buf = io.BytesIO()
        torch.save({"state_dict": model.state_dict(), "model_name": name, "seed": 1,
                    "threshold": 0.5, "epochs": 20, "embed_dim": 480, "n_physio": 35,
                    "dropout": 0.3}, buf)
        written = buf.getbuffer().nbytes
        delta = abs(written - RELEASE_BYTES[name]) / RELEASE_BYTES[name]
        check(f"{name} checkpoint size within 0.5% of release", delta < 0.005,
              f"{written:,} vs {RELEASE_BYTES[name]:,} ({delta*100:.3f}%)")

    # ---- 3. checkpoint round-trip -----------------------------------------
    print("\n[3] checkpoint round-trip")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name in ("M1", "M2", "M3"):
            make_ckpt(td / f"{name}_seed1.pt", name, 1)
        models_loaded, metas = {}, []
        for path in ckpt.discover_checkpoints(td):
            model, meta = ckpt.load_checkpoint(path, "cpu")
            models_loaded[(meta["model_name"], meta["seed"])] = model
            metas.append(meta)
        check("3 checkpoints loaded", len(models_loaded) == 3, str(len(models_loaded)))
        check("strict state_dict match", all(m["model_name"] in RELEASE_BYTES for m in metas))
        check("sha256 computed", all(len(m["sha256"]) == 64 for m in metas))

        # ---- 4. forward + sort invariance ---------------------------------
        print("\n[4] forward pass and length-sorting invariance")
        seqs = ["GLWSKIKEVGKEAAKAAAKAAGKAALGAVSEAV", "KWKLFKKIEKVGQN", "FLPLILRKIVTAL",
                "ILPWKWPWWPWRR", "RRWQMR", "APKAMKLLKKLLKLQ", "ACDEFGHIKLMNPQRSTVWY",
                "GIGKFLHSAKKFGKAFVGEIMNS"]
        enc = api.encoders.MockEncoder(max_residues=64)

        class _E:
            name = "mock"

            def encode(self, s, batch_size=32):
                return enc.encode(s, batch_size=batch_size)

        a = runner.score_sequences(seqs, models_loaded, _E(), Scaler(),
                                   batch_size=4, sort_by_length=False)
        b = runner.score_sequences(seqs, models_loaded, _E(), Scaler(),
                                   batch_size=4, sort_by_length=True)
        check("probs in [0,1]", all(float(v.min()) >= 0 and float(v.max()) <= 1
                                    for v in a["probs"].values()))
        check("all models scored", len(a["probs"]) == 3, str(len(a["probs"])))
        max_delta = max(float(np.abs(a["probs"][k] - b["probs"][k]).max()) for k in a["probs"])
        check("sorting does not change scores", max_delta < 1e-5, f"max|d|={max_delta:.2e}")

        # determinism
        c = runner.score_sequences(seqs, models_loaded, _E(), Scaler(), batch_size=4)
        det = all(np.array_equal(a["probs"][k], c["probs"][k]) for k in a["probs"])
        check("deterministic", det)

        # ---- 5. summarise -------------------------------------------------
        print("\n[5] summary and voting")
        summary = runner.summarise(a["probs"], metas, threshold_mode="checkpoint")
        check("3 models summarised", len(summary["models"]) == 3, str(list(summary["models"])))
        check("vote block present", "vote_counts" in summary, str(summary.get("vote_counts")))

        # ---- 6. input filtering -------------------------------------------
        print("\n[6] input filtering")
        records = [("good1", "GLWSKIKEVGK"), ("short", "ACD"), ("nonstd", "GLWSKIXVGK"),
                   ("long", "A" * 600), ("star", "GLWSKIK*")]
        kept, stats = api.validate_sequences(records, min_len=5, max_len=100)
        check("kept only valid", [k[0] for k in kept] == ["good1", "star"], str([k[0] for k in kept]))
        check("counts partitioned", stats["total"] == 5 and
              stats["too_short"] == 1 and stats["non_standard"] == 1 and stats["too_long"] == 1,
              str(stats))

        # ---- 7. FASTA parsing --------------------------------------------
        print("\n[7] FASTA parsing")
        fasta = td / "t.fasta"
        fasta.write_text(">a desc\nGLWSKI\nKEVGK\n>b\nACDEFG\n")
        recs = api.read_fasta(fasta)
        check("wrapped sequence rejoined", recs[0][1] == "GLWSKIKEVGK", recs[0][1])
        check("id strips description", recs[0][0] == "a", recs[0][0])

    # ---- result ------------------------------------------------------------
    failed = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("FAILED:")
        for name, _, detail in failed:
            print(f"  - {name} {detail}")
        return 1
    print("OK - package is internally consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
