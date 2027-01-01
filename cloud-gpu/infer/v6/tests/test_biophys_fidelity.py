#!/usr/bin/env python3
"""Prove the vendored biophysical block is bit-identical to leanrea's original.

The released ``biophys_scaler.joblib`` was fitted on leanrea's ``dualamp_lite.biophys``
output. If the vendored copy in ``dualamp_v6/biophys.py`` differs by even a rounding
step in one constant, every M3 score shifts - quietly, because the model still returns
a number in [0,1]. ``selftest.py`` pins one peptide; this compares the two
implementations on many, including the awkward cases.

Requires leanrea cloned locally:

    git clone --depth 1 -b arena/4ecb70f1-leanrea \
        https://github.com/hukeying85-ux/leanrea /tmp/leanrea
    python tests/test_biophys_fidelity.py --leanrea /tmp/leanrea

Exit 0 = identical, 1 = drift found, 2 = leanrea not available (skip).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from dualamp_v6 import biophys as mine  # noqa: E402
from dualamp_v6 import models as mine_models  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"

CORNER_CASES = [
    "ACDEFGHIKLMNPQRSTVWY",   # every residue once
    "A" * 50,                  # longest allowed, single residue
    "ACDEF",                   # minimum length used by this project
    "KKKKRRRRHHHH",            # all positive: pI bisection lands at the ceiling
    "DDDDEEEE",                # all negative: bisection at the floor
    "WWWWFFFFYYYY",            # aromatic-heavy
    "GGGGGGGGGG",              # single-residue, low information
    "PPPPP",                   # proline run: breaks helices, low moment
    "ACDEFGHIK",               # short mixed
    "GLWSKIKEVGKEAAKAAAKAAGKAALGAVSEAV",  # a real AMP
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leanrea", default="/tmp/leanrea")
    ap.add_argument("--random", type=int, default=200, help="random peptides to compare")
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    pkg = Path(args.leanrea) / "dualamp-lite"
    if not pkg.exists():
        print(f"SKIP: leanrea not found at {args.leanrea} (see docstring)")
        return 2
    sys.path.insert(0, str(pkg))
    try:
        from dualamp_lite import biophys as orig  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP: cannot import dualamp_lite ({type(exc).__name__}: {exc})")
        return 2

    if mine.FEATURE_NAMES != orig.FEATURE_NAMES:
        print("FAIL: FEATURE_NAMES differ")
        for a, b in zip(mine.FEATURE_NAMES, orig.FEATURE_NAMES):
            if a != b:
                print(f"  {a!r} vs {b!r}")
        return 1
    print(f"PASS: {mine.N_FEATURES} feature names identical")

    rng = random.Random(args.seed)
    seqs = list(CORNER_CASES)
    for _ in range(args.random):
        n = rng.randint(5, 50)
        seqs.append("".join(rng.choice(AA) for _ in range(n)))

    a = mine.compute_features(seqs)
    b = orig.compute_features(seqs)
    if a.shape != b.shape:
        print(f"FAIL: shape {a.shape} vs {b.shape}")
        return 1

    identical = np.array_equal(a, b)
    delta = float(np.abs(a - b).max())
    print(f"PASS: {len(seqs)} peptides, shapes {a.shape}" if identical else
          f"FAIL: max|delta| = {delta:.3e} over {len(seqs)} peptides")
    if not identical:
        bad = np.argwhere(a != b)
        for row, col in bad[:10]:
            print(f"  {seqs[row]!r} [{orig.FEATURE_NAMES[col]}] "
                  f"mine={a[row, col]!r} orig={b[row, col]!r}")
        return 1

    # descriptor-level spot checks, so a failure names the formula, not just a column
    checks = {
        "mw": (mine.molecular_weight, orig.molecular_weight),
        "gravy": (mine.gravy, orig.gravy),
        "pi": (mine.isoelectric_point, orig.isoelectric_point),
        "boman": (mine.boman_index, orig.boman_index),
        "moment": (mine.hydrophobic_moment, orig.hydrophobic_moment),
        "instability": (mine.instability_index, orig.instability_index),
        "aliphatic": (mine.aliphatic_index, orig.aliphatic_index),
    }
    for name, (f_mine, f_orig) in checks.items():
        diffs = [abs(f_mine(s) - f_orig(s)) for s in CORNER_CASES]
        worst = max(diffs)
        status = "PASS" if worst == 0.0 else "FAIL"
        print(f"{status}: {name:12s} max|d| = {worst:.3e}")
        if worst != 0.0:
            return 1

    # architectures: same keys, same order, same shapes. torch.save stores tensors in
    # state_dict order, so a reordering alone would change the file the loader accepts.
    print()
    try:
        from dualamp_lite import models as orig_models  # type: ignore
        import torch as _torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP: architecture comparison ({type(exc).__name__})")
    else:
        for name in ("M1", "M2", "M3"):
            a = mine_models.build_model(name, embed_dim=480, n_physio=35, dropout=0.3).state_dict()
            b = orig_models.build_model(name, embed_dim=480, n_physio=35, dropout=0.3).state_dict()
            same = list(a) == list(b) and all(a[k].shape == b[k].shape for k in a)
            print(f"{'PASS' if same else 'FAIL'}: {name} state_dict "
                  f"({len(a)} tensors, order and shapes)")
            if not same:
                return 1

    print("\nOK: vendored biophys and architectures match upstream.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
