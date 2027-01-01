"""35-dim biophysical descriptor block - vendored verbatim from leanrea's
``dualamp_lite/biophys.py`` so a released checkpoint can be run without that repo.

Why this file is copied rather than re-derived: the released ``biophys_scaler.joblib``
was fitted on *these exact* numbers, in *this exact column order*. Any reimplementation
that differs in the fourth decimal silently shifts every input to the M3 head, and the
model still returns a number - just a wrong one. Fidelity beats elegance here.

Feature blocks (35 columns, order is load-bearing):

    AAC              20   amino-acid composition, mole percent (sums to 100)
    global            7   MW(kDa), net charge @pH7.4, pI/14, GRAVY,
                          instability/100, aromaticity, Boman index
    amphipathicity    5   hydrophobic moment(100 deg), f(KRH), f(DE),
                          f(hydrophobic), f(helix-forming)
    supplementary     3   length, (KRH - DE) count difference, instability>40 flag

Provenance of each descriptor is in ``FEATURE_NOTES`` and is reproduced in the thesis
methods section; nothing here is a black box.

Note on the "32 vs 35" discrepancy that shows up in the project plan: the plan's table
sums to 34 (a slip), and the Boman index is required separately, giving 35. The code
reports the real dimensionality rather than forcing 32.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"

#: average residue masses (Da)
RESIDUE_MASS = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "E": 129.1155, "Q": 128.1307, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}
WATER_MASS = 18.01524

#: Kyte & Doolittle (1982) hydropathy
KD_HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

#: Eisenberg et al. (1984) consensus hydrophobicity, used for the hydrophobic moment
EISENBERG = {
    "A": 0.25, "R": -1.80, "N": -0.64, "D": -0.72, "C": 0.04, "Q": -0.69,
    "E": -0.62, "G": 0.16, "H": -0.40, "I": 0.73, "L": 0.53, "K": -1.10,
    "M": 0.26, "F": 0.61, "P": -0.07, "S": -0.26, "T": -0.18, "W": 0.37,
    "Y": 0.02, "V": 0.54,
}

#: Radzicka & Wolfenden (1988) water -> cyclohexane side-chain transfer free energy
#: (kcal/mol). One fixed source, as the V3 review demanded.
BOMAN_FREE_ENERGY = {
    "A": 1.81, "R": -14.92, "N": -6.64, "D": -8.72, "C": 1.28, "Q": -5.54,
    "E": -6.81, "G": 0.94, "H": -4.66, "I": 2.95, "L": 2.35, "K": -5.55,
    "M": 2.35, "F": 2.98, "P": 0.95, "S": -3.07, "T": -2.57, "W": 2.33,
    "Y": 2.16, "V": 1.99,
}

PKA_SIDECHAIN = {"D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07, "H": 6.00,
                 "K": 10.53, "R": 12.48}
PKA_NTERM = 9.69
PKA_CTERM = 2.34
POSITIVE_RESIDUES = "KRH"
NEGATIVE_RESIDUES = "DE"
HYDROPHOBIC_RESIDUES = "AILMFWVY"
HELIX_RESIDUES = "AEMQLW"

AAC_FEATURES = [f"aac_{aa}" for aa in STANDARD_AA]
GLOBAL_FEATURES = ["mw_kda", "net_charge_ph74", "pi_norm", "gravy",
                   "instability_norm", "aromaticity", "boman_index"]
AMPHIPATHIC_FEATURES = ["hydrophobic_moment_100deg", "frac_krh", "frac_de",
                        "frac_hydrophobic", "frac_helix_forming"]
SUPPLEMENTARY_FEATURES = ["length", "charge_count_diff", "unstable_flag"]

FEATURE_NAMES: tuple[str, ...] = tuple(
    AAC_FEATURES + GLOBAL_FEATURES + AMPHIPATHIC_FEATURES + SUPPLEMENTARY_FEATURES
)
N_FEATURES = len(FEATURE_NAMES)  # 35

FEATURE_NOTES = {
    "aac": "mole percent; the 20 values sum to 100 (a linear constraint on the block)",
    "net_charge_ph74": "Henderson-Hasselbalch; N-term 9.69 / C-term 2.34, side-chain pKa fixed in code",
    "pi_norm": "isoelectric point / 14, bisection over pH 0-14",
    "instability_norm": "Biopython ProtParam instability index / 100 (Guruprasad 1990)",
    "boman_index": "Radzicka & Wolfenden 1988 transfer free energies summed / length",
    "hydrophobic_moment_100deg": "Eisenberg 1984 scale, 100 deg, 11-residue windows",
    "aliphatic_index": "computed separately, NOT in the vector: collinear with AAC",
    "dimensionality": "the plan's table sums to 34; +1 Boman index = 35 reported features",
}


# --------------------------------------------------------------------------- #
# individual descriptors
# --------------------------------------------------------------------------- #


def molecular_weight(seq: str) -> float:
    return sum(RESIDUE_MASS[aa] for aa in seq) + WATER_MASS


def gravy(seq: str) -> float:
    return sum(KD_HYDROPATHY[aa] for aa in seq) / len(seq)


def net_charge(seq: str, ph: float = 7.4) -> float:
    """Henderson-Hasselbalch net charge at ``ph`` (N-term + all ionizable groups)."""
    charge = 1.0 / (1.0 + 10 ** (ph - PKA_NTERM))
    charge -= 1.0 / (1.0 + 10 ** (PKA_CTERM - ph))
    for aa in seq:
        pka = PKA_SIDECHAIN.get(aa)
        if pka is None:
            continue
        frac_protonated = 1.0 / (1.0 + 10 ** (ph - pka))
        if aa in ("H", "K", "R"):
            charge += frac_protonated
        else:  # D, E, C, Y are negative when deprotonated
            charge -= 1.0 - frac_protonated
    return charge


def isoelectric_point(seq: str, tol: float = 1e-3) -> float:
    """Bisection on the charge function over pH 0-14."""
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if net_charge(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def aromaticity(seq: str) -> float:
    return sum(seq.count(aa) for aa in "FWY") / len(seq)


def hydrophobic_moment(seq: str, angle_deg: float = 100.0, window: int = 11) -> float:
    """Maximum Eisenberg hydrophobic moment per residue over sliding windows."""
    angle = math.radians(angle_deg)
    if len(seq) <= window:
        windows = [seq]
    else:
        windows = [seq[i: i + window] for i in range(len(seq) - window + 1)]
    best = 0.0
    for win in windows:
        sin_sum = sum(EISENBERG[aa] * math.sin((i + 1) * angle) for i, aa in enumerate(win))
        cos_sum = sum(EISENBERG[aa] * math.cos((i + 1) * angle) for i, aa in enumerate(win))
        best = max(best, math.hypot(sin_sum, cos_sum) / len(win))
    return best


def boman_index(seq: str) -> float:
    return sum(BOMAN_FREE_ENERGY[aa] for aa in seq) / len(seq)


def aliphatic_index(seq: str) -> float:
    """ExPASy ProtParam aliphatic index; not part of the 35-dim vector."""
    n = len(seq)
    pct = {aa: 100.0 * seq.count(aa) / n for aa in STANDARD_AA}
    return pct["A"] + 2.9 * pct["V"] + 3.9 * (pct["I"] + pct["L"])


def instability_index(seq: str) -> float:
    """Biopython ProtParam instability index (Guruprasad et al. 1990).

    Biopython is a hard requirement: substituting a different formula would break
    comparability with the scaler that ships with the weights, so the import
    failure is raised rather than swallowed.
    """
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "biopython is required for the instability index: pip install biopython"
        ) from exc
    return float(ProteinAnalysis(seq).instability_index())


# --------------------------------------------------------------------------- #
# vector computation
# --------------------------------------------------------------------------- #


def feature_dict(seq: str) -> dict[str, float]:
    n = len(seq)
    counts = {aa: seq.count(aa) for aa in STANDARD_AA}
    out: dict[str, float] = {f"aac_{aa}": 100.0 * counts[aa] / n for aa in STANDARD_AA}
    instab = instability_index(seq)
    out.update({
        "mw_kda": molecular_weight(seq) / 1000.0,
        "net_charge_ph74": net_charge(seq, 7.4),
        "pi_norm": isoelectric_point(seq) / 14.0,
        "gravy": gravy(seq),
        "instability_norm": instab / 100.0,
        "aromaticity": aromaticity(seq),
        "boman_index": boman_index(seq),
        "hydrophobic_moment_100deg": hydrophobic_moment(seq),
        "frac_krh": sum(counts[aa] for aa in POSITIVE_RESIDUES) / n,
        "frac_de": sum(counts[aa] for aa in NEGATIVE_RESIDUES) / n,
        "frac_hydrophobic": sum(counts[aa] for aa in HYDROPHOBIC_RESIDUES) / n,
        "frac_helix_forming": sum(counts[aa] for aa in HELIX_RESIDUES) / n,
        "length": float(n),
        "charge_count_diff": float(
            sum(counts[aa] for aa in POSITIVE_RESIDUES)
            - sum(counts[aa] for aa in NEGATIVE_RESIDUES)
        ),
        "unstable_flag": float(instab > 40.0),
    })
    return out


def compute_features(seqs: Sequence[str]) -> np.ndarray:
    """Return a ``(n_sequences, 35)`` float32 array in ``FEATURE_NAMES`` order."""
    out = np.zeros((len(seqs), N_FEATURES), dtype=np.float32)
    for i, seq in enumerate(seqs):
        values = feature_dict(seq)
        out[i] = [values[name] for name in FEATURE_NAMES]
    return out


def aliphatic_index_many(seqs: Iterable[str]) -> np.ndarray:
    return np.array([aliphatic_index(s) for s in seqs], dtype=np.float32)
