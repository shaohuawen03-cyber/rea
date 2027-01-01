"""DualAMP v6 inference - a self-contained scoring package for the released weights.

Import surface:

    from dualamp_v6 import predict_fasta, load_bundle

Nothing in here imports ``leanrea`` or ``dualamp_lite``; the architecture and the
biophysical descriptor block are vendored so that a ``.pt`` from the GitHub release
plus this directory is sufficient to reproduce a score.
"""

from __future__ import annotations

__version__ = "6.1.0"

from . import biophys, checkpoint, encoders, models, runner  # noqa: F401
from .api import load_bundle, predict_fasta, predict_sequences  # noqa: F401

__all__ = [
    "biophys", "checkpoint", "encoders", "models", "runner",
    "load_bundle", "predict_fasta", "predict_sequences", "__version__",
]
