# Third-party notices — DualAMP v6 inference package

## leanrea / dualamp-lite

`dualamp_v6/models.py`, `dualamp_v6/biophys.py` and the encoder logic in
`dualamp_v6/encoders.py` are vendored from the `dualamp-lite` package in
[hukeying85-ux/leanrea](https://github.com/hukeying85-ux/leanrea)
(branch `arena/4ecb70f1-leanrea`, revision pinned at `f610dc00b1aec3ab948a5b77574af0e644259a13`
by the training and evaluation jobs in this repository).

The upstream licence (MIT, Copyright (c) 2026 AICodeKing) is reproduced verbatim at
`licenses/leanrea-MIT.txt` in this repository.

The files are copied rather than imported for one reason: the released `.pt` checkpoints were
trained and their scaler fitted against *these exact* implementations, so a package
that ships weights without them ships something that cannot be run.

Modifications from upstream:
- M4/M5/M0 architectures and the synthetic-data generators removed; no released
  checkpoint uses them.
- `build_model` restricted to M1/M2/M3 and made to raise on unknown names rather than
  silently constructing something else.
- Loading, validation, batching, CLI and self-test added (`checkpoint.py`,
  `runner.py`, `api.py`, `predict.py`, `selftest.py`).

## fair-esm

`esm2_t12_35M_UR50D`, Meta AI Research, MIT licence.
<https://github.com/facebookresearch/esm>

## Biopython

`Bio.SeqUtils.ProtParam.ProteinAnalysis.instability_index`, Biopython licence
(Biopython License Agreement / BSD-3-Clause).
<https://biopython.org>
