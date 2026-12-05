"""The v10 fit runner must optimise the adapter and leave the backbone alone.

Both properties are invisible in a loss curve. A run that optimises only the head trains
happily, converges, and reports a frozen backbone as a trainable-backbone arm - which is
exactly the false negative this arm exists to rule out. A run whose "frozen" weights drift
is full fine-tuning wearing a LoRA label, which answers a different question entirely.

So these tests run the real runner end to end on a stand-in encoder and check the two
facts it claims, rather than trusting the code to do what it says.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
FIT = ROOT / "cloud-gpu" / "jobs" / "v10_fit_once.py"
ADAPTER = ROOT / "cloud-gpu" / "jobs" / "lora_adapter.py"

torch = pytest.importorskip("torch")

FAKE_ESM = '''
"""Stand-in for fair-esm: same surface, tiny widths, real autograd."""
import torch, torch.nn as nn, types


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)

    def forward(self, x):
        return x + 0.1 * self.q_proj(x) * torch.sigmoid(self.v_proj(x))


class FakeESM(nn.Module):
    embed_dim = 32

    def __init__(self, n_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([_Block(32) for _ in range(n_layers)])
        self.embed_tokens = nn.Embedding(40, 32)
        self.num_layers = n_layers

    def forward(self, tokens, repr_layers=None, return_contacts=False):
        x = self.embed_tokens(tokens)
        for layer in self.layers:
            x = layer(x)
        return {"representations": {i + 1: x for i in range(self.num_layers)}}


class Alphabet:
    def get_batch_converter(self):
        def convert(pairs):
            toks = [[1] + [3 + (ord(c) % 30) for c in s][:20] + [2] for _, s in pairs]
            width = max(len(t) for t in toks)
            mask = torch.full((len(toks), width), 1, dtype=torch.long)
            for i, t in enumerate(toks):
                mask[i, :len(t)] = torch.tensor(t)
            return [p[0] for p in pairs], [p[1] for p in pairs], mask
        return convert


pretrained = types.SimpleNamespace(
    load_model_and_alphabet=lambda name=None: (FakeESM(), Alphabet()),
    load_model_and_alphabet_local=lambda path=None: (FakeESM(), Alphabet()),
)
'''

FAKE_LITE = {
    "__init__.py": "",
    "config.py": '''
import dataclasses, pathlib


class Paths:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.model = self.root / "model"

    def split_features(self, split):
        return self.root / "features" / f"{split}_feat.npz"


@dataclasses.dataclass
class TrainConfig:
    batch_size: int = 8
    num_workers: int = 0
    dropout: float = 0.3
    epochs: int = 1
    lr: float = 1e-3
    seeds: tuple = (1,)
    folds: int = 1
    threshold_rule: str = "mcc"
''',
    "models.py": '''
import torch, torch.nn as nn


class Head(nn.Module):
    def __init__(self, d, n_physio, dropout=0.3):
        super().__init__()
        self.fc = nn.Linear(d + n_physio, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, residue, mask, physio, mean):
        pooled = ((residue * mask.unsqueeze(-1)).sum(1)
                  / mask.sum(1, keepdim=True).clamp(min=1))
        return self.fc(self.drop(torch.cat([pooled, physio], -1))).squeeze(-1)


def build_model(name, embed_dim=480, n_physio=35, dropout=0.3):
    return Head(embed_dim, n_physio, dropout)
''',
    "train.py": '''
import dataclasses
import numpy as np

_FIELDS = ("residue", "mask", "mean", "physio", "tokens", "labels", "clusters",
           "seq_ids", "seqs")


@dataclasses.dataclass
class Bundle:
    residue: np.ndarray
    mask: np.ndarray
    mean: np.ndarray
    physio: np.ndarray
    tokens: np.ndarray
    labels: np.ndarray
    clusters: np.ndarray
    seq_ids: np.ndarray
    seqs: np.ndarray

    def take(self, idx):
        return dataclasses.replace(
            self, **{f: getattr(self, f)[idx] for f in _FIELDS})

    def __len__(self):
        return len(self.labels)


def load_bundle(paths, split):
    data = np.load(paths.split_features(split))
    return Bundle(**{k: data[k] for k in _FIELDS})


def concat_bundles(bundles):
    return Bundle(**{f: np.concatenate([getattr(b, f) for b in bundles])
                     for f in _FIELDS})
''',
    "evaluate.py": '''
import numpy as np


def binary_metrics(y, s, thr=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(s) >= thr).astype(int)
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    auroc = ((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
             if n_pos and n_neg else float("nan"))
    return {"auroc": float(auroc), "sensitivity": 0.0, "specificity": 0.0, "mcc": 0.0,
            "f1": 0.0, "accuracy": 0.0, "precision": 0.0, "n": len(y)}


def best_threshold(y, s, rule="mcc"):
    return 0.5
''',
}


def _write_module(path: Path, files: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (path / name).write_text(body)


@pytest.fixture()
def sandbox(tmp_path):
    fake_esm = tmp_path / "fakeesm"
    fake_esm.mkdir()
    (fake_esm / "esm.py").write_text(FAKE_ESM)
    lite = tmp_path / "fakelite"
    _write_module(lite / "dualamp_lite", FAKE_LITE)

    work = tmp_path / "work"
    (work / "features").mkdir(parents=True)
    for split, n in (("train", 120), ("val", 40), ("test", 80)):
        np.savez(
            work / "features" / f"{split}_feat.npz",
            residue=np.zeros((n, 12, 32), dtype=np.float16),
            mask=np.ones((n, 12), dtype=bool),
            mean=np.zeros((n, 32), dtype=np.float32),
            physio=np.zeros((n, 5), dtype=np.float32),
            tokens=np.zeros((n, 12), dtype=np.int64),
            labels=np.array([1] * (n // 2) + [0] * (n - n // 2)),
            clusters=np.arange(n),
            seq_ids=np.array([f"{split}{i}" for i in range(n)]),
            seqs=np.array(["ACDEFGHIKLMN"[:6 + (i % 6)] for i in range(n)]),
        )
    return {"tmp": tmp_path, "esm": fake_esm, "lite": lite, "work": work}


def _run(sandbox, epochs=2):
    out = sandbox["tmp"] / "fit.json"
    env = {
        **os.environ,
        "PYTHONPATH": f"{sandbox['lite']}:{sandbox['esm']}",
        "V10_LORA_MODULE": str(ADAPTER),
        "V10_MODEL_NAME": "fake",
        "V10_REPR_LAYER": "1",
        "V10_EXPECT_EMBED_DIM": "32",
    }
    proc = subprocess.run(
        [sys.executable, str(FIT), "--workdir", str(sandbox["work"]), "--out", str(out),
         "--epochs", str(epochs), "--select-epochs", "1", "--seed", "1"],
        capture_output=True, text=True, env=env, timeout=600,
    )
    return proc, out


def test_fit_optimises_the_adapter(sandbox):
    """The adapter must be in the optimiser and must actually move."""
    proc, out = _run(sandbox)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rep = json.loads(out.read_text())

    assert rep["optimiser"]["lora_params"] > 0, "adapter absent from the optimiser"
    assert len(rep["backbone"]["adapted"]) == 4, rep["backbone"]["adapted"]
    assert rep["integrity"]["adapter_tensors_nonzero"] > 0, "no adapter tensor moved"
    # A LoRA run that trained most of the model is a full fine-tune with a new name. The
    # share is checked against the adapter's *structure* (rank-8 deltas on four projections)
    # rather than a bare ratio: the stand-in backbone is ~9.6k parameters, so the real
    # threshold of 0.25 - which holds comfortably at 35M - would flag this fixture instead
    # of a defect. The ratio that matters on the GPU box is asserted in the fit report.
    summary = rep["backbone"]["summary"]
    # 4 projections (q/v on 2 layers) x (A: 8x32 + B: 32x8) adapter parameters
    assert summary["lora_params"] == 4 * (8 * 32 + 32 * 8), summary
    assert summary["trainable_params"] == summary["lora_params"], (
        "the head must not be counted as backbone trainable parameters")


def test_fit_leaves_the_backbone_untouched(sandbox):
    """Frozen weights must be bit-identical, otherwise this is not LoRA."""
    proc, out = _run(sandbox)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rep = json.loads(out.read_text())
    assert rep["integrity"]["n_frozen_changed"] == 0
    assert rep["integrity"]["frozen_weights_changed"] == []


def test_fit_writes_the_archive_the_scorer_reads(sandbox):
    """The driver reads test_ensemble/test_labels/test_seq_ids, not probs/labels."""
    proc, _ = _run(sandbox)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    npz = sandbox["work"] / "model" / "M3_scores.npz"
    with np.load(npz, allow_pickle=True) as data:
        for key in ("test_ensemble", "test_labels", "test_seq_ids", "test_clusters"):
            assert key in data.files, f"{key} missing from the score archive"
        assert len(data["test_ensemble"]) == 80


def test_wrong_width_stops_the_run(sandbox):
    """A fallback encoder must not slip through on the GPU box, where 480 is enforced."""
    out = sandbox["tmp"] / "fit.json"
    env = {
        **os.environ,
        "PYTHONPATH": f"{sandbox['lite']}:{sandbox['esm']}",
        "V10_LORA_MODULE": str(ADAPTER),
        "V10_MODEL_NAME": "fake",
        "V10_REPR_LAYER": "1",
        # no V10_EXPECT_EMBED_DIM: the default 480 must reject the 32-wide stand-in
    }
    proc = subprocess.run(
        [sys.executable, str(FIT), "--workdir", str(sandbox["work"]), "--out", str(out),
         "--epochs", "1", "--select-epochs", "1"],
        capture_output=True, text=True, env=env, timeout=600,
    )
    assert proc.returncode != 0
    assert "residue width is 32" in proc.stderr


def test_pin_runs_between_build_and_features():
    """Ordering guard for the one bug that would silently change the denominator.

    `build` writes the split and `features` turns it into tensors, so the pin has to sit
    between them. Running build and features in one loop put the pin afterwards: the
    precheck then trained on a 1,840-peptide fold while the real run used 14,478, and
    nothing in either log would have looked wrong.
    """
    import ast

    tree = ast.parse(FIT.parent.joinpath("v10_lora_arm.py").read_text())
    order = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_run_step":
                first = node.args[0] if node.args else None
                if isinstance(first, ast.Constant):
                    order.append((node.lineno, first.value))
            elif node.func.id == "_pin_frozen_test_fold":
                order.append((node.lineno, "pin"))
    order.sort()

    # The precheck block and the main block each need build -> pin -> features.
    sequence = [name for _, name in order]
    assert sequence.count("pin") == 2, f"expected a pin in both paths, got {sequence}"
    for i, name in enumerate(sequence):
        if name == "pin":
            assert sequence[i - 1].endswith("build"), f"pin after {sequence[i - 1]}, not build"
            assert sequence[i + 1].endswith("features"), f"pin before {sequence[i + 1]}"


def test_hook_is_self_contained():
    """The hook runs inside leanrea's train.py namespace, so it must not borrow our names.

    A live run died on `NameError: MODEL_NAME` inside the appended block: the driver's
    constants are module-level in `v10_lora_arm`, and the hook is exec'd in a different
    module. Every driver constant it touches is now read from the environment instead, and
    this test fails if one drifts back.
    """
    import ast

    source = FIT.parent.joinpath("v10_lora_arm.py").read_text()
    tree = ast.parse(source)
    patch = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == "TRAIN_PATCH" for t in node.targets):
            patch = node.value.value if isinstance(node.value, ast.Constant) else None
    assert patch, "TRAIN_PATCH not found"

    driver_constants = {"MODEL_NAME", "HF_MODEL_ID", "REPR_LAYER", "EMBED_DIM",
                        "MAX_RESIDUES", "DATA", "OUT", "EXPECTED_N_TEST", "GATE_B_MASTER"}
    hook_tree = ast.parse(patch)
    # Names the hook defines itself (imports, locals, parameters).
    defined = set()
    for node in ast.walk(hook_tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                defined.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.FunctionDef):
            defined.add(node.name)

    leaked = {n for n in driver_constants
              if n in {x.id for x in ast.walk(hook_tree) if isinstance(x, ast.Name)
                       and isinstance(x.ctx, ast.Load)} and n not in defined}
    assert not leaked, f"the hook reads driver-only names: {sorted(leaked)}"


def test_epoch_is_selected_not_fixed(sandbox):
    """The arm must pick an epoch count, because fixing it produced a fake zero.

    The first live run trained all 60 epochs: training loss reached 1e-5, every prediction
    saturated, the 1%-FPR threshold landed on the saturated maximum, and the strict
    sensitivity came back as exactly 0.0 while AUROC stayed at 0.899. That number would have
    "closed the exclusion chain" on a bug. C1's own rule picked epoch 9-11 of 60.
    """
    proc, out = _run(sandbox, epochs=6)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rep = json.loads(out.read_text())

    sel = rep["selection"]
    assert sel["epoch_pick"] >= 1
    assert sel["epoch_pick"] <= 6
    assert sel["val_aurocs"], "no per-epoch validation was recorded"
    # A threshold on a saturated holdout is not identifiable; the run must say so rather
    # than quietly return whatever number comes out.
    assert "holdout_frac_saturated" in sel
    assert rep["fit"]["epochs_run"] == sel["epoch_pick"]


def test_checkpoint_carries_the_adapter(sandbox):
    """A head-only checkpoint would load into a frozen backbone and score something else.

    The first complete v10 run trained for 47 minutes and exported nothing at all, so the
    weights were gone the moment the session ended. Both halves are pinned here: the
    checkpoint must contain the adapter tensors, and the driver must move it into the run
    directory where relay can collect it.
    """
    proc, out = _run(sandbox, epochs=2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rep = json.loads(out.read_text())

    ckpt = rep.get("checkpoint")
    assert ckpt, "the fit reported no checkpoint"
    # The name must be arm-specific. Every earlier arm writes M3_seedN.pt into its own
    # workdir; the release packer dedupes by basename across the shared results tree and
    # aborts when two copies differ, so a generic name makes the weights unpublishable.
    assert ckpt["path"].startswith("LORA_M3_seed"), ckpt["path"]
    assert ckpt["n_adapter_tensors"] > 0
    assert "adapter_state_dict" in json.dumps(ckpt) or ckpt["n_adapter_tensors"] > 0

    # And the driver side: the copy must happen before scoring, or a run that scores
    # badly can fail before the weights are ever written out.
    src = (ROOT / "cloud-gpu/jobs/v10_lora_arm.py").read_text()
    assert 'out / ckpt_src.name' in src
    assert src.index("ckpt_src.exists()") < src.index("_score_and_evaluate(pkg, work, out")


def test_no_local_import_shadows_the_checkpoint_copy():
    """A function-local `import shutil as _sh` made the checkpoint copy unbound.

    Python treats any import inside a function as an assignment to that name for the WHOLE
    function, so a local alias with the same name as a module-level one leaves the module
    alias unbound at every earlier use. The run trained to completion and then died on the
    copy - the one step whose job was to save the weights.
    """
    import ast

    src = (ROOT / "cloud-gpu/jobs/v10_lora_arm.py").read_text()
    tree = ast.parse(src)

    toplevel = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            toplevel |= {a.asname or a.name.split(".")[0] for a in node.names}

    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                for a in sub.names:
                    bound = a.asname or a.name.split(".")[0]
                    if bound in toplevel:
                        offenders.append((node.name, bound))
    assert not offenders, f"function-local imports shadow module aliases: {offenders}"
