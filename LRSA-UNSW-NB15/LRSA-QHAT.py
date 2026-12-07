#!/usr/bin/env python3
"""UNSW-NB15 LRSA-QHAT continual learning benchmark & validation suite.

Adapted to the 6-qubit, 10-task UNSW-NB15 protocol (unsw_qcl_v2/unsw_qhat_tasks.npz),
preserving matched seeds, task sequences, epoch budgets, and evaluation metrics
alongside full LRSA-QHAT+ diagnostics, ablations, and budget sweeps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
import pennylane as qml
import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from scipy import stats
import sklearn
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

# Matched UNSW-NB15 experimental protocol (same seeds, budgets, qubits, and task orders).
SEEDS = [11, 123, 66, 24, 0]
EXTENDED_SEEDS = [11, 123, 66, 24, 0, 7, 19, 37, 73, 99]
TUNE_SEEDS = [42, 100, 2023]

LR = 0.01
ADAPTER_LR_MULT = 2.5       # faster convergence for zero-init task adapters (LoRA+ style)
OLD_HEAD_LR = 0.001         # low-LR replay refinement for previously learned binary task heads
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 2.0
BATCH_SIZE = 4
REPLAY_BATCH_SIZE = 8       # balanced replay minibatch (4 + 4) reduces rehearsal variance
EVAL_BATCH_SIZE = 256
S_MIN = 1.0
S_MAX = 100.0               # smooth continuous ramp across task steps (no epoch-boundary reset)
MASK_INIT_BIAS = 2.0        # sigmoid(2.0) ~= 0.88: unseen tasks inherit active shared circuit
C_REG = 0.05                # base capacity regularization weight
TARGET_RHO = 0.70           # target cumulative occupancy for occupancy-aware regularization
LAMBDA_BUDGET = 1.0         # quadratic budget penalty weight above target occupancy rho
Q_CAP_WEIGHT = 0.5          # quantum capacity penalty share
C_CAP_WEIGHT = 0.5          # classical capacity penalty share
EPOCHS = 4                  # Table 1 matched budget
SEQ_EPOCHS = 2              # Table 2 matched budget
RESIDUAL_SCALE = 1.5        # radians bound for orthonormal quantum angle residual
FILM_SCALE = 0.5            # bounded low-rank classical FiLM modulation

MODES = ['qhat', 'full', 'lrsa-mask', 'lrsa', 'full-transfer', 'lrsa-transfer']
FULL_MODES = ('qhat', 'full', 'full-transfer')
TRANSFER_MODES = ('full-transfer', 'lrsa-transfer')
RESIDUAL_MODES = ('lrsa', 'lrsa-transfer')

MEMORY_PER_CLASS = 16       # 32 prototype-herded exemplars/task
REPLAY_WEIGHT = 0.6         # joint rehearsal weight supporting positive BWT
KD_WEIGHT = 0.5             # CL-LoRA style logit knowledge distillation weight
FEAT_KD_WEIGHT = 0.25       # hidden representation distillation weight
KD_TEMP = 2.0               # distillation temperature
EWC_LAMBDA = 0.05           # diagonal Fisher consolidation weight on shared parameters
FISHER_BETA = 1.0           # importance damping factor for Fisher-aware adaptive release
LABEL_SMOOTHING = 0.05      # prevents overconfidence on noisy 4-sample minibatches
RELEASE_FLOORS = [0.15, 0.30]
TRANSFER_TOLERANCE = 0.01

NAMES = {
    'qhat': 'QHAT (original gradient protection)',
    'full': 'QHAT (enhanced update-protected)',
    'lrsa-mask': 'LRSA masks only (orthogonal basis)',
    'lrsa': 'LRSA-QHAT (replay-free, dual-adapter)',
    'lrsa-transfer': 'LRSA-QHAT+ (occupancy-reg, Fisher-release, KD-replay)',
    'full-transfer': 'QHAT+ (enhanced update-protected, tuned transfer)',
}

NUM_QUBITS = 6
FEATURE_DIM = 2 ** NUM_QUBITS
READOUT_DIM = 2 * NUM_QUBITS  # PauliZ + PauliX observables (12)
HIDDEN_DIM = NUM_QUBITS
DEFAULT_QUANTUM_BUDGET = 4 * NUM_QUBITS  # 24 rotation angles
NUM_TASKS_EXPECTED = 10
NUM_CLASSES = 2
DATA_PATH = Path('unsw_qcl_v2/unsw_qhat_tasks.npz')
ORDERS = [
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    [1, 5, 3, 7, 2, 8, 4, 9, 6, 10],
    [1, 9, 8, 7, 6, 5, 4, 3, 2, 10],
    [1, 3, 6, 9, 2, 5, 8, 4, 7, 10],
    [1, 7, 4, 9, 5, 2, 6, 3, 8, 10],
]
METRIC_NAMES = ['Avg ACC', 'F1-Score', 'Precision', 'Recall', 'BWT', 'FWT']

QUANTUM_BUDGET_SWEEP = [6, 12, 18, 24]
HIDDEN_WIDTH_SWEEP = [2, 3, 4, 6]
GRAPH01_HIDDEN_WIDTHS = (4, 6, 16, 32)


def order_label(order: list[int]) -> str:
    return '-'.join(str(t + 1) for t in order)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def make_orthogonal_basis(rows: int, cols: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Fixed deterministic orthonormal basis via SVD using an isolated generator."""
    m = torch.randn((rows, cols), generator=generator)
    u, _, vh = torch.linalg.svd(m, full_matrices=False)
    return (u @ vh).contiguous()


def make_quantum_budget_mask(q: int, quantum_budget: int) -> torch.Tensor:
    """Layer-major boolean mask of shape (q, 4) activating exactly `quantum_budget` angles."""
    total = 4 * q
    if not 1 <= quantum_budget <= total:
        raise ValueError(f'quantum_budget must be in [1, {total}], got {quantum_budget}')
    mask = torch.zeros((q, 4), dtype=torch.bool)
    count = 0
    for layer in range(4):
        for qubit in range(q):
            if count < quantum_budget:
                mask[qubit, layer] = True
                count += 1
    return mask


# ---------------------------------------------------------------------------
# Semantic class mapping, normalization, and strict validation
# ---------------------------------------------------------------------------
def _strip_task_prefixes(text: str) -> str:
    return re.sub(r'^(?:task[_-]?\d+[_-]+)+', '', text.strip(), flags=re.IGNORECASE)


def _clean_service_name(name: str) -> str:
    cleaned = _strip_task_prefixes(name)
    cleaned = re.sub(r'[_]+', ' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip(' -')
    return cleaned


def _canonical_class_key(name: str) -> str:
    return re.sub(r'[\s_-]+', ' ', _clean_service_name(name)).strip().lower()


def _parse_pair_from_prefix(prefix: str, task_num: int) -> tuple[str, str] | None:
    """Parse (class0, class1) names from a task prefix, removing repeated task_N_ prefixes."""
    body = _strip_task_prefixes(prefix)
    body = body.strip('_- ')
    if not body:
        return None
    for pattern in (
        r'(?:_vs_|-vs-|\s+vs\s+|_versus_|__)',
        r'_v_',
        r'_and_',
        r'-',
    ):
        parts = [p.strip('_- ') for p in re.split(pattern, body, flags=re.IGNORECASE) if p.strip('_- ')]
        if len(parts) == 2:
            return _clean_service_name(parts[0]), _clean_service_name(parts[1])
    parts = [p.strip() for p in body.split('_') if p.strip()]
    if len(parts) == 2:
        return _clean_service_name(parts[0]), _clean_service_name(parts[1])
    return None


def _validate_raw_pairs(
    pairs: list[tuple[str, str]],
    n: int,
    source: str,
) -> list[tuple[str, str]]:
    if len(pairs) != n:
        raise ValueError(f'Semantic pairs from {source}: expected {n} tasks, got {len(pairs)}')
    cleaned_pairs: list[tuple[str, str]] = []
    for idx, (raw0, raw1) in enumerate(pairs, 1):
        c0 = _clean_service_name(str(raw0))
        c1 = _clean_service_name(str(raw1))
        if not c0 or not c1:
            raise ValueError(f'Task {idx} ({source}): empty class name in {(raw0, raw1)!r}')
        if _canonical_class_key(c0) == _canonical_class_key(c1):
            raise ValueError(f'Task {idx} ({source}): label 0 and label 1 collapsed to same class: {(c0, c1)!r}')
        for tok in (c0, c1):
            if re.match(r'^task[\s_-]*\d+', tok, flags=re.IGNORECASE):
                raise ValueError(
                    f'Task {idx} ({source}): residual task prefix detected in class name {tok!r}.'
                )
        cleaned_pairs.append((c0, c1))
    return cleaned_pairs


def _extract_raw_task_pairs(
    data,
    prefixes: list[str],
    override_spec: str | None,
    include_test: bool = False,
) -> tuple[list[tuple[str, str]], str]:
    """Extract and validate per-task (label_0, label_1) pairs from override, .npz metadata, or prefixes."""
    n = len(prefixes)
    if override_spec is not None:
        raw_tasks = [item.strip() for item in override_spec.split(';') if item.strip()]
        if len(raw_tasks) != n:
            raise ValueError(f'--task-classes expected {n} semicolon-separated pairs, got {len(raw_tasks)}')
        pairs = []
        for idx, item in enumerate(raw_tasks, 1):
            parts = [p.strip() for p in item.split(',') if p.strip()]
            if len(parts) != 2:
                raise ValueError(f'--task-classes task {idx} must have 2 comma-separated classes, got: {item!r}')
            pairs.append((parts[0], parts[1]))
        return _validate_raw_pairs(pairs, n, 'cli_override'), 'cli_override'

    # 1. Per-sample original/global label arrays aligned with binary labels across all loaded splits.
    splits_to_check = ['train', 'validation'] + (['test'] if include_test else [])
    for suffix in ('orig_y', 'global_y', 'raw_y', 'raw_label', 'service', 'attack', 'class', 'semantic_y'):
        if all(f'{p}_{suffix}_train' in data.files for p in prefixes):
            pairs = []
            ok = True
            for p in prefixes:
                task_pair = None
                for split in splits_to_check:
                    sem_key = f'{p}_{suffix}_{split}'
                    bin_key = f'{p}_y_{split}'
                    if sem_key not in data.files or bin_key not in data.files:
                        continue
                    bin_y = np.asarray(data[bin_key]).reshape(-1)
                    sem_y = np.asarray(data[sem_key]).reshape(-1)
                    if sem_y.shape != bin_y.shape:
                        ok = False
                        break
                    u0 = np.unique(sem_y[bin_y == 0])
                    u1 = np.unique(sem_y[bin_y == 1])
                    if len(u0) != 1 or len(u1) != 1:
                        ok = False
                        break
                    cur_pair = (str(u0[0]).strip(), str(u1[0]).strip())
                    if task_pair is None:
                        task_pair = cur_pair
                    elif (_canonical_class_key(task_pair[0]) != _canonical_class_key(cur_pair[0])
                          or _canonical_class_key(task_pair[1]) != _canonical_class_key(cur_pair[1])):
                        raise ValueError(
                            f'Binary label ordering mismatch on {p}/{split}: '
                            f'expected {task_pair}, got {cur_pair}'
                        )
                if not ok or task_pair is None:
                    ok = False
                    break
                pairs.append(task_pair)
            if ok:
                return _validate_raw_pairs(pairs, n, f'npz_per_sample:{suffix}'), f'npz_per_sample:{suffix}'

    # 2. Explicit per-task class-name arrays (length 2) in the .npz archive.
    for suffix in ('class_names', 'classes', 'label_names', 'labels', 'services', 'attacks', 'pair'):
        if all(f'{p}_{suffix}' in data.files for p in prefixes):
            pairs = []
            ok = True
            for p in prefixes:
                arr = np.asarray(data[f'{p}_{suffix}']).reshape(-1)
                if len(arr) != 2:
                    ok = False
                    break
                pairs.append((str(arr[0]).strip(), str(arr[1]).strip()))
            if ok:
                return _validate_raw_pairs(pairs, n, f'npz_per_task:{suffix}'), f'npz_per_task:{suffix}'

    # 3. Global 2D array or JSON metadata key in the .npz archive.
    for key in ('task_classes', 'task_pairs', 'class_pairs', 'task_services', 'task_attacks', 'task_label_names'):
        if key in data.files:
            arr = np.asarray(data[key])
            if arr.shape == (n, 2):
                pairs = [(str(row[0]).strip(), str(row[1]).strip()) for row in arr]
                return _validate_raw_pairs(pairs, n, f'npz_global:{key}'), f'npz_global:{key}'

    for key in ('metadata', 'task_metadata'):
        if key in data.files:
            try:
                raw_meta = data[key].item() if np.asarray(data[key]).ndim == 0 else str(data[key])
                meta = json.loads(raw_meta) if isinstance(raw_meta, str) else None
                if isinstance(meta, dict):
                    for subkey in ('task_classes', 'task_pairs', 'class_pairs', 'task_services', 'task_attacks'):
                        if subkey in meta and len(meta[subkey]) == n:
                            pairs = [(str(row[0]).strip(), str(row[1]).strip()) for row in meta[subkey]]
                            return _validate_raw_pairs(pairs, n, f'npz_json:{key}.{subkey}'), f'npz_json:{key}.{subkey}'
            except ValueError:
                raise
            except Exception:
                pass

    # 4. Parse class names from the task prefixes (stripping repeated task_N_ prefixes).
    parsed = [_parse_pair_from_prefix(p, i + 1) for i, p in enumerate(prefixes)]
    if all(item is not None for item in parsed):
        return _validate_raw_pairs(parsed, n, 'task_prefixes'), 'task_prefixes'  # type: ignore[arg-type]

    raise ValueError(
        'Could not automatically infer semantic class pairs for --semantic-head.\n'
        f'Detected prefixes: {prefixes}\n'
        f'Available .npz keys (first 30): {data.files[:30]}\n'
        'Pass explicit pairs via --task-classes "c0,c1;c2,c3;..." (one pair per task) '
        'or disable with --no-semantic-head.'
    )


def resolve_task_class_mapping(
    data,
    prefixes: list[str],
    semantic_head: bool | None,
    override_spec: str | None = None,
    include_test: bool = False,
    expected_semantic_classes: int | None = None,
) -> tuple[list[tuple[int, int]] | None, list[str] | None, str | None]:
    """Build deterministic, validated (label_0_id, label_1_id) semantic class indices across tasks.

    When semantic_head is None (auto mode) and no explicit override/assertion was given,
    falls back cleanly to the 2-output binary shared head if semantic pairs are absent.
    """
    if semantic_head is False:
        return None, None, None

    strict_required = (
        semantic_head is True
        or override_spec is not None
        or expected_semantic_classes is not None
    )
    try:
        raw_pairs, source = _extract_raw_task_pairs(
            data, prefixes, override_spec, include_test=include_test
        )
    except ValueError:
        if strict_required:
            raise
        print(
            'INFO: Semantic class pairs not found in UNSW-NB15 .npz metadata/prefixes; '
            'using standard 2-class shared head (pass --task-classes to enable semantic head).',
            flush=True,
        )
        return None, None, None

    # Cross-check parsed prefix names when metadata/override was used (warns on ordering flip).
    if source != 'task_prefixes':
        prefix_pairs = [_parse_pair_from_prefix(p, i + 1) for i, p in enumerate(prefixes)]
        if all(item is not None for item in prefix_pairs):
            for idx, (m_pair, p_pair) in enumerate(zip(raw_pairs, prefix_pairs), 1):
                mk = (_canonical_class_key(m_pair[0]), _canonical_class_key(m_pair[1]))
                pk = (_canonical_class_key(p_pair[0]), _canonical_class_key(p_pair[1]))  # type: ignore[index]
                if mk == (pk[1], pk[0]):
                    print(
                        f'WARNING: Task {idx} binary label order from {source} {m_pair} '
                        f'is reversed relative to prefix {p_pair}; trusting {source}.',
                        flush=True,
                    )

    all_tokens = [tok for pair in raw_pairs for tok in pair]
    if all(re.fullmatch(r'\d+', tok) for tok in all_tokens):
        int_pairs = [(int(c0), int(c1)) for c0, c1 in raw_pairs]
        unique_ids = sorted({c for pair in int_pairs for c in pair})
        remap = {cid: idx for idx, cid in enumerate(unique_ids)}
        index_pairs = [(remap[c0], remap[c1]) for c0, c1 in int_pairs]
        canonical_names = [f'class_{cid}' for cid in unique_ids]
    else:
        name_to_id: dict[str, int] = {}
        canonical_names = []
        index_pairs = []
        for c0, c1 in raw_pairs:
            ids = []
            for raw_name in (c0, c1):
                key = _canonical_class_key(raw_name)
                if key not in name_to_id:
                    name_to_id[key] = len(canonical_names)
                    canonical_names.append(raw_name)
                ids.append(name_to_id[key])
            index_pairs.append((ids[0], ids[1]))

    if expected_semantic_classes is not None and len(canonical_names) != expected_semantic_classes:
        raise ValueError(
            f'Expected {expected_semantic_classes} unique semantic classes, '
            f'got {len(canonical_names)}: {canonical_names} (pairs={index_pairs}, source={source})'
        )
    return index_pairs, canonical_names, source


def load_tasks(
    path: Path,
    q: int,
    n: int,
    include_test: bool,
    semantic_head: bool | None = None,
    task_classes_override: str | None = None,
    expected_semantic_classes: int | None = None,
):
    """Consume the already prepared splits; reject malformed/missing data."""
    tasks = []
    prefixes = []
    with np.load(path, allow_pickle=False) as data:
        for t in range(1, n + 1):
            found = [
                k[:-8] for k in data.files
                if k.startswith(f'task_{t}_') and k.endswith('_X_train')
            ]
            if len(found) != 1:
                raise ValueError(f'Task {t}: expected exactly one training prefix: {found}')
            prefix = found[0]
            prefixes.append(prefix)
            parts = {}
            for split in ['train', 'validation'] + (['test'] if include_test else []):
                x = np.asarray(data[f'{prefix}_X_{split}'], dtype=np.float32)
                raw_y = np.asarray(data[f'{prefix}_y_{split}'])
                if x.ndim != 2 or x.shape[1] != 2 ** q or raw_y.shape != (len(x),) or not len(x):
                    raise ValueError(f'{prefix}/{split}: invalid shapes or empty split')
                if not np.isfinite(x).all() or not np.allclose(
                        np.linalg.norm(x.astype(np.float64), axis=1), 1, atol=1e-5, rtol=0):
                    raise ValueError(f'{prefix}/{split}: expected finite, unit-norm amplitudes')
                if not np.array_equal(np.unique(raw_y), [0, 1]):
                    raise ValueError(f'{prefix}/{split}: expected both binary labels')
                wkey = f'{prefix}_raw_group_weight_{split}'
                weight = np.asarray(data[wkey], dtype=np.float64) if wkey in data else None
                if weight is not None and (weight.shape != raw_y.shape or
                        not np.isfinite(weight).all() or np.any(weight <= 0)):
                    raise ValueError(f'{prefix}/{split}: invalid raw group weights')
                parts[split] = (
                    torch.from_numpy(x.copy()),
                    torch.from_numpy(raw_y.astype(np.int64)),
                    weight,
                )
            tasks.append(parts)
        task_class_indices, semantic_class_names, mapping_source = resolve_task_class_mapping(
            data,
            prefixes,
            semantic_head=semantic_head,
            override_spec=task_classes_override,
            include_test=include_test,
            expected_semantic_classes=expected_semantic_classes,
        )
    return tasks, task_class_indices, semantic_class_names, prefixes, mapping_source


def make_circuit(q: int):
    """6-qubit ansatz with ring + stride-2 CNOT entanglement and dual Z+X readout."""
    dev = qml.device('default.qubit', wires=q)

    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circuit(inputs, weights):
        qml.AmplitudeEmbedding(features=inputs, wires=range(q), normalize=True)
        for i in range(q):
            qml.RY(weights[i, 0], wires=i)
        for i in range(q):
            qml.RZ(weights[i, 1], wires=i)
        for i in range(q):
            qml.CNOT(wires=[i, (i + 1) % q])
        for i in range(q):
            qml.RY(weights[i, 2], wires=i)
        for i in range(q):
            qml.CNOT(wires=[i, (i + 2) % q])
        for i in range(q):
            qml.RY(weights[i, 3], wires=i)
        return ([qml.expval(qml.PauliZ(i)) for i in range(q)] +
                [qml.expval(qml.PauliX(i)) for i in range(q)])

    return circuit


# ---------------------------------------------------------------------------
# Configurable quantum/classical budgets + isolated basis RNGs
# ---------------------------------------------------------------------------
class LRSAQHAT(nn.Module):
    def __init__(
        self,
        q: int,
        n: int,
        rank: int = 4,
        mode: str = 'lrsa-transfer',
        hidden_dim: int = HIDDEN_DIM,
        quantum_budget: int | None = None,
        task_class_indices: list[tuple[int, int]] | None = None,
        num_semantic_classes: int | None = None,
        use_residual: bool = True,
        use_film: bool = True,
        basis_seed: int = 0,
        build_circuit: bool = True,
    ):
        super().__init__()
        if quantum_budget is None:
            quantum_budget = 4 * q
        if mode not in MODES:
            raise ValueError(f'Invalid mode={mode}')
        if hidden_dim < 1:
            raise ValueError(f'hidden_dim must be >= 1, got {hidden_dim}')
        if not 1 <= quantum_budget <= 4 * q:
            raise ValueError(f'quantum_budget must be in [1, {4 * q}], got {quantum_budget}')

        self.q = q
        self.n = n
        self.h = hidden_dim
        self.quantum_budget = quantum_budget
        self.d = 4 * q + 2 * hidden_dim
        if not 1 <= rank <= self.d:
            raise ValueError(f'Invalid rank={rank} (must be in [1, {self.d}])')
        self.rank = rank
        self.mode = mode
        self.use_residual = (mode in RESIDUAL_MODES) and use_residual
        self.use_film = (mode in RESIDUAL_MODES) and use_film
        self.circuit = make_circuit(q) if build_circuit else None

        # Quantum budget mask (eligible angles vs hard-locked excluded angles).
        q_mask = make_quantum_budget_mask(q, quantum_budget)
        self.register_buffer('quantum_budget_mask', q_mask)
        eligible_vec = torch.cat([q_mask.reshape(-1), torch.ones(2 * hidden_dim, dtype=torch.bool)])
        self.register_buffer('eligible_mask_vec', eligible_vec)

        # Shared quantum + classical backbone initialized FIRST using the main RNG
        # so every mode receives identical backbone weights for a given seed.
        self.q_weights = nn.Parameter(torch.randn(q, 4) * 0.5)
        with torch.no_grad():
            # Excluded quantum angles act as fixed identity rotations and never change.
            self.q_weights[~q_mask] = 0.0
        self.register_buffer('q_weights_init', self.q_weights.detach().clone())

        self.fc1 = nn.Linear(2 * q, hidden_dim)
        self.fc_hidden2 = nn.Linear(hidden_dim, hidden_dim)

        # Dual-head classifier: binary or class-semantic shared base + zero-init task-specific residual
        self.semantic_head = task_class_indices is not None
        if self.semantic_head:
            if len(task_class_indices) != n:
                raise ValueError(f'Expected {n} task class pairs, got {len(task_class_indices)}')
            inferred_total = max(c for pair in task_class_indices for c in pair) + 1
            self.num_semantic_classes = num_semantic_classes or inferred_total
            if self.num_semantic_classes < inferred_total:
                raise ValueError('num_semantic_classes is smaller than max task class index')
            self.register_buffer(
                'task_class_indices',
                torch.tensor(task_class_indices, dtype=torch.long),
            )
            self.shared_head = nn.Linear(hidden_dim, self.num_semantic_classes)
        else:
            self.num_semantic_classes = NUM_CLASSES
            self.task_class_indices = None
            self.shared_head = nn.Linear(hidden_dim, NUM_CLASSES)

        self.heads = nn.ModuleList(nn.Linear(hidden_dim, NUM_CLASSES) for _ in range(n))
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        if mode in FULL_MODES:
            self.codes = nn.ParameterList(
                nn.Parameter(torch.zeros(self.d)) for _ in range(n)
            )
        else:
            # Independent deterministic generators for each fixed orthogonal basis.
            g_mask = torch.Generator().manual_seed(basis_seed + 7919)
            self.register_buffer('basis', make_orthogonal_basis(rank, self.d, generator=g_mask))
            self.codes = nn.ParameterList(
                nn.Parameter(torch.zeros(rank)) for _ in range(n)
            )
            if self.use_residual:
                g_q = torch.Generator().manual_seed(basis_seed + 15823)
                self.register_buffer('q_basis', make_orthogonal_basis(rank, 4 * q, generator=g_q))
                self.residual_codes = nn.ParameterList(
                    nn.Parameter(torch.zeros(rank)) for _ in range(n)
                )
            if self.use_film:
                g_f = torch.Generator().manual_seed(basis_seed + 23741)
                self.register_buffer('film_basis', make_orthogonal_basis(rank, 2 * hidden_dim, generator=g_f))
                self.film_codes = nn.ParameterList(
                    nn.Parameter(torch.zeros(rank)) for _ in range(n)
                )

    def task_embedding(self, task: int) -> torch.Tensor:
        c = self.codes[task]
        return c if self.mode in FULL_MODES else c @ self.basis

    def task_mask(self, task: int, s: float = S_MAX) -> torch.Tensor:
        # Positive init bias ensures unseen tasks (c=0) pass through the learned shared network.
        raw = torch.sigmoid(s * self.task_embedding(task) + MASK_INIT_BIAS)
        # Hard-lock excluded quantum positions to 0 in the mask representation.
        return raw * self.eligible_mask_vec.to(raw.dtype)

    def split_mask(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_end = 4 * self.q
        return a[:q_end].reshape(self.q, 4), a[q_end:q_end + self.h], a[q_end + self.h:]

    def residual(self, task: int) -> torch.Tensor:
        if not self.use_residual:
            return torch.zeros_like(self.q_weights)
        # Orthonormal rows/cols guarantee ||delta||_2 <= RESIDUAL_SCALE; zero on excluded budget slots.
        res = (
            (RESIDUAL_SCALE / math.sqrt(self.rank))
            * (torch.tanh(self.residual_codes[task]) @ self.q_basis)
        ).reshape(self.q, 4)
        return res * self.quantum_budget_mask.to(res.dtype)

    def film(self, task: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_film:
            z = self.fc_hidden2.bias.new_zeros(self.h)
            return z, z
        gb = (FILM_SCALE / math.sqrt(self.rank)) * (
            torch.tanh(self.film_codes[task]) @ self.film_basis
        )
        return gb[:self.h], gb[self.h:]

    def shared_logits_for_task(self, h2_mod: torch.Tensor, task: int) -> torch.Tensor:
        if not self.semantic_head:
            return self.shared_head(h2_mod)
        cls_idx = self.task_class_indices[task]
        return F.linear(
            h2_mod,
            self.shared_head.weight.index_select(0, cls_idx),
            self.shared_head.bias.index_select(0, cls_idx),
        )

    def _skip_from_readout(self, z_norm: torch.Tensor) -> torch.Tensor:
        if self.h <= 2 * self.q:
            return z_norm[:, :self.h]
        return F.pad(z_norm, (0, self.h - 2 * self.q))

    def forward(
        self,
        x: torch.Tensor,
        task: int,
        s: float = S_MAX,
        return_mask: bool = False,
        return_features: bool = False,
        shared_only: bool = False,
    ):
        if self.circuit is None:
            raise RuntimeError('Circuit not built on this model instance (build_circuit=False)')
        if x.ndim == 1:
            x = x.unsqueeze(0)
        a = self.task_mask(task, s)
        aq, a1, a2 = self.split_mask(a)
        active_angles = self.q_weights * aq + self.residual(task)
        # Excluded quantum angles remain strictly fixed at q_weights_init (no attention or residual effect).
        angles = torch.where(self.quantum_budget_mask, active_angles, self.q_weights_init)
        out = self.circuit(x.float(), angles)
        z = (
            torch.stack([p.reshape(len(x)) for p in out], dim=1)
            if isinstance(out, (tuple, list))
            else out.reshape(len(x), 2 * self.q)
        ).float()
        # Parameter-free LayerNorm amplifies low-variance quantum expectations without CL drift.
        z_norm = F.layer_norm(z, (2 * self.q,))
        h1 = F.silu(self.fc1(z_norm)) * a1 + self._skip_from_readout(z_norm)
        h2 = F.silu(self.fc_hidden2(h1)) * a2 + h1
        gamma, beta = self.film(task)
        h2_mod = h2 * (1.0 + gamma) + beta
        shared_logits = self.shared_logits_for_task(h2_mod, task)
        logits = shared_logits if shared_only else (shared_logits + self.heads[task](h2_mod))
        if return_mask and return_features:
            return logits, a, h2_mod
        if return_mask:
            return logits, a
        if return_features:
            return logits, h2_mod
        return logits

    def activate(self, task: int, step: int, seen=(), refine_old_heads: bool = False) -> None:
        seen_set = set(seen) if refine_old_heads else set()
        for i in range(self.n):
            self.heads[i].requires_grad_(i == task or i in seen_set)
            self.codes[i].requires_grad_(i == task)
            if self.use_residual:
                self.residual_codes[i].requires_grad_(i == task)
            if self.use_film:
                self.film_codes[i].requires_grad_(i == task)

    def shared_params(self) -> list[nn.Parameter]:
        return [
            self.q_weights,
            self.fc1.weight, self.fc1.bias,
            self.fc_hidden2.weight, self.fc_hidden2.bias,
            self.shared_head.weight, self.shared_head.bias,
        ]

    def build_optimizer(
        self,
        task: int,
        seen=(),
        refine_old_heads: bool = False,
        old_head_lr: float = OLD_HEAD_LR,
    ):
        shared_decay = [self.fc1.weight, self.fc_hidden2.weight]
        shared_nodecay = [self.q_weights, self.fc1.bias, self.fc_hidden2.bias, self.shared_head.bias]
        if self.semantic_head:
            # Prevent weight decay from modifying unobserved or un-replayed semantic class rows.
            shared_nodecay.append(self.shared_head.weight)
        else:
            shared_decay.append(self.shared_head.weight)

        adapters = [self.codes[task], *self.heads[task].parameters()]
        if self.use_residual:
            adapters.append(self.residual_codes[task])
        if self.use_film:
            adapters.append(self.film_codes[task])

        # For original gradient-protected QHAT, disable decoupled weight decay on protected layers
        # so zero-masked parameters cannot drift via weight decay.
        effective_wd = 0.0 if self.mode == 'qhat' else WEIGHT_DECAY

        groups = [
            {'params': shared_decay, 'lr': LR, 'weight_decay': effective_wd, 'group_name': 'shared_decay'},
            {'params': shared_nodecay, 'lr': LR, 'weight_decay': 0.0, 'group_name': 'shared_nodecay'},
            {'params': adapters, 'lr': LR * ADAPTER_LR_MULT, 'weight_decay': 0.0, 'group_name': 'adapters'},
        ]
        if refine_old_heads and seen:
            old_head_params = [p for k in seen for p in self.heads[k].parameters()]
            groups.append({
                'params': old_head_params,
                'lr': old_head_lr,
                'weight_decay': 0.0,
                'group_name': 'old_heads',
            })
        if self.mode == 'qhat':
            return torch.optim.Adam(groups)
        return torch.optim.AdamW(groups)

    @torch.no_grad()
    def cumulative(self, seen) -> torch.Tensor:
        if not seen:
            return torch.zeros(self.d)
        return torch.stack([self.task_mask(t) for t in seen]).amax(0)

    def shared_protection(self, prev: torch.Tensor) -> list[tuple[nn.Parameter, torch.Tensor]]:
        aq, a1, a2 = self.split_mask(prev)
        q_free = (1.0 - aq) * self.quantum_budget_mask.to(aq.dtype)
        second = (
            1.0 - torch.minimum(a2[:, None], a1[None, :])
            if self.mode == 'qhat'
            else (1.0 - a2[:, None]).expand_as(self.fc_hidden2.weight)
        )
        return [
            (self.q_weights, q_free),
            (self.fc1.weight, (1.0 - a1[:, None]).expand_as(self.fc1.weight)),
            (self.fc1.bias, 1.0 - a1),
            (self.fc_hidden2.weight, second),
            (self.fc_hidden2.bias, 1.0 - a2),
        ]

    def shared_eligibility_masks(self) -> list[torch.Tensor]:
        return [
            self.quantum_budget_mask,
            torch.ones_like(self.fc1.weight, dtype=torch.bool),
            torch.ones_like(self.fc1.bias, dtype=torch.bool),
            torch.ones_like(self.fc_hidden2.weight, dtype=torch.bool),
            torch.ones_like(self.fc_hidden2.bias, dtype=torch.bool),
        ]


def build_scheduler(optimizer, total_steps: int):
    """Exact cosine schedule per group; preserves LR*0.1 floor on main groups and 0.1*old_head_lr on old heads."""
    lambdas = []
    for group in optimizer.param_groups:
        base_lr = group['lr']
        eta_min = base_lr * 0.1 if group.get('group_name') == 'old_heads' else LR * 0.1

        def make_fn(b_lr=base_lr, e_min=eta_min):
            def fn(step):
                cos_val = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
                return (e_min + (b_lr - e_min) * cos_val) / b_lr
            return fn

        lambdas.append(make_fn())
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)


# ---------------------------------------------------------------------------
# Cumulative occupancy-aware regularization (with HAT baseline retained)
# ---------------------------------------------------------------------------
def capacity_loss(a: torch.Tensor, prev: torch.Tensor, eligible_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Original HAT capacity regularizer restricted to eligible mask positions."""
    if eligible_mask is not None:
        a = a[eligible_mask]
        prev = prev[eligible_mask]
    free = 1.0 - prev
    return (a * free).sum() / free.sum() if free.sum().item() > 0 else a.sum() * 0.0


def occupancy_capacity_loss(
    a: torch.Tensor,
    prev: torch.Tensor,
    rho: float = TARGET_RHO,
    lambda_budget: float = LAMBDA_BUDGET,
) -> torch.Tensor:
    """Cumulative occupancy-aware capacity regularizer."""
    if a.numel() == 0:
        return a.sum() * 0.0
    cumulative = torch.maximum(prev, a)
    new_occupancy = F.relu(a - prev).mean()
    budget_penalty = F.relu(cumulative.mean() - rho).square()
    return new_occupancy + lambda_budget * budget_penalty


def split_occupancy_capacity_loss(
    model: LRSAQHAT,
    a: torch.Tensor,
    prev: torch.Tensor,
    rho: float = TARGET_RHO,
    lambda_budget: float = LAMBDA_BUDGET,
    q_weight: float = Q_CAP_WEIGHT,
    c_weight: float = C_CAP_WEIGHT,
) -> torch.Tensor:
    """Separate quantum (eligible angles only) and classical occupancy-aware penalties."""
    aq, a1, a2 = model.split_mask(a)
    pq, p1, p2 = model.split_mask(prev)
    a_quantum = aq[model.quantum_budget_mask]
    prev_quantum = pq[model.quantum_budget_mask]
    a_classical = torch.cat([a1, a2])
    prev_classical = torch.cat([p1, p2])
    loss_q = occupancy_capacity_loss(a_quantum, prev_quantum, rho=rho, lambda_budget=lambda_budget)
    loss_c = occupancy_capacity_loss(a_classical, prev_classical, rho=rho, lambda_budget=lambda_budget)
    return q_weight * loss_q + c_weight * loss_c


# ---------------------------------------------------------------------------
# Fisher-aware adaptive parameter release
# ---------------------------------------------------------------------------
def adaptive_release(
    natural_mask: torch.Tensor,
    fisher: torch.Tensor,
    release_floor: float = 0.15,
    beta: float = FISHER_BETA,
    eligible_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Importance-aware adaptive release floor; hard-locked slots remain strictly zero."""
    importance = fisher.detach().clamp_min(0.0)
    if eligible_mask is not None:
        mean_imp = importance[eligible_mask].mean().clamp_min(1e-8)
    else:
        mean_imp = importance.mean().clamp_min(1e-8)
    importance = importance / mean_imp
    adaptive_floor = release_floor / (1.0 + beta * importance)
    released = torch.maximum(natural_mask, adaptive_floor)
    if eligible_mask is not None:
        released = released * eligible_mask.to(released.dtype)
    return released


# ---------------------------------------------------------------------------
# Exact optimizer protection (and clean gradient protection for QHAT)
# ---------------------------------------------------------------------------
def protected_step(optimizer, pairs: list[tuple[nn.Parameter, torch.Tensor]], mode: str) -> None:
    """Original gradient gating (with zero-mask momentum protection) vs exact update protection."""
    if mode == 'qhat':
        with torch.no_grad():
            for p, m in pairs:
                if p.grad is not None:
                    p.grad.mul_(m)
                # Prevent Adam momentum from drifting fully protected (mask == 0) weights.
                state = optimizer.state.get(p)
                if state and 'exp_avg' in state:
                    zero_mask = (m == 0)
                    if zero_mask.any():
                        state['exp_avg'][zero_mask] = 0.0
        optimizer.step()
        return

    before = [p.detach().clone() for p, _ in pairs]
    optimizer.step()
    with torch.no_grad():
        for (p, mask), old in zip(pairs, before):
            p.copy_(old + mask * (p - old))


def verify_protection_and_budget_invariants() -> None:
    """Fast deterministic self-test verifying exact protection (mask=0/1/fractional) and quantum budget."""
    p = nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    mask = torch.tensor([0.0, 1.0, 0.25, 0.0])
    opt_ref = torch.optim.AdamW([p], lr=0.1, weight_decay=0.05)
    p_unconstrained = p.detach().clone().requires_grad_(True)
    opt_u = torch.optim.AdamW([p_unconstrained], lr=0.1, weight_decay=0.05)

    g = torch.tensor([0.5, -0.5, 0.8, 0.3])
    p.grad = g.clone()
    p_unconstrained.grad = g.clone()

    old = p.detach().clone()
    opt_u.step()
    protected_step(opt_ref, [(p, mask)], mode='lrsa-transfer')

    assert float((p[0] - old[0]).abs()) == 0.0 and float((p[3] - old[3]).abs()) == 0.0, 'mask=0 drifted'
    assert torch.allclose(p[1], p_unconstrained[1], atol=1e-7), 'mask=1 mismatch'
    expected_frac = old[2] + 0.25 * (p_unconstrained[2] - old[2])
    assert torch.allclose(p[2], expected_frac, atol=1e-7), 'fractional mask mismatch'

    # Verify quantum budget mask zeroes excluded residual and angles.
    m = LRSAQHAT(
        q=NUM_QUBITS, n=2, rank=2, mode='lrsa-transfer',
        hidden_dim=4, quantum_budget=NUM_QUBITS, build_circuit=False,
    )
    with torch.no_grad():
        m.residual_codes[0].fill_(0.5)
    res = m.residual(0)
    assert float(res[~m.quantum_budget_mask].abs().max()) == 0.0, 'excluded residual non-zero'
    assert float(m.q_weights[~m.quantum_budget_mask].abs().max()) == 0.0, 'excluded q_weights non-zero'


def param_count(
    q: int,
    n: int,
    r: int,
    mode: str,
    num_semantic_classes: int = NUM_CLASSES,
    hidden_dim: int = HIDDEN_DIM,
    use_residual: bool = True,
    use_film: bool = True,
) -> int:
    shared = (
        4 * q
        + (2 * q * hidden_dim + hidden_dim)
        + (hidden_dim * hidden_dim + hidden_dim)
        + num_semantic_classes * (hidden_dim + 1)
    )
    head = NUM_CLASSES * (hidden_dim + 1)
    if mode in FULL_MODES:
        return shared + n * (head + 4 * q + 2 * hidden_dim)
    adapter_mult = 1
    if mode in RESIDUAL_MODES:
        adapter_mult += int(use_residual) + int(use_film)
    return shared + n * (head + r * adapter_mult)


def compute_storage_accounting(
    model: LRSAQHAT,
    peak_replay_bytes: int,
    fisher_acc: list[torch.Tensor] | None,
    fisher_anchor: list[torch.Tensor] | None,
) -> dict[str, int]:
    """Complete storage accounting: trainable params, fixed bases, buffers, replay, and Fisher state."""
    reg_elems = sum(p.numel() for p in model.parameters())
    reg_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    basis_names = {'basis', 'q_basis', 'film_basis'}
    basis_elems, basis_bytes = 0, 0
    other_buf_elems, other_buf_bytes = 0, 0
    for name, buf in model.named_buffers():
        if name in basis_names:
            basis_elems += buf.numel()
            basis_bytes += buf.numel() * buf.element_size()
        else:
            other_buf_elems += buf.numel()
            other_buf_bytes += buf.numel() * buf.element_size()

    fisher_elems, fisher_bytes = 0, 0
    for group in (fisher_acc, fisher_anchor):
        if group is not None:
            for t in group:
                fisher_elems += t.numel()
                fisher_bytes += t.numel() * t.element_size()

    total_bytes = reg_bytes + basis_bytes + other_buf_bytes + peak_replay_bytes + fisher_bytes
    return {
        'Registered parameters': int(reg_elems),
        'Registered param bytes': int(reg_bytes),
        'Fixed basis elements': int(basis_elems),
        'Fixed basis bytes': int(basis_bytes),
        'Other buffer elements': int(other_buf_elems),
        'Other buffer bytes': int(other_buf_bytes),
        'Peak replay bytes': int(peak_replay_bytes),
        'Fisher state elements': int(fisher_elems),
        'Fisher state bytes': int(fisher_bytes),
        'Total storage bytes': int(total_bytes),
    }


def compute_class_weights(y: torch.Tensor) -> torch.Tensor:
    """Smoothed inverse-frequency class weights computed strictly on train labels."""
    counts = torch.bincount(y, minlength=NUM_CLASSES).float().clamp_min(1.0)
    w = (counts.sum() / (NUM_CLASSES * counts)).sqrt()
    return (w / w.mean()).float()


@torch.no_grad()
def select_herded_memory(model: LRSAQHAT, task: int, x: torch.Tensor, y: torch.Tensor, memory_per_class: int):
    """Select balanced exemplars combining class prototypes and boundary diversity."""
    model.eval()
    logits_parts, feat_parts = [], []
    for xb in x.split(EVAL_BATCH_SIZE):
        lg, ft = model(xb, task, S_MAX, return_features=True)
        logits_parts.append(lg.detach())
        feat_parts.append(ft.detach())
    logits_all = torch.cat(logits_parts, dim=0)
    feats_all = torch.cat(feat_parts, dim=0)

    selected = []
    for c in (0, 1):
        avail = torch.where(y == c)[0]
        k = min(len(avail), memory_per_class)
        if k == len(avail):
            selected.append(avail)
            continue
        f_c = feats_all[avail]
        proto = f_c.mean(dim=0, keepdim=True)
        dists = (f_c - proto).pow(2).sum(dim=1)
        order = torch.argsort(dists)
        n_core = max(1, k // 2)
        n_div = k - n_core
        core_idx = order[:n_core]
        if n_div > 0 and len(order) > n_core:
            rem = order[n_core:]
            lin = torch.linspace(0, len(rem) - 1, steps=n_div).round().long()
            div_idx = rem[lin]
            chosen = torch.cat([core_idx, div_idx])
        else:
            chosen = core_idx
        selected.append(avail[chosen])
    idx = torch.cat(selected)
    return (
        x[idx].clone(),
        y[idx].clone(),
        logits_all[idx].clone(),
        feats_all[idx].clone(),
    )


def estimate_diagonal_fisher(
    model: LRSAQHAT,
    task: int,
    mem_x: torch.Tensor,
    mem_y: torch.Tensor,
) -> list[torch.Tensor]:
    """Normalized diagonal empirical Fisher on shared parameters (respecting quantum budget)."""
    model.eval()
    params = model.shared_params()
    model.zero_grad(set_to_none=True)
    fisher = [torch.zeros_like(p) for p in params]

    for i in range(len(mem_y)):
        logits = model(mem_x[i:i + 1], task, S_MAX)
        loss = F.cross_entropy(logits, mem_y[i:i + 1])
        grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
        for j, g in enumerate(grads):
            if g is not None:
                fisher[j] += g.detach().pow(2)

    fisher = [f / max(1, len(mem_y)) for f in fisher]
    normalized_fisher = []
    for p, f in zip(params, fisher):
        if p is model.q_weights:
            q_mask = model.quantum_budget_mask
            scale = f[q_mask].mean().clamp_min(1e-8)
            norm_f = (f / scale).clamp_max(10.0) * q_mask.to(f.dtype)
        else:
            scale = f.mean().clamp_min(1e-8)
            norm_f = (f / scale).clamp_max(10.0)
        normalized_fisher.append(norm_f)
    return normalized_fisher


@torch.no_grad()
def evaluate(model: LRSAQHAT, task: int, data):
    model.eval()
    x, y, w = data
    pred = torch.cat([model(z, task).argmax(1) for z in x.split(EVAL_BATCH_SIZE)]).numpy()
    y = y.numpy()
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], average='macro', zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    group_ba = group_f1 = np.nan
    if w is not None:
        _, group_ba, group_f1, _ = precision_recall_fscore_support(
            y, pred, labels=[0, 1], average='macro', sample_weight=w, zero_division=0
        )
    return np.array([np.mean(y == pred), f, p, r, group_ba, group_f1]), cm


def run_experiment(
    tasks,
    q: int,
    order: list[int],
    seed: int,
    epochs: int,
    rank: int,
    mode: str,
    split: str = 'test',
    verbose: bool = False,
    release_floor: float = 0.0,
    release_mode: str = 'adaptive',
    fisher_beta: float = FISHER_BETA,
    memory_per_class: int = MEMORY_PER_CLASS,
    replay_weight: float = REPLAY_WEIGHT,
    ewc_lambda: float = EWC_LAMBDA,
    c_reg: float = C_REG,
    rho: float = TARGET_RHO,
    lambda_budget: float = LAMBDA_BUDGET,
    q_cap_weight: float = Q_CAP_WEIGHT,
    c_cap_weight: float = C_CAP_WEIGHT,
    occupancy_reg: bool | None = None,
    use_kd: bool = True,
    use_ewc: bool = True,
    use_residual: bool = True,
    use_film: bool = True,
    refine_old_heads: bool = True,
    old_head_lr: float = OLD_HEAD_LR,
    hidden_dim: int = HIDDEN_DIM,
    quantum_budget: int | None = None,
    task_class_indices: list[tuple[int, int]] | None = None,
    num_semantic_classes: int | None = None,
):
    """Sequential task-aware learning; replay uses only past training samples."""
    if quantum_budget is None:
        quantum_budget = 4 * q
    if not 0 <= release_floor <= 1 or memory_per_class < 0 or replay_weight < 0:
        raise ValueError('Invalid transfer settings')
    if release_mode not in ('none', 'uniform', 'adaptive'):
        raise ValueError(f'Invalid release_mode={release_mode}')
    if old_head_lr <= 0 or not math.isfinite(old_head_lr):
        raise ValueError('Invalid old_head_lr')

    transfer = mode in TRANSFER_MODES
    if not transfer:
        release_floor = 0.0
    if transfer and (memory_per_class < 1 or replay_weight <= 0):
        raise ValueError('Transfer mode requires positive memory and replay weight')

    # Occupancy-aware regularization defaults to True for LRSA modes, False for baseline QHAT modes.
    use_occupancy_reg = mode.startswith('lrsa') if occupancy_reg is None else occupancy_reg
    eff_release_mode = release_mode
    if not transfer or release_floor == 0.0:
        eff_release_mode = 'none'
    refine_active = transfer and refine_old_heads
    kd_active = transfer and use_kd
    ewc_active = transfer and use_ewc and ewc_lambda > 0.0

    replay_rng = torch.Generator().manual_seed(seed + 100003)
    memory = {}
    fisher_acc = None
    fisher_anchor = None

    n = len(tasks)
    if sorted(order) != list(range(n)):
        raise ValueError('Task order must be a permutation of task identities')

    seed_all(seed)
    model = LRSAQHAT(
        q=q,
        n=n,
        rank=rank,
        mode=mode,
        hidden_dim=hidden_dim,
        quantum_budget=quantum_budget,
        task_class_indices=task_class_indices,
        num_semantic_classes=num_semantic_classes,
        use_residual=use_residual,
        use_film=use_film,
        basis_seed=seed,
    )
    registered = sum(p.numel() for p in model.parameters())
    expected_params = param_count(
        q, n, rank, mode, model.num_semantic_classes,
        hidden_dim=hidden_dim, use_residual=use_residual, use_film=use_film,
    )
    assert registered == expected_params, (registered, expected_params)

    # Reset RNG after model construction so minibatch ordering is identical across all modes.
    torch.manual_seed(seed + 500009)
    plain_criterion = nn.CrossEntropyLoss()
    started = time.perf_counter()
    initial = np.stack([evaluate(model, t, tasks[t][split])[0] for t in range(n)])
    matrix = np.empty((n, n, 6), dtype=np.float64)
    capacity, epochs_log, confusions = [], [], []

    protected_codes = {}
    protected_masks = {}
    protected_residuals = {}
    protected_films = {}
    protected_heads = {}
    init_shared_head_w = model.shared_head.weight.detach().clone()
    init_shared_head_b = model.shared_head.bias.detach().clone()
    elig_masks = model.shared_eligibility_masks()

    for stage, t in enumerate(order):
        seen = order[:stage]
        model.activate(t, stage, seen=seen, refine_old_heads=refine_active)
        prev = model.cumulative(seen)
        natural_pairs = model.shared_protection(prev)

        # Build effective protection pairs (Fisher-aware adaptive release + hard budget lock).
        fisher_by_id = (
            {id(p): f for p, f in zip(model.shared_params(), fisher_acc)}
            if fisher_acc is not None else {}
        )
        pairs = []
        for (p, nat_m), elig in zip(natural_pairs, elig_masks):
            if transfer and seen and eff_release_mode != 'none':
                if eff_release_mode == 'adaptive' and id(p) in fisher_by_id:
                    eff_m = adaptive_release(
                        nat_m,
                        fisher_by_id[id(p)],
                        release_floor=release_floor,
                        beta=fisher_beta,
                        eligible_mask=elig,
                    )
                else:
                    eff_m = nat_m.clamp_min(release_floor) * elig.to(nat_m.dtype)
            else:
                eff_m = nat_m * elig.to(nat_m.dtype)
            # Re-apply hard quantum-budget restriction strictly after release.
            if p is model.q_weights:
                eff_m = eff_m * model.quantum_budget_mask.to(eff_m.dtype)
            pairs.append((p, eff_m))

        before = [p.detach().clone() for p, _ in pairs]

        if model.semantic_head:
            observed_classes = {
                int(c) for k in order[:stage + 1] for c in model.task_class_indices[k].tolist()
            }
            unobs_mask = torch.tensor(
                [c not in observed_classes for c in range(model.num_semantic_classes)],
                dtype=torch.bool,
            )
            stage_shared_w_before = model.shared_head.weight.detach().clone()
            stage_shared_b_before = model.shared_head.bias.detach().clone()
        else:
            unobs_mask = None
            stage_shared_w_before = None
            stage_shared_b_before = None

        optimizer = model.build_optimizer(
            t, seen=seen, refine_old_heads=refine_active, old_head_lr=old_head_lr
        )
        old_head_param_ids = (
            {id(p) for k in seen for p in model.heads[k].parameters()}
            if (refine_active and seen) else set()
        )
        main_trainable = [
            p for p in model.parameters()
            if p.requires_grad and id(p) not in old_head_param_ids
        ]
        old_head_trainable = [
            p for p in model.parameters()
            if p.requires_grad and id(p) in old_head_param_ids
        ]

        x, y, _ = tasks[t]['train']
        class_weights = compute_class_weights(y)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)

        batches = math.ceil(len(y) / BATCH_SIZE)
        total_steps = max(1, epochs * batches)
        scheduler = build_scheduler(optimizer, total_steps)

        grad_norm = 0.0
        replay_losses = []
        replay_samples = 0
        global_step = 0

        for ep in range(epochs):
            model.train()
            for b, ix in enumerate(torch.randperm(len(y)).split(BATCH_SIZE)):
                frac = 1.0 if total_steps == 1 else global_step / (total_steps - 1)
                s = S_MIN + (S_MAX - S_MIN) * frac
                global_step += 1

                optimizer.zero_grad(set_to_none=True)
                logits, a = model(x[ix], t, s, return_mask=True)
                if use_occupancy_reg:
                    cap_pen = split_occupancy_capacity_loss(
                        model, a, prev,
                        rho=rho, lambda_budget=lambda_budget,
                        q_weight=q_cap_weight, c_weight=c_cap_weight,
                    )
                else:
                    cap_pen = capacity_loss(a, prev, eligible_mask=model.eligible_mask_vec)
                loss = criterion(logits, y[ix]) + c_reg * cap_pen

                if transfer and seen:
                    old_t = seen[(ep * batches + b) % len(seen)]
                    mx, my, m_logits, m_feats = memory[old_t]
                    old_ix = []
                    for c in (0, 1):
                        candidates = torch.where(my == c)[0]
                        k = min(len(candidates), max(1, REPLAY_BATCH_SIZE // 2))
                        old_ix.append(
                            candidates[torch.randperm(len(candidates), generator=replay_rng)[:k]]
                        )
                    old_ix = torch.cat(old_ix)

                    if refine_active:
                        shared_old_logits, old_feats = model(
                            mx[old_ix], old_t, S_MAX, return_features=True, shared_only=True
                        )
                        old_head = model.heads[old_t]
                        old_logits = shared_old_logits + F.linear(
                            old_feats, old_head.weight.detach(), old_head.bias.detach()
                        )
                    else:
                        old_logits, old_feats = model(mx[old_ix], old_t, S_MAX, return_features=True)

                    ce_old = plain_criterion(old_logits, my[old_ix])
                    if kd_active:
                        kd_old = F.kl_div(
                            F.log_softmax(old_logits / KD_TEMP, dim=1),
                            F.softmax(m_logits[old_ix] / KD_TEMP, dim=1),
                            reduction='batchmean',
                        ) * (KD_TEMP ** 2)
                        feat_old = F.mse_loss(old_feats, m_feats[old_ix])
                        old_loss = ce_old + KD_WEIGHT * kd_old + FEAT_KD_WEIGHT * feat_old
                    else:
                        old_loss = ce_old
                    loss = loss + replay_weight * old_loss

                    if refine_active:
                        refine_logits = shared_old_logits.detach() + model.heads[old_t](old_feats.detach())
                        loss = loss + plain_criterion(refine_logits, my[old_ix])

                    replay_losses.append(float(old_loss.detach()))
                    replay_samples += len(old_ix)

                    if ewc_active and fisher_acc is not None:
                        ewc_term = sum(
                            (f_i * (p - anc).pow(2)).sum()
                            for p, anc, f_i in zip(model.shared_params(), fisher_anchor, fisher_acc)
                        )
                        loss = loss + ewc_lambda * ewc_term

                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('Nonfinite gradient')

                torch.nn.utils.clip_grad_norm_(main_trainable, GRAD_CLIP)
                if old_head_trainable:
                    torch.nn.utils.clip_grad_norm_(old_head_trainable, GRAD_CLIP)

                if model.use_residual and model.residual_codes[t].grad is not None:
                    grad_norm = max(grad_norm, float(model.residual_codes[t].grad.norm()))

                protected_step(optimizer, pairs, mode)

                if unobs_mask is not None and unobs_mask.any():
                    with torch.no_grad():
                        model.shared_head.weight[unobs_mask].copy_(stage_shared_w_before[unobs_mask])
                        model.shared_head.bias[unobs_mask].copy_(stage_shared_b_before[unobs_mask])

                scheduler.step()

            ev, _ = evaluate(model, t, tasks[t]['validation'])
            epochs_log.append({
                'Stage': stage + 1, 'Task': t + 1, 'Epoch': ep + 1,
                'Validation ACC': ev[0], 'Validation F1': ev[1],
            })

        if transfer and stage < n - 1:
            mem_tuple = select_herded_memory(model, t, x, y, memory_per_class)
            memory[t] = mem_tuple
            # Compute Fisher if needed by either adaptive release or EWC consolidation.
            if ewc_active or eff_release_mode == 'adaptive':
                f_new = estimate_diagonal_fisher(model, t, mem_tuple[0], mem_tuple[1])
                if fisher_acc is None:
                    fisher_acc = f_new
                else:
                    fisher_acc = [0.7 * old_f + new_f for old_f, new_f in zip(fisher_acc, f_new)]
                fisher_anchor = [p.detach().clone() for p in model.shared_params()]

        with torch.no_grad():
            code_drift = max((float((model.codes[k] - protected_codes[k]).abs().max()) for k in seen), default=0.)
            drift = max((float((model.task_mask(k) - protected_masks[k]).abs().max()) for k in seen), default=0.)
            residual_drift = max((float((model.residual(k) - protected_residuals[k]).abs().max()) for k in seen), default=0.)
            film_drift = max((
                max(float((model.film(k)[0] - protected_films[k][0]).abs().max()),
                    float((model.film(k)[1] - protected_films[k][1]).abs().max()))
                for k in seen
            ), default=0.)
            head_drift = max((
                float((p - old).abs().max())
                for k in seen for p, old in zip(model.heads[k].parameters(), protected_heads[k])
            ), default=0.)

            q_excl = ~model.quantum_budget_mask
            excluded_q_drift = (
                float((model.q_weights[q_excl] - model.q_weights_init[q_excl]).abs().max())
                if q_excl.any() else 0.0
            )
            excluded_res_max = (
                float(model.residual(t)[q_excl].abs().max())
                if q_excl.any() else 0.0
            )

            if code_drift != 0 or drift != 0 or residual_drift != 0 or film_drift != 0:
                raise RuntimeError('Previously learned code, mask, residual, or FiLM changed')
            if excluded_q_drift != 0 or excluded_res_max != 0:
                raise RuntimeError('Excluded quantum budget angle changed')
            if not refine_active and head_drift != 0:
                raise RuntimeError('Previously learned task head changed while refinement was disabled')

            if unobs_mask is not None and unobs_mask.any():
                unobs_drift = max(
                    float((model.shared_head.weight[unobs_mask] - init_shared_head_w[unobs_mask]).abs().max()),
                    float((model.shared_head.bias[unobs_mask] - init_shared_head_b[unobs_mask]).abs().max()),
                )
                if unobs_drift != 0:
                    raise RuntimeError('Unobserved semantic shared-head weights changed')
            else:
                unobs_drift = 0.0

            protected_codes[t] = model.codes[t].detach().clone()
            protected_heads[t] = [p.detach().clone() for p in model.heads[t].parameters()]
            protected_masks[t] = model.task_mask(t).clone()
            protected_residuals[t] = model.residual(t).clone()
            protected_films[t] = (model.film(t)[0].clone(), model.film(t)[1].clone())

            frozen_max = max(
                (float((p - old).abs()[m == 0].max()) for (p, m), old in zip(pairs, before) if (m == 0).any()),
                default=0.
            )
            if frozen_max != 0:
                raise RuntimeError(f'Exactly protected shared parameter changed (max drift={frozen_max})')

            # Measure actual parameter reuse on previously occupied coordinates.
            occ_count = 0
            occ_updated_count = 0
            occ_delta_sq = 0.0
            occ_abs_sum = 0.0
            weighted_reuse_sq = 0.0
            free_delta_sq = 0.0
            total_delta_sq = 0.0
            for (p, nat_m), old, elig in zip(natural_pairs, before, elig_masks):
                delta = p.detach() - old
                prev_occ = (1.0 - nat_m).clamp(0.0, 1.0)
                occ_bool = elig & (prev_occ >= 0.5)
                free_bool = elig & (prev_occ < 0.5)
                if occ_bool.any():
                    occ_count += int(occ_bool.sum().item())
                    occ_updated_count += int((delta.abs() > 1e-7)[occ_bool].sum().item())
                    occ_delta_sq += float(delta[occ_bool].square().sum().item())
                    occ_abs_sum += float(delta[occ_bool].abs().sum().item())
                if free_bool.any():
                    free_delta_sq += float(delta[free_bool].square().sum().item())
                weighted_reuse_sq += float((prev_occ * delta.square())[elig].sum().item())
                total_delta_sq += float(delta[elig].square().sum().item())

            occ_update_l2 = math.sqrt(occ_delta_sq)
            total_update_l2 = math.sqrt(total_delta_sq)
            occ_updated_frac = (occ_updated_count / occ_count) if occ_count > 0 else 0.0
            occ_mean_abs_delta = (occ_abs_sum / occ_count) if occ_count > 0 else 0.0
            reuse_ratio = (occ_update_l2 / total_update_l2) if total_update_l2 > 1e-12 else 0.0
            weighted_reuse_l2 = math.sqrt(weighted_reuse_sq)
            free_update_l2 = math.sqrt(free_delta_sq)

            eff_allow_vec = torch.cat([m[elig].reshape(-1) for (_, m), elig in zip(pairs, elig_masks)])
            stage_eff_allowance = float(eff_allow_vec.mean())

            now = model.cumulative(order[:stage + 1])
            aq, a1, a2 = model.split_mask(now)
            q_elig = model.quantum_budget_mask
            elig_now = now[model.eligible_mask_vec]
            new_nat_pairs = model.shared_protection(now)
            all_free = torch.cat([m[elig].reshape(-1) for (_, m), elig in zip(new_nat_pairs, elig_masks)])
            qfree_elig = (1.0 - aq)[q_elig]
            mem_bytes = sum(
                sum(tensor.numel() * tensor.element_size() for tensor in entry)
                for entry in memory.values()
            )
            row = {
                'Stage': stage + 1, 'Task': t + 1,
                'Quantum free mass': float(qfree_elig.mean()),
                'FC1 free mass': float((1.0 - a1).mean()),
                'FC2 free mass': float((1.0 - a2).mean()),
                'Mask free mass': float((1.0 - elig_now).mean()),
                'Saturated mask fraction': float((elig_now >= 0.99).float().mean()),
                'Shared update free mass': float(all_free.mean()),
                'Stage effective update allowance': stage_eff_allowance,
                'Release floor': release_floor,
                'Release mode': eff_release_mode,
                'Occupied shared slots': occ_count,
                'Occupied updated fraction': occ_updated_frac,
                'Occupied update L2': occ_update_l2,
                'Occupied mean abs delta': occ_mean_abs_delta,
                'Weighted reuse L2': weighted_reuse_l2,
                'Free update L2': free_update_l2,
                'Reuse update ratio': reuse_ratio,
                'Replay examples seen this stage': replay_samples,
                'Replay mean CE': float(np.mean(replay_losses)) if replay_losses else 0.,
                'Memory samples': sum(len(entry[1]) for entry in memory.values()),
                'Memory payload bytes': mem_bytes,
                'Shared slots <= 0.01': int((all_free <= 0.01).sum()),
                'Shared net update L2': total_update_l2,
                'Residual angle L2': float(model.residual(t).norm()),
                'Max residual gradient L2': grad_norm,
                'Residual subspace rank': (
                    int(torch.linalg.matrix_rank(model.q_basis).item())
                    if model.use_residual else 0
                ),
                'Old code drift': code_drift,
                'Old mask drift': drift,
                'Old residual drift': residual_drift,
                'Old head drift': head_drift,
                'Excluded quantum drift': excluded_q_drift,
                'Unobserved semantic drift': unobs_drift,
                'Exactly protected weight drift': frozen_max,
                'Registered parameters': registered,
                'Active parameter slots': sum(p.numel() for p in model.parameters() if p.requires_grad),
            }
            capacity.append(row)

        for d in range(n):
            matrix[stage, d], cm = evaluate(model, d, tasks[d][split])
            confusions.append({
                'Stage': stage + 1, 'Task': d + 1,
                'TN': int(cm[0, 0]), 'FP': int(cm[0, 1]),
                'FN': int(cm[1, 0]), 'TP': int(cm[1, 1]),
            })
        row['Seen ACC'] = float(matrix[stage, order[:stage + 1], 0].mean())
        row['Seen F1'] = float(matrix[stage, order[:stage + 1], 1].mean())
        row['Rolling BWT'] = float(
            np.mean([matrix[stage, k, 0] - matrix[j, k, 0] for j, k in enumerate(seen)])
        ) if seen else 0.
        row['Rolling FWT'] = float(
            np.mean([matrix[j - 1, k, 0] - initial[k, 0] for j, k in enumerate(order[:stage + 1]) if j])
        ) if seen else 0.
        if verbose:
            m = matrix[stage, order[:stage + 1]].mean(0)
            print(
                f'Stage {stage + 1} task {t + 1}: ACC={m[0]:.4f} F1={m[1]:.4f} '
                f'BWT={row["Rolling BWT"]:.4f} FWT={row["Rolling FWT"]:.4f} '
                f'free_mask={row["Mask free mass"]:.4f} q_free={row["Quantum free mass"]:.4f} '
                f'occ_reuse_L2={occ_update_l2:.4f}',
                flush=True,
            )

    # Exact continual-learning metric formulas (matching UNSW-NB15 QHAT).
    bwt = float(np.mean([matrix[-1, t, 0] - matrix[k, t, 0] for k, t in enumerate(order[:-1])]))
    fwt = float(np.mean([matrix[k - 1, t, 0] - initial[t, 0] for k, t in enumerate(order) if k > 0]))
    forgetting = float(np.mean([matrix[k:, t, 0].max() - matrix[-1, t, 0] for k, t in enumerate(order[:-1])]))
    final = matrix[-1].mean(0)
    peak_replay_bytes = max(row['Memory payload bytes'] for row in capacity)
    storage = compute_storage_accounting(model, peak_replay_bytes, fisher_acc, fisher_anchor)

    later_stages = capacity[1:] if len(capacity) > 1 else capacity
    result = dict(zip(METRIC_NAMES, [*final[:4], bwt, fwt]))
    result.update({
        'Forgetting': forgetting,
        'Group BA': float(final[4]),
        'Group F1': float(final[5]),
        'Final quantum free mass': float(capacity[-1]['Quantum free mass']),
        'Final mask free mass': float(capacity[-1]['Mask free mass']),
        'Final mask saturation': float(capacity[-1]['Saturated mask fraction']),
        'Mean effective update allowance': float(np.mean([r['Stage effective update allowance'] for r in later_stages])),
        'Mean occupied update L2': float(np.mean([r['Occupied update L2'] for r in later_stages])),
        'Mean occupied updated fraction': float(np.mean([r['Occupied updated fraction'] for r in later_stages])),
        'Mean weighted reuse L2': float(np.mean([r['Weighted reuse L2'] for r in later_stages])),
        'Mean reuse update ratio': float(np.mean([r['Reuse update ratio'] for r in later_stages])),
        'Run seconds': time.perf_counter() - started,
        'Peak replay samples': max(row['Memory samples'] for row in capacity),
        'Replay examples processed': sum(row['Replay examples seen this stage'] for row in capacity),
        **storage,
    })
    return {
        'metrics': result,
        'matrix': matrix,
        'initial': initial,
        'capacity': pd.DataFrame(capacity),
        'epochs': pd.DataFrame(epochs_log),
        'confusions': pd.DataFrame(confusions),
    }


def seed_order(n: int) -> list[int]:
    """Table 1 seed-evaluation task order for UNSW-NB15 (canonical 1-2-...-10)."""
    return list(range(n))


def tune_alt_order(n: int) -> list[int]:
    """Secondary non-canonical UNSW-NB15 task order used during validation tuning."""
    if n == NUM_TASKS_EXPECTED:
        return [i - 1 for i in ORDERS[1]]
    return list(range(1, n)) + [0]


# ---------------------------------------------------------------------------
# Capacity-aware validation & independent baseline tuning
# ---------------------------------------------------------------------------
def _evaluate_val_candidate(
    tasks,
    q: int,
    mode: str,
    cfg: dict,
    protocols: list[tuple[int, list[int]]],
    epochs: int,
    hidden_dim: int,
    quantum_budget: int,
    val_restricted_q_budget: int | None,
    task_class_indices,
    num_semantic_classes: int,
    use_residual: bool,
    use_film: bool,
    use_kd: bool,
    use_ewc: bool,
    refine_old_heads: bool,
    occupancy_reg: bool | None,
) -> tuple[dict, list[dict]]:
    metrics = []
    raw_rows = []
    for seed, order in protocols:
        run = run_experiment(
            tasks, q, order, seed, epochs,
            rank=cfg['rank'],
            mode=mode,
            split='validation',
            release_floor=cfg['release_floor'],
            release_mode=cfg['release_mode'],
            fisher_beta=cfg['fisher_beta'],
            memory_per_class=cfg['memory_per_class'],
            replay_weight=cfg['replay_weight'],
            ewc_lambda=cfg['ewc_lambda'],
            c_reg=cfg['c_reg'],
            rho=cfg['rho'],
            lambda_budget=cfg['lambda_budget'],
            q_cap_weight=cfg['q_cap_weight'],
            c_cap_weight=cfg['c_cap_weight'],
            occupancy_reg=occupancy_reg,
            use_kd=use_kd,
            use_ewc=use_ewc,
            use_residual=use_residual,
            use_film=use_film,
            refine_old_heads=refine_old_heads,
            old_head_lr=cfg['old_head_lr'],
            hidden_dim=hidden_dim,
            quantum_budget=quantum_budget,
            task_class_indices=task_class_indices,
            num_semantic_classes=num_semantic_classes,
        )
        m = run['metrics']
        metrics.append(m)
        raw_rows.append({
            'Mode': mode,
            'Seed': seed,
            'Order': order_label(order),
            **cfg,
            **m,
        })

    # Optional restricted-budget new-task macro-F1 validation probe.
    restricted_f1 = np.nan
    if val_restricted_q_budget is not None and val_restricted_q_budget < quantum_budget:
        r_f1s = []
        for seed, order in protocols[:1]:
            r_run = run_experiment(
                tasks, q, order, seed, epochs,
                rank=cfg['rank'],
                mode=mode,
                split='validation',
                release_floor=cfg['release_floor'],
                release_mode=cfg['release_mode'],
                fisher_beta=cfg['fisher_beta'],
                memory_per_class=cfg['memory_per_class'],
                replay_weight=cfg['replay_weight'],
                ewc_lambda=cfg['ewc_lambda'],
                c_reg=cfg['c_reg'],
                rho=cfg['rho'],
                lambda_budget=cfg['lambda_budget'],
                q_cap_weight=cfg['q_cap_weight'],
                c_cap_weight=cfg['c_cap_weight'],
                occupancy_reg=occupancy_reg,
                use_kd=use_kd,
                use_ewc=use_ewc,
                use_residual=use_residual,
                use_film=use_film,
                refine_old_heads=refine_old_heads,
                old_head_lr=cfg['old_head_lr'],
                hidden_dim=hidden_dim,
                quantum_budget=val_restricted_q_budget,
                task_class_indices=task_class_indices,
                num_semantic_classes=num_semantic_classes,
            )
            diag_f1 = [r_run['matrix'][stage, task_id, 1] for stage, task_id in enumerate(order)]
            r_f1s.append(float(np.mean(diag_f1)))
        restricted_f1 = float(np.mean(r_f1s))

    n = len(tasks)
    row = {
        'Mode': mode,
        **cfg,
        'Parameters': param_count(
            q, n, cfg['rank'], mode, num_semantic_classes,
            hidden_dim=hidden_dim, use_residual=use_residual, use_film=use_film,
        ),
        'Mean validation Restricted new-task F1': restricted_f1,
    }
    agg_keys = METRIC_NAMES + [
        'Forgetting',
        'Final quantum free mass',
        'Final mask free mass',
        'Final mask saturation',
        'Mean occupied update L2',
    ]
    for k in agg_keys:
        row[f'Mean validation {k}'] = float(np.mean([m[k] for m in metrics]))
    row['Validation F1 SD'] = (
        float(np.std([m['F1-Score'] for m in metrics], ddof=1)) if len(metrics) > 1 else np.nan
    )
    return row, raw_rows


def _pick_best_validation_row(
    rows: list[dict],
    tolerance: float,
    baseline_val_f1: float | None = None,
) -> dict:
    best_f1 = max(row['Mean validation F1-Score'] for row in rows)
    ref_f1 = max(best_f1, baseline_val_f1) if baseline_val_f1 is not None else best_f1
    near = [row for row in rows if row['Mean validation F1-Score'] >= ref_f1 - tolerance]
    if not near:
        near = [row for row in rows if row['Mean validation F1-Score'] >= best_f1 - tolerance]

    def key(row: dict):
        bwt = row['Mean validation BWT']
        fwt = row['Mean validation FWT']
        forgetting = row['Mean validation Forgetting']
        q_free = row['Mean validation Final quantum free mass']
        m_free = row['Mean validation Final mask free mass']
        rest_f1 = row['Mean validation Restricted new-task F1']
        rest_score = 0.0 if np.isnan(rest_f1) else rest_f1
        cap_score = 0.5 * q_free + 0.5 * m_free
        transfer_score = min(bwt, fwt) - forgetting
        return (
            bwt > 0 and fwt > 0,
            round(rest_score, 3),
            round(cap_score, 3),
            round(transfer_score, 4),
            row['Mean validation F1-Score'],
            row['Mean validation Avg ACC'],
            -row['Parameters'],
            -row['release_floor'],
        )

    chosen = max(near, key=key)
    for row in rows:
        row['Within best F1 tolerance'] = row['Mean validation F1-Score'] >= best_f1 - tolerance
        row['Within baseline F1 tolerance'] = (
            row['Mean validation F1-Score'] >= baseline_val_f1 - tolerance
            if baseline_val_f1 is not None else True
        )
        row['Selected'] = row is chosen
    return chosen


def select_configuration(
    tasks,
    q: int,
    mode: str,
    args,
    out: Path,
    task_class_indices=None,
    num_semantic_classes: int = NUM_CLASSES,
    baseline_val_f1: float | None = None,
    file_prefix: str = 'validation',
) -> tuple[dict, float]:
    """Validation-only capacity- and transfer-aware configuration selection (supports staged search)."""
    n = len(tasks)
    is_lrsa = mode.startswith('lrsa')
    if is_lrsa:
        eligible_ranks = [
            r for r in sorted(set(args.ranks))
            if param_count(
                q, n, r, mode, num_semantic_classes,
                hidden_dim=args.hidden_dim, use_residual=args.use_residual, use_film=args.use_film,
            ) < param_count(
                q, n, 1, 'full', num_semantic_classes, hidden_dim=args.hidden_dim
            )
        ]
        if not eligible_ranks:
            raise ValueError('No candidate rank saves registered parameters over full QHAT')
    else:
        eligible_ranks = [1]

    floors = sorted(set(args.release_floors)) if mode in TRANSFER_MODES else [0.0]
    release_mode = args.release_mode if is_lrsa else ('uniform' if mode in TRANSFER_MODES else 'none')
    occ_reg = args.occupancy_reg if is_lrsa else False
    protocols = [
        (seed, seed_order(n) if i % 2 == 0 else tune_alt_order(n))
        for i, seed in enumerate(args.tune_seeds)
    ]

    base_cfg = {
        'rank': eligible_ranks[0],
        'release_floor': floors[0],
        'release_mode': release_mode,
        'fisher_beta': args.fisher_betas[0],
        'c_reg': args.c_regs[0],
        'rho': args.rhos[0],
        'lambda_budget': args.lambda_budget,
        'q_cap_weight': args.q_cap_weight,
        'c_cap_weight': args.c_cap_weight,
        'replay_weight': args.replay_weights[0],
        'memory_per_class': args.memory_per_classes[0],
        'ewc_lambda': args.ewc_lambdas[0],
        'old_head_lr': args.old_head_lrs[0],
    }

    rows: list[dict] = []
    raw: list[dict] = []
    seen_cfgs: set[tuple] = set()

    def eval_list(candidates: list[dict]) -> dict:
        stage_rows = []
        for cfg in candidates:
            sig = tuple(sorted(cfg.items()))
            if sig in seen_cfgs:
                existing = next(r for r in rows if tuple(sorted({k: r[k] for k in cfg}.items())) == sig)
                stage_rows.append(existing)
                continue
            seen_cfgs.add(sig)
            row, r_raw = _evaluate_val_candidate(
                tasks, q, mode, cfg, protocols, args.epochs,
                hidden_dim=args.hidden_dim,
                quantum_budget=args.quantum_budget,
                val_restricted_q_budget=args.val_restricted_quantum_budget,
                task_class_indices=task_class_indices,
                num_semantic_classes=num_semantic_classes,
                use_residual=args.use_residual,
                use_film=args.use_film,
                use_kd=args.use_kd,
                use_ewc=args.use_ewc,
                refine_old_heads=args.refine_old_heads,
                occupancy_reg=occ_reg,
            )
            rows.append(row)
            stage_rows.append(row)
            raw.extend(r_raw)
            print(
                f'[{mode} val] rank={cfg["rank"]} floor={cfg["release_floor"]} '
                f'c_reg={cfg["c_reg"]} rho={cfg["rho"]} rw={cfg["replay_weight"]} '
                f'mem={cfg["memory_per_class"]} ewc={cfg["ewc_lambda"]} -> '
                f'F1={row["Mean validation F1-Score"]:.4f} ACC={row["Mean validation Avg ACC"]:.4f} '
                f'BWT={row["Mean validation BWT"]:.4f} FWT={row["Mean validation FWT"]:.4f} '
                f'q_free={row["Mean validation Final quantum free mass"]:.4f} '
                f'm_free={row["Mean validation Final mask free mass"]:.4f}',
                flush=True,
            )
        return _pick_best_validation_row(stage_rows, args.tolerance, baseline_val_f1=baseline_val_f1)

    # Stage 1: rank x release_floor
    stage1_cfgs = [
        {**base_cfg, 'rank': r, 'release_floor': f}
        for r in eligible_ranks for f in floors
    ]
    best = eval_list(stage1_cfgs)
    best_cfg = {k: best[k] for k in base_cfg}

    # Stage 2 (if multiple capacity candidates provided): c_reg x rho
    if len(set(args.c_regs)) > 1 or (occ_reg and len(set(args.rhos)) > 1):
        rho_vals = sorted(set(args.rhos)) if occ_reg else [best_cfg['rho']]
        stage2_cfgs = [
            {**best_cfg, 'c_reg': cr, 'rho': rh}
            for cr in sorted(set(args.c_regs)) for rh in rho_vals
        ]
        best = eval_list(stage2_cfgs)
        best_cfg = {k: best[k] for k in base_cfg}

    # Stage 3 (coordinate refinement of transfer / consolidation knobs).
    if mode in TRANSFER_MODES:
        for param_name, values in [
            ('fisher_beta', sorted(set(args.fisher_betas)) if release_mode == 'adaptive' else [best_cfg['fisher_beta']]),
            ('replay_weight', sorted(set(args.replay_weights))),
            ('memory_per_class', sorted(set(args.memory_per_classes))),
            ('ewc_lambda', sorted(set(args.ewc_lambdas))),
            ('old_head_lr', sorted(set(args.old_head_lrs))),
        ]:
            if len(values) > 1:
                best = eval_list([{**best_cfg, param_name: v} for v in values])
                best_cfg = {k: best[k] for k in base_cfg}

    chosen = _pick_best_validation_row(rows, args.tolerance, baseline_val_f1=baseline_val_f1)
    pd.DataFrame(raw).to_csv(out / f'{file_prefix}_per_run.csv', index=False)
    pd.DataFrame(rows).to_csv(out / f'{file_prefix}_selection.csv', index=False)

    if not (chosen['Mean validation BWT'] > 0 and chosen['Mean validation FWT'] > 0):
        print(f'WARNING [{mode}]: selected configuration did not achieve both positive validation transfers.')
    locked = {k: chosen[k] for k in base_cfg}
    locked['rank'] = int(locked['rank'])
    locked['memory_per_class'] = int(locked['memory_per_class'])
    print(
        f'Locked [{mode}]: rank={locked["rank"]}, release={locked["release_floor"]}, '
        f'c_reg={locked["c_reg"]}, rho={locked["rho"]}, rw={locked["replay_weight"]}, '
        f'mem={locked["memory_per_class"]}, ewc={locked["ewc_lambda"]} '
        f'(val F1={chosen["Mean validation F1-Score"]:.4f})',
        flush=True,
    )
    return locked, float(chosen['Mean validation F1-Score'])


# ---------------------------------------------------------------------------
# Paired statistical comparisons (95% CI, paired t-test, Wilcoxon)
# ---------------------------------------------------------------------------
def compute_paired_statistics(
    df_per_seed: pd.DataFrame,
    proposed_label: str,
    reference_label: str,
    metrics: list[str],
    group_col: str = 'Mode',
    n_bootstrap: int = 2000,
) -> pd.DataFrame:
    """Paired differences, 95% CIs (t & bootstrap), paired t-test, Wilcoxon, and Cohen's dz."""
    a_df = df_per_seed[df_per_seed[group_col] == proposed_label].set_index('Seed')
    b_df = df_per_seed[df_per_seed[group_col] == reference_label].set_index('Seed')
    common_seeds = sorted(set(a_df.index).intersection(set(b_df.index)))
    if not common_seeds:
        return pd.DataFrame()

    rng = np.random.default_rng(2026)
    out_rows = []
    for metric in metrics:
        if metric not in a_df.columns or metric not in b_df.columns:
            continue
        va = a_df.loc[common_seeds, metric].to_numpy(dtype=np.float64)
        vb = b_df.loc[common_seeds, metric].to_numpy(dtype=np.float64)
        diff = va - vb
        n = len(diff)
        mean_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
        se_diff = sd_diff / math.sqrt(n) if n > 1 else 0.0

        if n > 1 and se_diff > 0:
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            ci_low, ci_high = mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff
            t_stat, t_pval = stats.ttest_rel(va, vb)
            t_stat, t_pval = float(t_stat), float(t_pval)
            dz = mean_diff / sd_diff
        else:
            ci_low = ci_high = mean_diff
            t_stat, t_pval = np.nan, (1.0 if mean_diff == 0 else np.nan)
            dz = np.nan

        if n > 1 and np.any(diff != 0):
            try:
                w_stat, w_pval = stats.wilcoxon(diff, zero_method='wilcox', alternative='two-sided')
                w_stat, w_pval = float(w_stat), float(w_pval)
            except ValueError:
                w_stat, w_pval = np.nan, np.nan
        else:
            w_stat, w_pval = np.nan, (1.0 if np.all(diff == 0) else np.nan)

        boot_idx = rng.integers(0, n, size=(n_bootstrap, n))
        boot_means = diff[boot_idx].mean(axis=1)
        boot_low, boot_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

        out_rows.append({
            'Proposed': proposed_label,
            'Reference': reference_label,
            'Metric': metric,
            'Paired seeds': n,
            'Proposed mean': float(np.mean(va)),
            'Reference mean': float(np.mean(vb)),
            'Mean diff (Prop - Ref)': mean_diff,
            'SD diff': sd_diff,
            'CI95 low (t)': ci_low,
            'CI95 high (t)': ci_high,
            'CI95 low (boot)': boot_low,
            'CI95 high (boot)': boot_high,
            'Paired t-stat': t_stat,
            'Paired t p-value': t_pval,
            'Wilcoxon stat': w_stat,
            'Wilcoxon p-value': w_pval,
            'Cohen dz': dz,
            'Wins': int(np.sum(diff > 1e-12)),
            'Ties': int(np.sum(np.abs(diff) <= 1e-12)),
            'Losses': int(np.sum(diff < -1e-12)),
        })
    return pd.DataFrame(out_rows)


# ---------------------------------------------------------------------------
# Tables, Exports, and Publication Figures
# ---------------------------------------------------------------------------
def write_table(results, label: str, title: str, path: Path) -> pd.DataFrame:
    df = pd.DataFrame([{label: k, **{m: v['metrics'][m] for m in METRIC_NAMES}} for k, v in results])
    df.loc[len(df)] = {label: 'average', **df[METRIC_NAMES].mean().to_dict()}
    print('\n' + title + '\n' + df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    df.to_csv(path, index=False)
    return df


def save_run(result: dict, out: Path, stem: str) -> None:
    n = result['matrix'].shape[1]
    labels = [f'Task {i + 1}' for i in range(n)]
    for j, name in enumerate(['accuracy', 'macro_f1', 'macro_precision', 'macro_recall', 'group_ba', 'group_f1']):
        pd.DataFrame(
            np.vstack([result['initial'][:, j], result['matrix'][:, :, j]]),
            columns=labels, index=range(n + 1)
        ).to_csv(out / f'{stem}_{name}_matrix.csv', index_label='Stage')
    for name in ('capacity', 'epochs', 'confusions'):
        result[name].to_csv(out / f'{stem}_{name}.csv', index=False)


def finish(fig, path: Path, show: bool, dpi: int = 300) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)


def export_publication_fig(fig, out: Path, stem: str, show: bool) -> None:
    fig.tight_layout()
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'{stem}.{ext}', dpi=600, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)


def plot_parameter_count_vs_mask_positions(
    out: Path,
    q: int = NUM_QUBITS,
    n: int = NUM_TASKS_EXPECTED,
    hidden_widths: tuple[int, ...] = GRAPH01_HIDDEN_WIDTHS,
    task_class_indices: list[tuple[int, int]] | None = None,
    num_semantic_classes: int = NUM_CLASSES,
    show: bool = False,
    filename: str = 'graph_01_parameter_count_vs_mask_positions',
    mode: str = 'full',
    rank: int = 1,
    use_residual: bool = True,
    use_film: bool = True,
):
    """Graph 01: Direct model-instantiated QHAT / LRSA-QHAT+ parameter count vs available mask positions per task."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    parameter_counts = []
    mask_positions = []
    rows = []

    for h in hidden_widths:
        model = LRSAQHAT(
            q=q,
            n=n,
            rank=rank,
            mode=mode,
            hidden_dim=h,
            quantum_budget=4 * q,
            task_class_indices=task_class_indices,
            num_semantic_classes=num_semantic_classes,
            use_residual=use_residual,
            use_film=use_film,
            build_circuit=False,
        )
        total_params = sum(p.numel() for p in model.parameters())
        total_masks = model.d
        assert total_params == param_count(
            q, n, rank, mode,
            model.num_semantic_classes,
            hidden_dim=h,
            use_residual=use_residual,
            use_film=use_film,
        )

        parameter_counts.append(total_params)
        mask_positions.append(total_masks)
        rows.append({
            'Hidden width': h,
            'Quantum mask positions': 4 * q,
            'Classical mask positions': 2 * h,
            'Total mask positions': total_masks,
            'Registered parameters': total_params,
            'Shared head classes': model.num_semantic_classes,
        })

    pd.DataFrame(rows).to_csv(out / f'{filename}.csv', index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    model_name = (
        'LRSA-QHAT+' if mode == 'lrsa-transfer'
        else 'Enhanced QHAT'
    )
    ax.scatter(
        parameter_counts,
        mask_positions,
        color='#198754' if mode == 'lrsa-transfer' else '#1f77b4',
        s=90,
        zorder=3,
    )

    offsets = [(10, -16), (10, 8), (10, 8), (-10, 8)]
    for i, (h, p_cnt, m_pos) in enumerate(zip(hidden_widths, parameter_counts, mask_positions)):
        offset = offsets[i % len(offsets)]
        ax.annotate(
            f'H={h}: ({p_cnt:,}, {m_pos})',
            xy=(p_cnt, m_pos),
            xytext=offset,
            textcoords='offset points',
            fontsize=13,
            ha='right' if h == hidden_widths[-1] else 'left',
        )

    ax.set_title(
        f'{model_name} (UNSW-NB15): Model parameter count versus mask dimension',
        fontsize=16,
        pad=12,
    )
    ax.set_xlabel(f'Total registered model parameters ({n} tasks)', fontsize=16)
    ax.set_ylabel('Available attention-mask positions per task', fontsize=16)

    x_upper = max(3500, int(math.ceil(max(parameter_counts) * 1.12 / 500.0) * 500))
    y_upper = max(110, int(math.ceil(max(mask_positions) * 1.15 / 20.0) * 20))
    ax.set_xlim(0, x_upper)
    ax.set_ylim(0, y_upper)
    ax.set_xticks(range(0, x_upper + 1, 500))
    ax.set_yticks(range(0, y_upper + 1, 20))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.tick_params(axis='both', labelsize=14, length=6)
    ax.grid(True, alpha=0.20, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.3)
    ax.spines['bottom'].set_linewidth(1.3)

    export_publication_fig(fig, out, filename, show)


def plot_mask_capacity_exhaustion(
    capacity_runs: dict[str, list[dict]],
    n: int,
    out: Path,
    show: bool = False,
    filename: str = 'fig2_mask_capacity_exhaustion',
) -> None:
    """Fig 2: Natural mask capacity preservation, quantum capacity, and actual parameter reuse."""
    stages = np.arange(1, n + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True)
    panel_specs = [
        ('Mask free mass', 'Remaining natural mask mass (%)', 'A. Overall natural capacity', 100.0, (0, 105)),
        ('Quantum free mass', 'Remaining quantum mask mass (%)', 'B. Quantum natural capacity', 100.0, (0, 105)),
        ('Occupied update L2', 'Actual occupied parameter update (L2)', 'C. Controlled parameter reuse', 1.0, None),
    ]
    export_rows = []
    for mode_label, runs in capacity_runs.items():
        display = NAMES.get(mode_label, mode_label)
        for ax, (col, ylabel, title, scale, ylim) in zip(axes, panel_specs):
            arr = np.stack([r['capacity'][col].to_numpy(dtype=np.float64) for r in runs]) * scale
            mean = arr.mean(0)
            sd = arr.std(0, ddof=1) if len(arr) > 1 else np.zeros(n)
            line, = ax.plot(stages, mean, marker='o', linewidth=2.0, label=display)
            ax.fill_between(stages, mean - sd, mean + sd, color=line.get_color(), alpha=0.14)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('Number of Tasks Learned', fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_xticks(stages)
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.grid(alpha=0.2)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            for idx in range(n):
                export_rows.append({
                    'Mode': mode_label, 'Stage': idx + 1, 'Metric': col,
                    'Mean': float(mean[idx] / scale), 'SD': float(sd[idx] / scale),
                    'Seeds': len(runs),
                })

    axes[0].legend(fontsize=8.5, loc='best')
    pd.DataFrame(export_rows).to_csv(out / f'{filename}.csv', index=False)
    export_publication_fig(fig, out, filename, show)


def plot_budget_sensitivity(
    budget_df: pd.DataFrame,
    out: Path,
    show: bool = False,
    filename: str = 'fig1_parameter_budget_sensitivity',
) -> None:
    """Fig 1: Classification performance under restricted quantum and classical parameter budgets."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    sweeps = [
        ('quantum', 'Quantum Budget', f'Eligible quantum angles (out of {4 * NUM_QUBITS})', 'A. Quantum parameter budget'),
        ('classical', 'Hidden Width', 'Classical hidden width (H)', 'B. Classical hidden-width budget'),
    ]
    for ax, (sweep_name, x_col, xlabel, title) in zip(axes, sweeps):
        sub = budget_df[budget_df['Sweep'] == sweep_name]
        for mode_label, grp in sub.groupby('Mode', sort=False):
            agg = grp.groupby(x_col)['F1-Score'].agg(['mean', 'std']).reset_index().sort_values(x_col)
            x_vals = agg[x_col].to_numpy()
            y_mean = agg['mean'].to_numpy() * 100.0
            y_sd = agg['std'].fillna(0.0).to_numpy() * 100.0
            display = NAMES.get(mode_label, mode_label)
            line, = ax.plot(x_vals, y_mean, marker='o', linewidth=2.0, label=display)
            ax.fill_between(x_vals, y_mean - y_sd, y_mean + y_sd, color=line.get_color(), alpha=0.14)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel('Macro-F1 (%)', fontsize=12)
        ax.grid(alpha=0.2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(fontsize=9, loc='lower right')

    budget_df.to_csv(out / f'{filename}.csv', index=False)
    export_publication_fig(fig, out, filename, show)


def plots(
    result: dict,
    q: int,
    n: int,
    rank: int,
    mode: str,
    out: Path,
    show: bool,
    capacity_runs: dict[str, list[dict]],
    num_semantic_classes: int = NUM_CLASSES,
    hidden_dim: int = HIDDEN_DIM,
) -> None:
    # 1. Task-wise learning curve (10 distinct colors for UNSW-NB15)
    fig, ax = plt.subplots(figsize=(11, 6))
    cmap = plt.get_cmap('tab10')
    for d in range(n):
        ax.plot(
            range(n + 1), 100 * np.r_[result['initial'][d, 0], result['matrix'][:, d, 0]],
            marker='o', color=cmap(d % 10), label=f'Task {d + 1}'
        )
    ax.set(
        xlabel='Number of Tasks Learned', ylabel='Task Accuracy (%)', ylim=(0, 105),
        xticks=range(n + 1), title=NAMES[mode] + ' (UNSW-NB15) — task-wise accuracy'
    )
    ax.legend(loc='upper left', ncol=2, fontsize=9)
    ax.grid(alpha=0.2)
    finish(fig, out / 'learning_curve.png', show)

    # 2. Registered parameter growth
    rows = []
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in ('full', 'lrsa-mask', 'lrsa'):
        counts = [
            param_count(q, t, rank, m, num_semantic_classes, hidden_dim=hidden_dim)
            for t in range(1, n + 1)
        ]
        ax.plot(range(1, n + 1), counts, marker='o', label=NAMES[m])
        rows.extend(
            {'Mode': m, 'Tasks': t, 'Registered parameters': v,
             'Increase per task': 0 if t == 1 else v - counts[t - 2]}
            for t, v in enumerate(counts, 1)
        )
    ax.set(
        xlabel='Number of Tasks', ylabel='Registered Model Parameters',
        xticks=range(1, n + 1), title='Parameter growth (UNSW-NB15, model only)'
    )
    ax.legend()
    ax.grid(alpha=0.2)
    finish(fig, out / 'parameter_growth.png', show)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'parameter_growth.csv', index=False)
    print('\nPARAMETER GROWTH ANALYSIS\n' + df.to_string(index=False))

    # 3. Supporting empirical masking capacity figure
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    summaries = []
    for label, runs in capacity_runs.items():
        for ax, col in zip(axes, ['Seen ACC', 'Mask free mass']):
            arr = np.stack([r['capacity'][col].to_numpy() for r in runs])
            avg = arr.mean(0) * 100
            sd = arr.std(0, ddof=1) * 100 if len(arr) > 1 else np.zeros(n)
            stages = np.arange(1, n + 1)
            line, = ax.plot(stages, avg, marker='o', label=NAMES.get(label, label))
            ax.fill_between(stages, avg - sd, avg + sd, color=line.get_color(), alpha=0.12)
            for i in range(n):
                summaries.append({
                    'Mode': label, 'Stage': i + 1, 'Metric': col,
                    'Mean': avg[i] / 100, 'SD': sd[i] / 100, 'Seeds': len(runs)
                })
    axes[0].set(
        ylabel='Seen-task accuracy (%)', ylim=(0, 105),
        title=f'Empirical masking capacity and performance — paired seeds, order {order_label(seed_order(n))}'
    )
    axes[1].set(
        xlabel='Number of Tasks Learned', ylabel='Remaining soft-mask mass (%)',
        ylim=(0, 105), xticks=range(1, n + 1)
    )
    for ax in axes:
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)
    finish(fig, out / 'mask_capacity.png', show)
    pd.DataFrame(summaries).to_csv(out / 'empirical_capacity_summary.csv', index=False)

    # 4. Fig 2: Publication capacity preservation & controlled reuse plot
    plot_mask_capacity_exhaustion(capacity_runs, n, out, show=show)

    cap_rows = []
    summary_metrics = [
        'Avg ACC', 'F1-Score', 'BWT', 'FWT', 'Forgetting',
        'Final mask free mass', 'Final quantum free mass',
        'Final mask saturation', 'Mean occupied update L2', 'Total storage bytes',
    ]
    for label, runs in capacity_runs.items():
        for k in summary_metrics:
            values = [r['metrics'][k] for r in runs]
            cap_rows.append({
                'Mode': label, 'Metric': k, 'Mean': float(np.mean(values)),
                'SD': float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            })
    print('\nEMPIRICAL MASKING CAPACITY & REUSE — FINAL METRICS\n' +
          pd.DataFrame(cap_rows).to_string(index=False, float_format=lambda x: f'{x:.4f}'))


# ---------------------------------------------------------------------------
# Experimental Validation Suites (Ablations + Restricted-Budget Study)
# ---------------------------------------------------------------------------
def run_component_ablations(
    tasks,
    q: int,
    seeds: list[int],
    epochs: int,
    locked_cfg: dict,
    split: str,
    hidden_dim: int,
    quantum_budget: int,
    task_class_indices,
    num_semantic_classes: int,
    out: Path,
) -> None:
    """Independently disable each proposed mechanism and compare via paired statistics."""
    n = len(tasks)
    order = seed_order(n)
    variants = [
        ('full_lrsa_transfer', {}),
        ('no_occupancy_reg', {'occupancy_reg': False}),
        ('uniform_release', {'release_mode': 'uniform'}),
        ('no_release', {'release_mode': 'none', 'release_floor': 0.0}),
        ('no_ewc', {'use_ewc': False, 'ewc_lambda': 0.0}),
        ('no_kd', {'use_kd': False}),
        ('no_quantum_residual', {'use_residual': False}),
        ('no_film', {'use_film': False}),
        ('no_old_head_refine', {'refine_old_heads': False}),
    ]
    if task_class_indices is not None:
        variants.append(
            ('no_semantic_head', {'task_class_indices': None, 'num_semantic_classes': NUM_CLASSES})
        )

    records = []
    for name, overrides in variants:
        print(f'\nRunning component ablation: {name}', flush=True)
        for seed in seeds:
            kwargs = dict(
                rank=locked_cfg['rank'],
                mode='lrsa-transfer',
                split=split,
                release_floor=locked_cfg['release_floor'],
                release_mode=locked_cfg['release_mode'],
                fisher_beta=locked_cfg['fisher_beta'],
                memory_per_class=locked_cfg['memory_per_class'],
                replay_weight=locked_cfg['replay_weight'],
                ewc_lambda=locked_cfg['ewc_lambda'],
                c_reg=locked_cfg['c_reg'],
                rho=locked_cfg['rho'],
                lambda_budget=locked_cfg['lambda_budget'],
                q_cap_weight=locked_cfg['q_cap_weight'],
                c_cap_weight=locked_cfg['c_cap_weight'],
                occupancy_reg=True,
                use_kd=True,
                use_ewc=True,
                use_residual=True,
                use_film=True,
                refine_old_heads=True,
                old_head_lr=locked_cfg['old_head_lr'],
                hidden_dim=hidden_dim,
                quantum_budget=quantum_budget,
                task_class_indices=task_class_indices,
                num_semantic_classes=num_semantic_classes,
            )
            kwargs.update(overrides)
            r = run_experiment(tasks, q, order, seed, epochs, **kwargs)
            records.append({'Variant': name, 'Seed': seed, **r['metrics']})

    df = pd.DataFrame(records)
    df.to_csv(out / 'component_ablation_per_seed.csv', index=False)
    stat_cols = METRIC_NAMES + [
        'Forgetting', 'Final mask free mass', 'Final quantum free mass',
        'Final mask saturation', 'Mean occupied update L2', 'Registered parameters',
    ]
    summary = df.groupby('Variant', sort=False)[stat_cols].agg(['mean', 'std'])
    summary.to_csv(out / 'component_ablation_summary.csv')
    print('\nCOMPONENT ABLATION SUMMARY\n' + summary.to_string(float_format=lambda x: f'{x:.4f}'))

    stat_tables = []
    for name, _ in variants[1:]:
        st = compute_paired_statistics(
            df, proposed_label='full_lrsa_transfer', reference_label=name,
            metrics=stat_cols, group_col='Variant',
        )
        stat_tables.append(st)
    if stat_tables:
        all_stats = pd.concat(stat_tables, ignore_index=True)
        all_stats.to_csv(out / 'component_ablation_paired_stats.csv', index=False)


def run_budget_sensitivity_study(
    tasks,
    q: int,
    seeds: list[int],
    epochs: int,
    lrsa_cfg: dict,
    baseline_cfg: dict,
    split: str,
    task_class_indices,
    num_semantic_classes: int,
    out: Path,
    show: bool,
) -> None:
    """Restricted quantum-budget (6,12,18,24) and classical hidden-width (2,3,4,6) comparison."""
    n = len(tasks)
    order = seed_order(n)
    rows = []

    def eval_pair(sweep_name: str, q_budget: int, h_dim: int):
        for mode_name, cfg in [('full', baseline_cfg), ('full-transfer', baseline_cfg), ('lrsa-transfer', lrsa_cfg)]:
            for seed in seeds:
                eff_rank = min(cfg['rank'], 4 * q + 2 * h_dim)
                r = run_experiment(
                    tasks, q, order, seed, epochs,
                    rank=eff_rank,
                    mode=mode_name,
                    split=split,
                    release_floor=cfg['release_floor'] if mode_name in TRANSFER_MODES else 0.0,
                    release_mode=(
                        cfg['release_mode'] if mode_name == 'lrsa-transfer'
                        else ('uniform' if mode_name == 'full-transfer' else 'none')
                    ),
                    fisher_beta=cfg['fisher_beta'],
                    memory_per_class=cfg['memory_per_class'],
                    replay_weight=cfg['replay_weight'],
                    ewc_lambda=cfg['ewc_lambda'],
                    c_reg=cfg['c_reg'],
                    rho=cfg['rho'],
                    lambda_budget=cfg['lambda_budget'],
                    q_cap_weight=cfg['q_cap_weight'],
                    c_cap_weight=cfg['c_cap_weight'],
                    occupancy_reg=(mode_name == 'lrsa-transfer'),
                    old_head_lr=cfg['old_head_lr'],
                    hidden_dim=h_dim,
                    quantum_budget=q_budget,
                    task_class_indices=task_class_indices,
                    num_semantic_classes=num_semantic_classes,
                )
                rows.append({
                    'Sweep': sweep_name,
                    'Quantum Budget': q_budget,
                    'Hidden Width': h_dim,
                    'Mode': mode_name,
                    'Seed': seed,
                    **r['metrics'],
                })

    for qb in QUANTUM_BUDGET_SWEEP:
        print(f'Restricted-budget study [quantum_budget={qb}, hidden_dim={HIDDEN_DIM}]', flush=True)
        eval_pair('quantum', qb, HIDDEN_DIM)

    for hd in HIDDEN_WIDTH_SWEEP:
        print(f'Restricted-budget study [quantum_budget={4 * q}, hidden_dim={hd}]', flush=True)
        eval_pair('classical', 4 * q, hd)

    budget_df = pd.DataFrame(rows)
    plot_budget_sensitivity(budget_df, out, show=show)

    stat_parts = []
    for (sweep_name, qb, hd), grp in budget_df.groupby(['Sweep', 'Quantum Budget', 'Hidden Width']):
        st = compute_paired_statistics(
            grp, proposed_label='lrsa-transfer', reference_label='full-transfer',
            metrics=['Avg ACC', 'F1-Score', 'BWT', 'FWT', 'Forgetting', 'Final mask free mass'],
        )
        if not st.empty:
            st.insert(0, 'Hidden Width', hd)
            st.insert(0, 'Quantum Budget', qb)
            st.insert(0, 'Sweep', sweep_name)
            stat_parts.append(st)
    if stat_parts:
        pd.concat(stat_parts, ignore_index=True).to_csv(out / 'budget_sensitivity_paired_stats.csv', index=False)


def main():
    verify_protection_and_budget_invariants()

    p = argparse.ArgumentParser(description='UNSW-NB15 LRSA-QHAT continual learning benchmark & validation suite.')
    p.add_argument('--data', type=Path, default=DATA_PATH)
    p.add_argument('--mode', choices=MODES, default='lrsa-transfer')
    p.add_argument('--rank', type=int, help='Explicit rank; skips validation search')
    p.add_argument('--ranks', nargs='+', type=int, default=[2, 4, 6])
    p.add_argument('--release-floor', type=float, help='Explicit release floor (requires --rank)')
    p.add_argument('--release-floors', nargs='+', type=float, default=RELEASE_FLOORS)
    p.add_argument('--release-mode', choices=['adaptive', 'uniform', 'none'], default='adaptive',
                   help='Fisher-aware adaptive release vs uniform release vs no release')
    p.add_argument('--fisher-beta', type=float, default=None, help='Explicit Fisher adaptive-release beta')
    p.add_argument('--fisher-betas', nargs='+', type=float, default=[FISHER_BETA])
    p.add_argument('--c-reg', type=float, default=None, help='Explicit capacity regularization weight')
    p.add_argument('--c-regs', nargs='+', type=float, default=[C_REG],
                   help='Validation candidates for capacity regularization (e.g. 0.05 0.10 0.20)')
    p.add_argument('--rho', type=float, default=None, help='Explicit target cumulative occupancy rho')
    p.add_argument('--rhos', nargs='+', type=float, default=[TARGET_RHO],
                   help='Validation candidates for target occupancy (e.g. 0.60 0.70 0.80)')
    p.add_argument('--lambda-budget', type=float, default=LAMBDA_BUDGET)
    p.add_argument('--q-cap-weight', type=float, default=Q_CAP_WEIGHT)
    p.add_argument('--c-cap-weight', type=float, default=C_CAP_WEIGHT)
    p.add_argument('--occupancy-reg', action=argparse.BooleanOptionalAction, default=True,
                   help='Cumulative occupancy-aware regularization for LRSA modes')
    p.add_argument('--memory-per-class', type=int, default=None)
    p.add_argument('--memory-per-classes', nargs='+', type=int, default=[MEMORY_PER_CLASS])
    p.add_argument('--replay-weight', type=float, default=None)
    p.add_argument('--replay-weights', nargs='+', type=float, default=[REPLAY_WEIGHT])
    p.add_argument('--ewc-lambda', type=float, default=None)
    p.add_argument('--ewc-lambdas', nargs='+', type=float, default=[EWC_LAMBDA])
    p.add_argument('--use-ewc', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--use-kd', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--use-residual', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--use-film', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--refine-old-heads', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--old-head-lr', type=float, default=None)
    p.add_argument('--old-head-lrs', nargs='+', type=float, default=[OLD_HEAD_LR])
    p.add_argument('--semantic-head', action=argparse.BooleanOptionalAction, default=None,
                   help='Class-semantic shared head (default: auto-detect from .npz/--task-classes, else 2-class)')
    p.add_argument('--task-classes', type=str, default=None,
                   help='Optional explicit 10 task class pairs, e.g. "Normal,Generic;Normal,Exploits;..."')
    p.add_argument('--expected-semantic-classes', type=int, default=None,
                   help='Optional strict assertion on resolved unique semantic class count')
    p.add_argument('--hidden-dim', type=int, default=HIDDEN_DIM,
                   help='Classical hidden layer width (default: 6)')
    p.add_argument('--quantum-budget', type=int, default=DEFAULT_QUANTUM_BUDGET,
                   help='Number of eligible quantum rotation angles out of 4*q (e.g. 6, 12, 18, 24)')
    p.add_argument('--val-restricted-quantum-budget', type=int, default=None,
                   help='Optional restricted quantum budget probed during validation selection (e.g. 12)')
    p.add_argument('--tune-baseline', action=argparse.BooleanOptionalAction, default=True,
                   help='Independently tune full-transfer QHAT baseline on validation')
    p.add_argument('--tune-seeds', nargs='+', type=int, default=TUNE_SEEDS)
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--extended-seeds', action='store_true',
                   help='Use 10 deterministic evaluation seeds for stronger paired statistical power')
    p.add_argument('--tolerance', type=float, default=TRANSFER_TOLERANCE)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--sequence-epochs', type=int, default=SEQ_EPOCHS)
    p.add_argument('--phase', choices=['all', 'tune', 'report'], default='all')
    p.add_argument('--eval-split', choices=['validation', 'test'], default='test')
    p.add_argument('--ablate', action='store_true', help='Compare all 6 model modes')
    p.add_argument('--ablate-components', action='store_true',
                   help='Run leave-one-out component ablations with paired statistical tests')
    p.add_argument('--run-budget-study', action='store_true',
                   help='Run restricted quantum & classical budget sweeps and generate Fig 1')
    p.add_argument('--skip-reference', action='store_true')
    p.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    p.add_argument('--output', type=Path, default=Path('unsw_lrsa_transfer_boosted_results'))
    p.add_argument('--show', action='store_true')
    args = p.parse_args()

    if args.extended_seeds:
        args.seeds = list(EXTENDED_SEEDS)

    # Resolve explicit overrides into candidate lists if provided.
    if args.fisher_beta is not None:
        args.fisher_betas = [args.fisher_beta]
    if args.c_reg is not None:
        args.c_regs = [args.c_reg]
    if args.rho is not None:
        args.rhos = [args.rho]
    if args.memory_per_class is not None:
        args.memory_per_classes = [args.memory_per_class]
    if args.replay_weight is not None:
        args.replay_weights = [args.replay_weight]
    if args.ewc_lambda is not None:
        args.ewc_lambdas = [args.ewc_lambda]
    if args.old_head_lr is not None:
        args.old_head_lrs = [args.old_head_lr]

    q, n = NUM_QUBITS, NUM_TASKS_EXPECTED
    max_d = 4 * q + 2 * args.hidden_dim
    if (min(args.threads, args.epochs, args.sequence_epochs, args.hidden_dim) < 1
            or not 1 <= args.quantum_budget <= 4 * q
            or not math.isfinite(args.tolerance) or args.tolerance < 0
            or any(not 1 <= r <= max_d for r in args.ranks)
            or (args.rank is not None and not 1 <= args.rank <= max_d)
            or any(not 0 <= f <= 1 for f in args.release_floors)
            or (args.release_floor is not None and not 0 <= args.release_floor <= 1)
            or any(m < 1 for m in args.memory_per_classes)
            or any(not math.isfinite(w) or w <= 0 for w in args.replay_weights)
            or any(not math.isfinite(lr) or lr <= 0 for lr in args.old_head_lrs)
            or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.tune_seeds)) != len(args.tune_seeds)):
        p.error('Invalid configuration')
    if args.release_floor is not None and (args.rank is None and args.mode.startswith('lrsa')):
        p.error('--release-floor requires explicit --rank in LRSA mode')
    if args.phase == 'tune' and args.rank is not None:
        p.error('--phase tune cannot be combined with explicit --rank')
    if args.phase == 'report' and args.mode.startswith('lrsa') and args.rank is None:
        p.error('--phase report requires a previously selected --rank')
    if args.mode in TRANSFER_MODES and args.rank is not None and args.release_floor is None:
        p.error('Explicit transfer --rank also requires --release-floor')

    torch.set_num_threads(args.threads)
    path = args.data
    out = args.output / 'unsw_nb15' / args.mode
    if args.eval_split == 'validation':
        out = out / 'validation_only'
    out.mkdir(parents=True, exist_ok=True)

    # Load validation splits first and resolve semantic class mapping.
    val_tasks, task_class_indices, semantic_class_names, prefixes, mapping_source = load_tasks(
        path, q, n, False,
        semantic_head=args.semantic_head,
        task_classes_override=args.task_classes,
        expected_semantic_classes=args.expected_semantic_classes,
    )
    semantic_active = task_class_indices is not None
    num_semantic_classes = len(semantic_class_names) if semantic_class_names is not None else NUM_CLASSES
    if semantic_active and semantic_class_names is not None:
        print(f'Semantic shared classifier enabled ({num_semantic_classes} classes, source={mapping_source}):')
        for idx, (pref, (c0, c1)) in enumerate(zip(prefixes, task_class_indices), 1):
            print(f'  Task {idx} ({pref}): label 0 -> [{c0}] {semantic_class_names[c0]}, '
                  f'label 1 -> [{c1}] {semantic_class_names[c1]}', flush=True)

    # Graph 01 instantiated directly from variable-width QHAT models (H = 4, 6, 16, 32).
    plot_parameter_count_vs_mask_positions(
        out=out,
        q=NUM_QUBITS,
        n=NUM_TASKS_EXPECTED,
        hidden_widths=GRAPH01_HIDDEN_WIDTHS,
        task_class_indices=task_class_indices,
        num_semantic_classes=num_semantic_classes,
        show=args.show,
    )

    # Independently tune full-transfer QHAT baseline on validation when comparing.
    baseline_cfg = {
        'rank': 1,
        'release_floor': args.release_floors[0],
        'release_mode': 'uniform',
        'fisher_beta': args.fisher_betas[0],
        'c_reg': args.c_regs[0],
        'rho': args.rhos[0],
        'lambda_budget': args.lambda_budget,
        'q_cap_weight': args.q_cap_weight,
        'c_cap_weight': args.c_cap_weight,
        'replay_weight': args.replay_weights[0],
        'memory_per_class': args.memory_per_classes[0],
        'ewc_lambda': args.ewc_lambdas[0],
        'old_head_lr': args.old_head_lrs[0],
    }
    baseline_val_f1 = None
    if args.tune_baseline and not args.skip_reference and args.mode == 'lrsa-transfer' and args.rank is None:
        print('\n--- Independently tuning full-transfer QHAT baseline on validation ---', flush=True)
        baseline_cfg, baseline_val_f1 = select_configuration(
            val_tasks, q, 'full-transfer', args, out,
            task_class_indices=task_class_indices,
            num_semantic_classes=num_semantic_classes,
            file_prefix='validation_full_transfer_baseline',
        )

    # Tune primary mode on validation (unless explicit config provided).
    if args.rank is None and (args.mode.startswith('lrsa') or args.mode == 'full-transfer'):
        print(f'\n--- Tuning {args.mode} on validation ---', flush=True)
        locked_cfg, _ = select_configuration(
            val_tasks, q, args.mode, args, out,
            task_class_indices=task_class_indices,
            num_semantic_classes=num_semantic_classes,
            baseline_val_f1=baseline_val_f1,
            file_prefix='validation_rank',
        )
        source = 'validation'
    else:
        locked_cfg = {
            **baseline_cfg,
            'rank': args.rank or 4,
            'release_floor': args.release_floor if args.release_floor is not None else (
                args.release_floors[0] if args.mode in TRANSFER_MODES else 0.0
            ),
            'release_mode': args.release_mode if args.mode.startswith('lrsa') else (
                'uniform' if args.mode in TRANSFER_MODES else 'none'
            ),
        }
        source = 'explicit' if args.rank is not None else 'not applicable'

    rank = int(locked_cfg['rank'])

    # LRSA-QHAT+ parameter count vs. mask positions
    if args.mode == 'lrsa-transfer':
        plot_parameter_count_vs_mask_positions(
            out=out,
            q=q,
            n=n,
            hidden_widths=GRAPH01_HIDDEN_WIDTHS,
            task_class_indices=task_class_indices,
            num_semantic_classes=num_semantic_classes,
            show=args.show,
            filename='graph_02_LRSA_QHAT_parameter_count_vs_mask_positions',
            mode='lrsa-transfer',
            rank=rank,
            use_residual=args.use_residual,
            use_film=args.use_film,
        )

    if (param_count(q, n, rank, args.mode, num_semantic_classes, hidden_dim=args.hidden_dim,
                    use_residual=args.use_residual, use_film=args.use_film)
            >= param_count(q, n, 1, 'full', num_semantic_classes, hidden_dim=args.hidden_dim)
            and args.mode.startswith('lrsa')):
        print('WARNING: specified rank has no total registered parameter saving.')

    # Reproducibility manifest & configuration.
    reproducibility = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'dataset_path': str(path),
        'dataset_sha256': sha256_file(path),
        'script_path': str(Path(__file__).resolve()),
        'script_sha256': sha256_file(Path(__file__).resolve()),
        'python_version': sys.version,
        'platform': platform.platform(),
        'versions': {
            'torch': torch.__version__,
            'pennylane': qml.__version__,
            'numpy': np.__version__,
            'pandas': pd.__version__,
            'sklearn': sklearn.__version__,
            'matplotlib': matplotlib.__version__,
        },
    }
    config = {
        'dataset': 'UNSW-NB15',
        'mode': args.mode,
        'selection_source': source,
        'locked_config': locked_cfg,
        'tuned_full_transfer_baseline': baseline_cfg,
        'baseline_validation_f1': baseline_val_f1,
        'occupancy_reg': args.occupancy_reg,
        'use_ewc': args.use_ewc,
        'use_kd': args.use_kd,
        'use_residual': args.use_residual,
        'use_film': args.use_film,
        'refine_old_heads': args.refine_old_heads,
        'semantic_head': semantic_active,
        'mapping_source': mapping_source,
        'num_semantic_classes': num_semantic_classes,
        'semantic_class_names': semantic_class_names,
        'task_class_indices': [list(pair) for pair in task_class_indices] if task_class_indices else None,
        'hidden_dim': args.hidden_dim,
        'quantum_budget': args.quantum_budget,
        'num_qubits': q,
        'readout_dim': READOUT_DIM,
        'num_tasks': n,
        'table1_order': order_label(seed_order(n)),
        'eval_split': args.eval_split,
        'epochs': args.epochs,
        'sequence_epochs': args.sequence_epochs,
        'seeds': args.seeds,
        'tune_seeds': args.tune_seeds,
        'tolerance': args.tolerance,
        'reproducibility': reproducibility,
    }
    (out / 'configuration.json').write_text(json.dumps(config, indent=2))
    if source == 'validation':
        (out / 'selected_configuration.json').write_text(json.dumps(config, indent=2))
    if args.phase == 'tune':
        return

    tasks, task_class_indices, semantic_class_names, _, _ = load_tasks(
        path, q, n, args.eval_split == 'test',
        semantic_head=semantic_active,
        task_classes_override=args.task_classes,
        expected_semantic_classes=args.expected_semantic_classes,
    )
    canonical = list(range(n))
    t1_order = seed_order(n)
    split = args.eval_split

    def run_for_mode(seed: int, order: list[int], epochs: int, mode_name: str = args.mode, verbose: bool = False):
        cfg = locked_cfg if mode_name.startswith('lrsa') else baseline_cfg
        return run_experiment(
            tasks, q, order, seed, epochs,
            rank=cfg['rank'] if mode_name.startswith('lrsa') else 1,
            mode=mode_name,
            split=split,
            verbose=verbose,
            release_floor=cfg['release_floor'] if mode_name in TRANSFER_MODES else 0.0,
            release_mode=(
                cfg['release_mode'] if mode_name == 'lrsa-transfer'
                else ('uniform' if mode_name == 'full-transfer' else 'none')
            ),
            fisher_beta=cfg['fisher_beta'],
            memory_per_class=cfg['memory_per_class'],
            replay_weight=cfg['replay_weight'],
            ewc_lambda=cfg['ewc_lambda'],
            c_reg=cfg['c_reg'],
            rho=cfg['rho'],
            lambda_budget=cfg['lambda_budget'],
            q_cap_weight=cfg['q_cap_weight'],
            c_cap_weight=cfg['c_cap_weight'],
            occupancy_reg=(args.occupancy_reg if mode_name.startswith('lrsa') else False),
            use_kd=args.use_kd,
            use_ewc=args.use_ewc,
            use_residual=args.use_residual,
            use_film=args.use_film,
            refine_old_heads=args.refine_old_heads,
            old_head_lr=cfg['old_head_lr'],
            hidden_dim=args.hidden_dim,
            quantum_budget=args.quantum_budget,
            task_class_indices=task_class_indices,
            num_semantic_classes=num_semantic_classes,
        )

    baseline = run_for_mode(24, canonical, args.epochs, verbose=True)
    save_run(baseline, out, 'canonical_seed24')

    seeds_res, sequences_res, detail = [], [], []
    for seed in args.seeds:
        if seed == 24 and t1_order == canonical:
            r = baseline
        else:
            r = run_for_mode(seed, t1_order, args.epochs)
        seeds_res.append((str(seed), r))
        save_run(r, out, f'table1_seed{seed}')
        detail.append({'Experiment': 'seed', 'ID': seed, **r['metrics']})
    write_table(seeds_res, 'Seed', 'TABLE 1: Different Seeds (UNSW-NB15) — ' + NAMES[args.mode], out / 'table1.csv')

    for seq in ORDERS:
        order = [i - 1 for i in seq]
        label = '-'.join(map(str, seq))
        r = run_for_mode(24, order, args.sequence_epochs)
        sequences_res.append((label, r))
        save_run(r, out, f'table2_{label}')
        detail.append({'Experiment': 'sequence', 'ID': label, **r['metrics']})
    write_table(sequences_res, 'Task Sequence', 'TABLE 2: Task Sequences (UNSW-NB15) — ' + NAMES[args.mode], out / 'table2.csv')
    pd.DataFrame(detail).to_csv(out / 'run_diagnostics.csv', index=False)

    capacity_runs = {args.mode: [r for _, r in seeds_res]}
    compare = [] if args.skip_reference else ['full', 'full-transfer']
    if args.ablate:
        compare = list(MODES)
    for cmp_mode in dict.fromkeys(compare):
        if cmp_mode in capacity_runs:
            continue
        capacity_runs[cmp_mode] = []
        for seed in args.seeds:
            r = run_for_mode(seed, t1_order, args.epochs, cmp_mode)
            save_run(r, out, f'comparison_{cmp_mode}_seed{seed}')
            capacity_runs[cmp_mode].append(r)

    records = [
        {'Mode': m_name, 'Seed': seed, **r['metrics']}
        for m_name, runs in capacity_runs.items() for seed, r in zip(args.seeds, runs)
    ]
    df = pd.DataFrame(records)
    df.to_csv(out / 'comparison_per_seed.csv', index=False)

    summary_cols = METRIC_NAMES + [
        'Forgetting', 'Final mask free mass', 'Final quantum free mass',
        'Final mask saturation', 'Mean occupied update L2', 'Mean reuse update ratio',
        'Registered parameters', 'Fixed basis bytes', 'Peak replay bytes',
        'Fisher state bytes', 'Total storage bytes',
    ]
    df.groupby('Mode')[summary_cols].agg(['mean', 'std']).to_csv(out / 'comparison_mean_sd.csv')

    storage_cols = [
        'Registered parameters', 'Registered param bytes', 'Fixed basis elements',
        'Fixed basis bytes', 'Other buffer bytes', 'Peak replay bytes',
        'Fisher state bytes', 'Total storage bytes',
    ]
    df.groupby('Mode')[storage_cols].mean().to_csv(out / 'storage_accounting.csv')

    stat_metrics = METRIC_NAMES + [
        'Forgetting', 'Final mask free mass', 'Final quantum free mass',
        'Final mask saturation', 'Mean occupied update L2',
    ]
    stat_frames = []
    for ref_mode in capacity_runs:
        if ref_mode == args.mode:
            continue
        st = compute_paired_statistics(df, proposed_label=args.mode, reference_label=ref_mode, metrics=stat_metrics)
        if not st.empty:
            stat_frames.append(st)
    if stat_frames:
        all_stats = pd.concat(stat_frames, ignore_index=True)
        all_stats.to_csv(out / 'paired_statistical_tests.csv', index=False)
        print('\nPAIRED STATISTICAL COMPARISONS\n' + all_stats[
            ['Proposed', 'Reference', 'Metric', 'Mean diff (Prop - Ref)',
             'CI95 low (t)', 'CI95 high (t)', 'Paired t p-value', 'Wilcoxon p-value', 'Wins', 'Losses']
        ].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    plots(
        baseline, q, n, rank, args.mode, out, args.show, capacity_runs,
        num_semantic_classes=num_semantic_classes, hidden_dim=args.hidden_dim,
    )

    if args.ablate_components:
        run_component_ablations(
            tasks, q, args.seeds, args.epochs, locked_cfg, split,
            args.hidden_dim, args.quantum_budget,
            task_class_indices, num_semantic_classes, out,
        )

    if args.run_budget_study:
        run_budget_sensitivity_study(
            tasks, q, args.seeds, args.epochs, locked_cfg, baseline_cfg, split,
            task_class_indices, num_semantic_classes, out, args.show,
        )

    print(f'Outputs: {out.resolve()}')


if __name__ == '__main__':
    main()