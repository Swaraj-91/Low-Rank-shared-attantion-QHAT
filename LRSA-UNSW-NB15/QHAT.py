import os
import math
import random
import argparse
import sys
import json
import hashlib
import time
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

# Optimize PyTorch CPU core usage for Quantum Simulations
torch.set_num_threads(os.cpu_count() or 1)

# ==========================================
# 1. HYPERPARAMETERS & SETUP
# ==========================================
# Quantum architecture — unchanged
NUM_QUBITS = 6
# The paper adds the quantum output directly to each attention-gated layer.
# Match the hidden width to the quantum readout width so this is dimensionally valid.
HIDDEN_DIM = NUM_QUBITS
FEATURE_DIM = 2 ** NUM_QUBITS
NUM_TASKS_EXPECTED = 10
NUM_CLASSES = 2

# Original training budget — unchanged
EPOCHS = 4
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 256

# Candidate optimized hyperparameters (E8 default; overridable via CLI)
LR = 0.005
S_MAX = 100.0
C_REG = 0.1

# Initialization scales (unchanged by default; overridable via CLI)
Q_INIT_STD = 1.0
EMB_INIT_STD = 0.01

# Recommended staged validation experiments (E1-E9)
TUNING_EXPERIMENTS = [
    ("E1", 0.01,  400.0, 0.5),
    ("E2", 0.01,  400.0, 0.25),
    ("E3", 0.01,  400.0, 0.1),
    ("E4", 0.01,  400.0, 0.05),
    ("E5", 0.01,  200.0, 0.1),
    ("E6", 0.01,  100.0, 0.1),
    ("E7", 0.01,   50.0, 0.1),
    ("E8", 0.005, 100.0, 0.1),
    ("E9", 0.001, 100.0, 0.1),
]

device = torch.device("cpu")
print(f"--- Using Device: {device} ---")


# ==========================================
# 2. DATA VALIDATION / LOADING
# ==========================================
def handle_zero_vectors(X: np.ndarray, split_name: str, task_id: int, feature_dim: int):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    zero_mask = (norms.flatten() == 0)
    if np.any(zero_mask):
        print(f" [Fix] Replaced {np.sum(zero_mask)} zero-vectors in Task {task_id} {split_name} with uniform states.")
        X[zero_mask] = 1.0 / np.sqrt(feature_dim)
    return X


def validate_amplitude_shape(X: np.ndarray, split_name: str, task_id: int, feature_dim: int):
    if X.ndim != 2:
        raise ValueError(f"Task {task_id} {split_name} must be 2D array, got {X.shape}.")
    if X.shape[1] != feature_dim:
        raise ValueError(f"Task {task_id} {split_name} needs exactly {feature_dim} features, got {X.shape[1]}.")


def load_preprocessed_quantum_tasks(
    npz_path="unsw_qcl_v2/unsw_qhat_tasks.npz",
    max_tasks=NUM_TASKS_EXPECTED,
    feature_dim=FEATURE_DIM
):
    print(f"Loading perfectly isolated quantum data from {npz_path}...")
    if not os.path.exists(npz_path):
        raise RuntimeError(f"Could not find {npz_path}. Please ensure the file is in the correct directory.")

    try:
        data = np.load(npz_path, allow_pickle=False)
    except Exception as e:
        raise RuntimeError(f"Failed to load .npz file. Error: {e}")

    processed_tasks_data = []

    for task_id in range(1, max_tasks + 1):
        prefix = None

        for k in data.files:
            if f"task_{task_id}_" in k and k.endswith("_X_train"):
                prefix = k.replace("_X_train", "")
                break

        if prefix is None:
            print(f"Warning: Task {task_id} not found in npz file.")
            continue

        X_train = np.asarray(data[f"{prefix}_X_train"], dtype=np.float32)
        y_train = np.asarray(data[f"{prefix}_y_train"], dtype=np.int64)
        X_test = np.asarray(data[f"{prefix}_X_test"], dtype=np.float32)
        y_test = np.asarray(data[f"{prefix}_y_test"], dtype=np.int64)

        assert np.all(np.isin(y_train, [0, 1])), f"Task {task_id} training labels contain invalid values."
        assert np.all(np.isin(y_test, [0, 1])), f"Task {task_id} testing labels contain invalid values."

        X_train = handle_zero_vectors(X_train, "X_train", task_id, feature_dim)
        X_test = handle_zero_vectors(X_test, "X_test", task_id, feature_dim)

        validate_amplitude_shape(X_train, "X_train", task_id, feature_dim)
        validate_amplitude_shape(X_test, "X_test", task_id, feature_dim)

        processed_tasks_data.append((
            (
                torch.tensor(X_train, dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.long)
            ),
            (
                torch.tensor(X_test, dtype=torch.float32),
                torch.tensor(y_test, dtype=torch.long)
            )
        ))

    if len(processed_tasks_data) == 0:
        raise RuntimeError("No valid tasks were loaded from the npz file.")

    print(f"Successfully loaded {len(processed_tasks_data)} binary tasks.")
    return processed_tasks_data


# ==========================================
# 3. TASK SEQUENCE VALIDATION / GENERATION
# ==========================================
def validate_task_sequence(task_sequence, num_tasks):
    seq = list(task_sequence)
    expected = list(range(num_tasks))

    if sorted(seq) != expected:
        raise ValueError(f"Task sequence must be a permutation of {expected}, but got {seq}")

    return seq


def build_sequence_list(num_tasks):
    if num_tasks != 10:
        raise ValueError("UNSW-NB15 sequences require 10 tasks.")

    sequences = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [1, 5, 3, 7, 2, 8, 4, 9, 6, 10],
        [1, 9, 8, 7, 6, 5, 4, 3, 2, 10],
        [1, 3, 6, 9, 2, 5, 8, 4, 7, 10],
        [1, 7, 4, 9, 5, 2, 6, 3, 8, 10],
    ]

    return [
        ([task_id - 1 for task_id in seq], "-".join(map(str, seq)))
        for seq in sequences
    ]


# ==========================================
# 4. QUANTUM CIRCUIT (UNCHANGED)
# ==========================================
dev = qml.device("default.qubit", wires=NUM_QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):

    qml.AmplitudeEmbedding(
        features=inputs,
        wires=range(NUM_QUBITS),
        normalize=True
    )

    # Layer 1: Rx
    for i in range(NUM_QUBITS):
        qml.RX(weights[i, 0], wires=i)

    # Layer 2: Rz
    for i in range(NUM_QUBITS):
        qml.RZ(weights[i, 1], wires=i)

    # Entanglement block repeated twice
    for _ in range(2):
        for i in range((NUM_QUBITS - 1) // 2):
            qml.CNOT(wires=[2 * i + 1, 2 * i + 2])

        for i in range(NUM_QUBITS // 2):
            qml.CNOT(wires=[2 * i, 2 * i + 1])

    # Layer 3: Rz
    for i in range(NUM_QUBITS):
        qml.RZ(weights[i, 2], wires=i)

    # Layer 4: Rx
    for i in range(NUM_QUBITS):
        qml.RX(weights[i, 3], wires=i)

    return [qml.expval(qml.PauliZ(i)) for i in range(NUM_QUBITS)]


# ==========================================
# 5. QHAT MODEL IMPLEMENTATION (UNCHANGED ARCHITECTURE)
# ==========================================
class QHATQuantumClassifier(nn.Module):

    def __init__(self, num_tasks, q_init_std=None, emb_init_std=None):
        super().__init__()

        self.num_tasks = num_tasks
        q_std = Q_INIT_STD if q_init_std is None else q_init_std
        e_std = EMB_INIT_STD if emb_init_std is None else emb_init_std

        # Shared Quantum Parameters
        self.q_weights = nn.Parameter(torch.randn(NUM_QUBITS, 4) * q_std)

        # Shared classical feed-forward network with two hidden layers.
        # HIDDEN_DIM == NUM_QUBITS lets each paper-style skip add q_out directly.
        self.fc1 = nn.Linear(NUM_QUBITS, HIDDEN_DIM)
        self.fc_hidden2 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.relu = nn.ReLU()

        # Task-specific classification heads
        self.fc2 = nn.ModuleList([
            nn.Linear(HIDDEN_DIM, NUM_CLASSES)
            for _ in range(num_tasks)
        ])

        # Task Embeddings for Attention Masks
        self.e_q = nn.Parameter(
            torch.randn(num_tasks, NUM_QUBITS, 4) * e_std
        )

        # Separate task attention embeddings for both classical hidden layers
        self.e_fc1 = nn.Parameter(
            torch.randn(num_tasks, HIDDEN_DIM) * e_std
        )

        self.e_fc2 = nn.Parameter(
            torch.randn(num_tasks, HIDDEN_DIM) * e_std
        )

    def forward(self, x, dataset_idx, s=None):
        if s is None:
            s = S_MAX

        if x.ndim == 1:
            x = x.unsqueeze(0)

        x_cpu = x.to(dtype=torch.float32, device="cpu")

        # Quantum hard attention
        a_q = torch.sigmoid(s * self.e_q[dataset_idx])
        active_q_weights = self.q_weights * a_q

        # Quantum circuit
        circuit_out = quantum_circuit(x_cpu, active_q_weights)

        if isinstance(circuit_out, (list, tuple)):
            q_out = (
                torch.stack(circuit_out, dim=1).float()
                if circuit_out[0].ndim == 1
                else torch.stack(circuit_out, dim=0).unsqueeze(0).float()
            )
        else:
            q_out = (
                circuit_out.float()
                if circuit_out.ndim == 2
                else circuit_out.unsqueeze(0).float()
            )

        q_out = q_out.to(x.device)

        # Classical task attention on the first hidden-layer outputs
        a_fc1 = torch.sigmoid(s * self.e_fc1[dataset_idx])
        hidden1 = self.relu(self.fc1(q_out)) * a_fc1

        # Paper-style skip: add the saved quantum output after the attention gate.
        hidden1 = hidden1 + q_out

        # Classical task attention on the second hidden-layer outputs
        a_fc2 = torch.sigmoid(s * self.e_fc2[dataset_idx])
        hidden2 = self.relu(self.fc_hidden2(hidden1)) * a_fc2

        # Repeat the same direct quantum-output skip at the second linear layer.
        hidden2 = hidden2 + q_out

        # Task-specific binary classification head
        out = self.fc2[dataset_idx](hidden2)

        return out


# ==========================================
# 6. QHAT SPECIFIC HELPERS
# ==========================================
def get_cumulative_attention(emb, previous_task_ids, s_max=None):
    if s_max is None:
        s_max = S_MAX

    # Task embeddings are indexed by dataset identity, not sequence position.
    # Therefore, collect the embeddings of the tasks actually trained before
    # the current task, including when the task sequence is shuffled.
    if len(previous_task_ids) == 0:
        return torch.zeros_like(emb[0])

    past_embs = emb[previous_task_ids]
    a_past = torch.sigmoid(s_max * past_embs)

    # Element-wise maximum attention accumulated from all previous tasks
    return torch.max(a_past, dim=0).values


def compute_capacity_loss(model, dataset_idx, previous_task_ids, s):

    # Current-task attention masks
    a_q_t = torch.sigmoid(s * model.e_q[dataset_idx])
    a_fc1_t = torch.sigmoid(s * model.e_fc1[dataset_idx])
    a_fc2_t = torch.sigmoid(s * model.e_fc2[dataset_idx])

    # Cumulative attention masks from previously learned tasks
    a_prev_q = get_cumulative_attention(
        model.e_q, previous_task_ids
    ).detach()

    a_prev_fc1 = get_cumulative_attention(
        model.e_fc1, previous_task_ids
    ).detach()

    a_prev_fc2 = get_cumulative_attention(
        model.e_fc2, previous_task_ids
    ).detach()

    # Penalize the current task for consuming capacity already used
    # by previous tasks, across the quantum and both classical layers.
    num = (
        (a_q_t * (1 - a_prev_q)).sum()
        + (a_fc1_t * (1 - a_prev_fc1)).sum()
        + (a_fc2_t * (1 - a_prev_fc2)).sum()
    )

    den = (
        (1 - a_prev_q).sum()
        + (1 - a_prev_fc1).sum()
        + (1 - a_prev_fc2).sum()
    )

    return (
        num / den
        if den.item() > 0
        else torch.tensor(0.0, device=device)
    )


# ==========================================
# 7. METRIC HELPERS (UNCHANGED)
# ==========================================
def safe_nanmean(values):

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    return float(arr.mean()) if arr.size > 0 else float("nan")


def evaluate_model_on_task(model, dataset_idx, tasks_data):

    (_, _), (X_eval, y_eval) = tasks_data[dataset_idx]

    if len(X_eval) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")

    model.eval()

    X_eval_cpu = X_eval.to(device)
    y_eval_cpu = y_eval.to(device)

    preds_list = []

    with torch.no_grad():

        for start in range(0, len(X_eval_cpu), EVAL_BATCH_SIZE):

            end = min(start + EVAL_BATCH_SIZE, len(X_eval_cpu))
            batch_X = X_eval_cpu[start:end]

            outputs = model(batch_X, dataset_idx)

            preds_list.append(torch.argmax(outputs, dim=1))

        preds = torch.cat(preds_list)

        acc = (preds == y_eval_cpu).float().mean().item()

        preds_np = preds.cpu().numpy()
        y_eval_np = y_eval_cpu.cpu().numpy()

        prec = precision_score(
            y_eval_np, preds_np,
            average="macro",
            zero_division=0
        )

        rec = recall_score(
            y_eval_np, preds_np,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_eval_np, preds_np,
            average="macro",
            zero_division=0
        )

    return acc, prec, rec, f1


# ==========================================
# 8. CORE TRAINING FUNCTION
# ==========================================
def run_qhat_experiment(
    seed,
    task_sequence,
    tasks_data,
    num_tasks,
    verbose=True,
    epochs=None
):
    if epochs is None:
        epochs = EPOCHS

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.use_deterministic_algorithms(True, warn_only=True)

    task_sequence = validate_task_sequence(task_sequence, num_tasks)

    model = QHATQuantumClassifier(num_tasks).to(device)
    criterion = nn.CrossEntropyLoss()

    R_matrix = np.full(
        (num_tasks, num_tasks), np.nan, dtype=np.float64
    )

    F1_matrix = np.full(
        (num_tasks, num_tasks), np.nan, dtype=np.float64
    )

    Prec_matrix = np.full(
        (num_tasks, num_tasks), np.nan, dtype=np.float64
    )

    Rec_matrix = np.full(
        (num_tasks, num_tasks), np.nan, dtype=np.float64
    )

    epoch_learning_curve = []

    if verbose:
        print(
            f"\n>>> Starting QHAT Run | Seed: {seed} "
            f"| Sequence: {task_sequence} | Epochs: {epochs} "
            f"| LR: {LR} | S_MAX: {S_MAX} | C_REG: {C_REG} <<<"
        )

    R_initial = np.full(num_tasks, np.nan, dtype=np.float64)

    model.eval()

    with torch.no_grad():

        for dataset_idx in range(num_tasks):

            acc, _, _, _ = evaluate_model_on_task(
                model, dataset_idx, tasks_data
            )

            R_initial[dataset_idx] = acc

    last_avg_acc = float("nan")
    last_bwt = float("nan")
    last_fwt = float("nan")

    last_avg_f1 = float("nan")
    last_avg_prec = float("nan")
    last_avg_rec = float("nan")

    for current_task_step, dataset_idx in enumerate(task_sequence):

        if verbose:
            print(
                f"\n--- Training Task Step "
                f"{current_task_step + 1}/{num_tasks} "
                f"(Dataset {dataset_idx}) ---"
            )

        (X_train, y_train), (X_test, y_test) = tasks_data[dataset_idx]

        if len(X_train) == 0:
            continue

        # Isolate classifier-head updates to ONLY the active task.
        # Shared quantum and feed-forward parameters remain trainable. The
        # paper-style direct skip paths add no separate trainable parameters.
        for i in range(num_tasks):

            model.fc2[i].weight.requires_grad = (i == dataset_idx)
            model.fc2[i].bias.requires_grad = (i == dataset_idx)

        # Re-initialize optimizer for each task
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR
        )

        num_batches_per_epoch = max(
            1, math.ceil(len(X_train) / BATCH_SIZE)
        )

        for epoch in range(epochs):

            model.train()

            perm = torch.randperm(len(X_train))

            X_train_shuffled = X_train[perm]
            y_train_shuffled = y_train[perm]

            for batch_idx, start in enumerate(
                range(0, len(X_train_shuffled), BATCH_SIZE)
            ):

                end = min(start + BATCH_SIZE, len(X_train_shuffled))

                batch_X = X_train_shuffled[start:end].to(device)
                batch_y = y_train_shuffled[start:end].to(device)

                # Equation 2: s scheduling (fixed multiplication operator)
                if num_batches_per_epoch <= 1:
                    s_val = S_MAX
                else:
                    s_val = (
                        (1.0 / S_MAX)
                        + (S_MAX - 1.0 / S_MAX)
                        * (batch_idx / (num_batches_per_epoch - 1))
                    )

                optimizer.zero_grad()

                outputs = model(batch_X, dataset_idx, s=s_val)

                loss = criterion(outputs, batch_y)

                # Capacity regularization based on current and cumulative
                # attention across the quantum circuit and both classical layers.
                previous_task_ids = task_sequence[:current_task_step]

                loss += C_REG * compute_capacity_loss(
                    model,
                    dataset_idx,
                    previous_task_ids,
                    s_val
                )

                loss.backward()

                # QHAT gradient masking using cumulative attention from
                # the tasks that were actually trained before this task.
                if previous_task_ids:

                    with torch.no_grad():

                        a_prev_q = get_cumulative_attention(
                            model.e_q, previous_task_ids
                        ).detach()

                        a_prev_fc1 = get_cumulative_attention(
                            model.e_fc1, previous_task_ids
                        ).detach()

                        a_prev_fc2 = get_cumulative_attention(
                            model.e_fc2, previous_task_ids
                        ).detach()

                        # Quantum parameter masking
                        if model.q_weights.grad is not None:
                            model.q_weights.grad *= (1 - a_prev_q)

                        # First classical layer:
                        # the preceding quantum-output layer has no
                        # classical node-attention mask, so its mask is ones.
                        if model.fc1.weight.grad is not None:

                            a_current = a_prev_fc1.view(-1, 1)

                            a_preceding = torch.ones(
                                1, NUM_QUBITS, device=device
                            )

                            mask_fc1 = 1.0 - torch.minimum(
                                a_current, a_preceding
                            )

                            model.fc1.weight.grad.data *= mask_fc1

                        if model.fc1.bias.grad is not None:
                            model.fc1.bias.grad *= (1 - a_prev_fc1)

                        # Second classical layer:
                        # mask each connection using attention at both
                        # its current and preceding hidden-layer nodes.
                        if model.fc_hidden2.weight.grad is not None:

                            a_current = a_prev_fc2.view(-1, 1)
                            a_preceding = a_prev_fc1.view(1, -1)

                            mask_fc_hidden2 = 1.0 - torch.minimum(
                                a_current, a_preceding
                            )

                            model.fc_hidden2.weight.grad.data *= mask_fc_hidden2

                        if model.fc_hidden2.bias.grad is not None:
                            model.fc_hidden2.bias.grad *= (1 - a_prev_fc2)

                # Ensure task embeddings for other tasks don't get updated
                with torch.no_grad():

                    if model.e_q.grad is not None:

                        mask = torch.zeros_like(model.e_q)
                        mask[dataset_idx] = 1.0

                        model.e_q.grad *= mask

                    if model.e_fc1.grad is not None:

                        mask = torch.zeros_like(model.e_fc1)
                        mask[dataset_idx] = 1.0

                        model.e_fc1.grad *= mask

                    if model.e_fc2.grad is not None:

                        mask = torch.zeros_like(model.e_fc2)
                        mask[dataset_idx] = 1.0

                        model.e_fc2.grad *= mask

                optimizer.step()

            model.eval()

            with torch.no_grad():

                acc, _, _, _ = evaluate_model_on_task(
                    model, dataset_idx, tasks_data
                )

                epoch_learning_curve.append(
                    (current_task_step + 1, epoch + 1, acc)
                )

        # Evaluate all tasks after current task training
        model.eval()

        with torch.no_grad():

            for eval_step in range(num_tasks):

                eval_dataset_idx = task_sequence[eval_step]

                acc, prec, rec, f1 = evaluate_model_on_task(
                    model, eval_dataset_idx, tasks_data
                )

                R_matrix[current_task_step, eval_dataset_idx] = acc
                F1_matrix[current_task_step, eval_dataset_idx] = f1
                Prec_matrix[current_task_step, eval_dataset_idx] = prec
                Rec_matrix[current_task_step, eval_dataset_idx] = rec

        seen_datasets = task_sequence[:current_task_step + 1]

        last_avg_acc = safe_nanmean([
            R_matrix[current_task_step, d] for d in seen_datasets
        ])

        last_avg_f1 = safe_nanmean([
            F1_matrix[current_task_step, d] for d in seen_datasets
        ])

        last_avg_prec = safe_nanmean([
            Prec_matrix[current_task_step, d] for d in seen_datasets
        ])

        last_avg_rec = safe_nanmean([
            Rec_matrix[current_task_step, d] for d in seen_datasets
        ])

        if current_task_step > 0:

            bwt_terms = [
                R_matrix[current_task_step, task_sequence[k]]
                - R_matrix[k, task_sequence[k]]
                for k in range(current_task_step)
                if np.isfinite(
                    R_matrix[current_task_step, task_sequence[k]]
                )
                and np.isfinite(
                    R_matrix[k, task_sequence[k]]
                )
            ]

            step_bwt = (
                safe_nanmean(bwt_terms) if bwt_terms else 0.0
            )

            fwt_terms = [
                R_matrix[k - 1, task_sequence[k]]
                - R_initial[task_sequence[k]]
                for k in range(1, current_task_step + 1)
                if np.isfinite(
                    R_matrix[k - 1, task_sequence[k]]
                )
                and np.isfinite(
                    R_initial[task_sequence[k]]
                )
            ]

            step_fwt = (
                safe_nanmean(fwt_terms) if fwt_terms else 0.0
            )

        else:
            step_bwt, step_fwt = 0.0, 0.0

        if verbose:

            print(
                f"End Step {current_task_step + 1} "
                f"| Acc: {last_avg_acc:.4f} "
                f"| F1: {last_avg_f1:.4f} "
                f"| Prec: {last_avg_prec:.4f} "
                f"| Rec: {last_avg_rec:.4f} "
                f"| BWT (rolling): {step_bwt:.4f} "
                f"| FWT (rolling): {step_fwt:.4f}"
            )

    final_bwt, final_fwt = 0.0, 0.0

    if num_tasks > 1:

        final_bwt_terms = [
            R_matrix[-1, task_sequence[k]]
            - R_matrix[k, task_sequence[k]]
            for k in range(num_tasks - 1)
            if np.isfinite(R_matrix[-1, task_sequence[k]])
            and np.isfinite(R_matrix[k, task_sequence[k]])
        ]

        final_bwt = (
            safe_nanmean(final_bwt_terms)
            if final_bwt_terms else 0.0
        )

        final_fwt_terms = [
            R_matrix[k - 1, task_sequence[k]]
            - R_initial[task_sequence[k]]
            for k in range(1, num_tasks)
            if np.isfinite(R_matrix[k - 1, task_sequence[k]])
            and np.isfinite(R_initial[task_sequence[k]])
        ]

        final_fwt = (
            safe_nanmean(final_fwt_terms)
            if final_fwt_terms else 0.0
        )

    return (
        last_avg_acc,
        final_bwt,
        final_fwt,
        last_avg_f1,
        last_avg_prec,
        last_avg_rec,
        R_matrix,
        R_initial,
        epoch_learning_curve
    )


# ==========================================
# 9. PARAMETER GROWTH GRAPH (QHAT V2 STYLE)
# ==========================================
def generate_parameter_growth_graph(num_tasks):
    """Count the actual trainable parameters of this QHAT architecture."""
    tasks = np.arange(1, num_tasks + 1)
    qhat_total_params = []

    for task_count in tasks:
        temp_model = QHATQuantumClassifier(num_tasks=int(task_count))
        total_params = sum(
            parameter.numel()
            for parameter in temp_model.parameters()
            if parameter.requires_grad
        )
        qhat_total_params.append(total_params)

    increase_previous = [0] + [
        qhat_total_params[i] - qhat_total_params[i - 1]
        for i in range(1, len(qhat_total_params))
    ]
    increase_one_task = [
        count - qhat_total_params[0] for count in qhat_total_params
    ]

    df_params = pd.DataFrame({
        'Number of Tasks': tasks,
        'Total Trainable Parameters': qhat_total_params,
        'Parameter Increase (Previous)': increase_previous,
        'Parameter Increase (One-Task)': increase_one_task
    })

    print("\n" + "=" * 75)
    print(" TABLE: QHAT PARAMETER GROWTH ANALYSIS ")
    print("=" * 75)
    print(df_params.to_string(index=False))
    print("=" * 75 + "\n")

    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        tasks,
        qhat_total_params,
        marker='o',
        color='b',
        linewidth=2.5,
        label='QHAT (Shared + Task-Specific)'
    )
    fixed_reference = np.full_like(tasks, qhat_total_params[0])
    ax.plot(
        tasks,
        fixed_reference,
        marker='s',
        color='gray',
        linestyle='--',
        linewidth=2,
        label='Fixed-architecture reference'
    )

    ax.set_title("Parameter Growth in QHAT Architecture", fontsize=14, pad=15)
    ax.set_xlabel("Number of Tasks", fontsize=12)
    ax.set_ylabel("Total Trainable Parameters", fontsize=12)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.set_xticks(tasks)
    ax.set_ylim(0, max(qhat_total_params) * 1.15)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9, edgecolor='#E0E0E0')

    for task_count, parameter_count in zip(tasks, qhat_total_params):
        ax.annotate(
            f"{parameter_count}",
            (task_count, parameter_count),
            textcoords="offset points",
            xytext=(0, 9),
            ha='center',
            fontsize=9,
            fontweight='bold'
        )

    for spine in ax.spines.values():
        spine.set_edgecolor('#B0B0B0')
        spine.set_linewidth(1.0)

    plt.tight_layout()
    plt.savefig('figures/qhat_parameter_growth.png', dpi=300, bbox_inches='tight')
    plt.close()

    return df_params


# ==========================================
# 10. QHAT MASKING-CAPACITY MODEL
# ==========================================
class QHATCapacityClassifier(nn.Module):
    """Additional variable-width capacity sweep.

    At hidden_dim == NUM_QUBITS, this uses the paper's direct quantum-output
    skips. Other widths use learned skip projections solely to make the
    supplementary width sweep dimensionally valid.
    """
    def __init__(self, num_tasks, hidden_dim=HIDDEN_DIM, q_init_std=None, emb_init_std=None):
        super().__init__()
        self.num_tasks = num_tasks
        self.hidden_dim = hidden_dim
        q_std = Q_INIT_STD if q_init_std is None else q_init_std
        e_std = EMB_INIT_STD if emb_init_std is None else emb_init_std

        self.q_weights = nn.Parameter(torch.randn(NUM_QUBITS, 4) * q_std)

        self.fc1 = nn.Linear(NUM_QUBITS, hidden_dim)
        self.fc_hidden2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()

        self.fc2 = nn.ModuleList([
            nn.Linear(hidden_dim, NUM_CLASSES)
            for _ in range(num_tasks)
        ])

        if hidden_dim == NUM_QUBITS:
            self.skip1 = nn.Identity()
            self.skip2 = nn.Identity()
        else:
            self.skip1 = nn.Linear(NUM_QUBITS, hidden_dim, bias=False)
            self.skip2 = nn.Linear(NUM_QUBITS, hidden_dim, bias=False)

        self.e_q = nn.Parameter(
            torch.randn(num_tasks, NUM_QUBITS, 4) * e_std
        )
        self.e_fc1 = nn.Parameter(
            torch.randn(num_tasks, hidden_dim) * e_std
        )
        self.e_fc2 = nn.Parameter(
            torch.randn(num_tasks, hidden_dim) * e_std
        )

    def forward(self, x, dataset_idx, s=None):
        if s is None:
            s = S_MAX

        if x.ndim == 1:
            x = x.unsqueeze(0)

        x_cpu = x.to(dtype=torch.float32, device="cpu")

        a_q = torch.sigmoid(s * self.e_q[dataset_idx])
        active_q_weights = self.q_weights * a_q
        circuit_out = quantum_circuit(x_cpu, active_q_weights)

        if isinstance(circuit_out, (list, tuple)):
            q_out = (
                torch.stack(circuit_out, dim=1).float()
                if circuit_out[0].ndim == 1
                else torch.stack(circuit_out, dim=0).unsqueeze(0).float()
            )
        else:
            q_out = (
                circuit_out.float()
                if circuit_out.ndim == 2
                else circuit_out.unsqueeze(0).float()
            )

        q_out = q_out.to(x.device)

        a_fc1 = torch.sigmoid(s * self.e_fc1[dataset_idx])
        hidden1 = self.relu(self.fc1(q_out)) * a_fc1
        hidden1 = hidden1 + self.skip1(q_out)

        a_fc2 = torch.sigmoid(s * self.e_fc2[dataset_idx])
        hidden2 = self.relu(self.fc_hidden2(hidden1)) * a_fc2
        hidden2 = hidden2 + self.skip2(q_out)

        return self.fc2[dataset_idx](hidden2)


def run_qhat_capacity_experiment(
    seed,
    task_sequence,
    tasks_data,
    num_tasks,
    hidden_dim,
    verbose=False,
    epochs=None
):
    """Train one variable-capacity model using the main QHAT training protocol."""
    if epochs is None:
        epochs = EPOCHS

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    task_sequence = validate_task_sequence(task_sequence, num_tasks)
    model = QHATCapacityClassifier(num_tasks, hidden_dim=hidden_dim).to(device)
    criterion = nn.CrossEntropyLoss()

    R_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    F1_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    Prec_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    Rec_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)

    R_initial = np.full(num_tasks, np.nan, dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for dataset_idx in range(num_tasks):
            acc, _, _, _ = evaluate_model_on_task(model, dataset_idx, tasks_data)
            R_initial[dataset_idx] = acc

    last_avg_acc = float('nan')
    last_avg_f1 = float('nan')
    last_avg_prec = float('nan')
    last_avg_rec = float('nan')

    for current_task_step, dataset_idx in enumerate(task_sequence):
        if verbose:
            print(
                f"\n--- Capacity Run: Task Step {current_task_step + 1}/{num_tasks} "
                f"(Dataset {dataset_idx + 1}, hidden_dim={hidden_dim}) ---"
            )

        (X_train, y_train), _ = tasks_data[dataset_idx]
        if len(X_train) == 0:
            continue

        # Update only the classifier head belonging to the current task.
        for task_id in range(num_tasks):
            model.fc2[task_id].weight.requires_grad = (task_id == dataset_idx)
            model.fc2[task_id].bias.requires_grad = (task_id == dataset_idx)

        optimizer = optim.Adam(
            filter(lambda parameter: parameter.requires_grad, model.parameters()),
            lr=LR
        )
        num_batches_per_epoch = max(1, math.ceil(len(X_train) / BATCH_SIZE))
        previous_task_ids = task_sequence[:current_task_step]

        for epoch in range(epochs):
            model.train()
            permutation = torch.randperm(len(X_train))
            X_train_shuffled = X_train[permutation]
            y_train_shuffled = y_train[permutation]

            for batch_idx, start in enumerate(
                range(0, len(X_train_shuffled), BATCH_SIZE)
            ):
                end = min(start + BATCH_SIZE, len(X_train_shuffled))
                batch_X = X_train_shuffled[start:end].to(device)
                batch_y = y_train_shuffled[start:end].to(device)

                if num_batches_per_epoch <= 1:
                    s_val = S_MAX
                else:
                    s_val = (
                        (1.0 / S_MAX)
                        + (S_MAX - 1.0 / S_MAX)
                        * (batch_idx / (num_batches_per_epoch - 1))
                    )

                optimizer.zero_grad()
                outputs = model(batch_X, dataset_idx, s=s_val)
                loss = criterion(outputs, batch_y)
                loss += C_REG * compute_capacity_loss(
                    model, dataset_idx, previous_task_ids, s_val
                )
                loss.backward()

                if previous_task_ids:
                    with torch.no_grad():
                        a_prev_q = get_cumulative_attention(
                            model.e_q, previous_task_ids
                        ).detach()
                        a_prev_fc1 = get_cumulative_attention(
                            model.e_fc1, previous_task_ids
                        ).detach()
                        a_prev_fc2 = get_cumulative_attention(
                            model.e_fc2, previous_task_ids
                        ).detach()

                        if model.q_weights.grad is not None:
                            model.q_weights.grad *= (1 - a_prev_q)

                        if model.fc1.weight.grad is not None:
                            current_attention = a_prev_fc1.view(-1, 1)
                            preceding_attention = torch.ones(
                                1, NUM_QUBITS, device=device
                            )
                            mask_fc1 = 1.0 - torch.minimum(
                                current_attention, preceding_attention
                            )
                            model.fc1.weight.grad.data *= mask_fc1

                        if model.fc1.bias.grad is not None:
                            model.fc1.bias.grad *= (1 - a_prev_fc1)

                        if model.fc_hidden2.weight.grad is not None:
                            current_attention = a_prev_fc2.view(-1, 1)
                            preceding_attention = a_prev_fc1.view(1, -1)
                            mask_fc_hidden2 = 1.0 - torch.minimum(
                                current_attention, preceding_attention
                            )
                            model.fc_hidden2.weight.grad.data *= mask_fc_hidden2

                        if model.fc_hidden2.bias.grad is not None:
                            model.fc_hidden2.bias.grad *= (1 - a_prev_fc2)

                # Keep embeddings for other task identities unchanged.
                with torch.no_grad():
                    if model.e_q.grad is not None:
                        embedding_mask = torch.zeros_like(model.e_q)
                        embedding_mask[dataset_idx] = 1.0
                        model.e_q.grad *= embedding_mask

                    if model.e_fc1.grad is not None:
                        embedding_mask = torch.zeros_like(model.e_fc1)
                        embedding_mask[dataset_idx] = 1.0
                        model.e_fc1.grad *= embedding_mask

                    if model.e_fc2.grad is not None:
                        embedding_mask = torch.zeros_like(model.e_fc2)
                        embedding_mask[dataset_idx] = 1.0
                        model.e_fc2.grad *= embedding_mask

                optimizer.step()

        # Evaluate every task after this learning stage, including unseen tasks.
        model.eval()
        with torch.no_grad():
            for eval_dataset_idx in task_sequence:
                acc, prec, rec, f1 = evaluate_model_on_task(
                    model, eval_dataset_idx, tasks_data
                )
                R_matrix[current_task_step, eval_dataset_idx] = acc
                F1_matrix[current_task_step, eval_dataset_idx] = f1
                Prec_matrix[current_task_step, eval_dataset_idx] = prec
                Rec_matrix[current_task_step, eval_dataset_idx] = rec

        seen_tasks = task_sequence[:current_task_step + 1]
        last_avg_acc = safe_nanmean([
            R_matrix[current_task_step, task_id] for task_id in seen_tasks
        ])
        last_avg_f1 = safe_nanmean([
            F1_matrix[current_task_step, task_id] for task_id in seen_tasks
        ])
        last_avg_prec = safe_nanmean([
            Prec_matrix[current_task_step, task_id] for task_id in seen_tasks
        ])
        last_avg_rec = safe_nanmean([
            Rec_matrix[current_task_step, task_id] for task_id in seen_tasks
        ])

        if verbose:
            print(
                f"End Step {current_task_step + 1} | Acc: {last_avg_acc:.4f} "
                f"| F1: {last_avg_f1:.4f} | Prec: {last_avg_prec:.4f} "
                f"| Rec: {last_avg_rec:.4f}"
            )

    final_bwt_terms = [
        R_matrix[-1, task_sequence[k]] - R_matrix[k, task_sequence[k]]
        for k in range(num_tasks - 1)
        if np.isfinite(R_matrix[-1, task_sequence[k]])
        and np.isfinite(R_matrix[k, task_sequence[k]])
    ]
    final_bwt = safe_nanmean(final_bwt_terms) if final_bwt_terms else 0.0

    final_fwt_terms = [
        R_matrix[k - 1, task_sequence[k]] - R_initial[task_sequence[k]]
        for k in range(1, num_tasks)
        if np.isfinite(R_matrix[k - 1, task_sequence[k]])
        and np.isfinite(R_initial[task_sequence[k]])
    ]
    final_fwt = safe_nanmean(final_fwt_terms) if final_fwt_terms else 0.0

    return (
        last_avg_acc,
        final_bwt,
        final_fwt,
        last_avg_f1,
        last_avg_prec,
        last_avg_rec,
        R_matrix
    )


def generate_masking_capacity_graph(
    tasks_data,
    num_tasks,
    task_sequence,
    seed_list,
    capacities=None,
    epochs=None
):
    """Run empirical hidden-dimension sweeps and plot mean seen-task accuracy."""
    if epochs is None:
        epochs = EPOCHS
    if capacities is None:
        capacities = [
            ("Small", 4),
            ("Baseline", HIDDEN_DIM),
            ("Large", 16),
            ("XL", 32)
        ]

    capacity_params = {}
    capacity_final_results = {}
    stage_wise_means = {}
    stage_wise_stds = {}

    print("\n" + "=" * 88)
    print(" EMPIRICAL QHAT MASKING-CAPACITY EXPERIMENT ")
    print("=" * 88)
    print(
        f"{'Capacity':<12} {'Hidden Dim':<12} {'Trainable Parameters':<22} "
        f"{'Final ACC':<12} {'Final F1':<12} {'Final BWT':<10}"
    )

    for capacity_name, hidden_dim in capacities:
        reference_model = QHATCapacityClassifier(
            num_tasks, hidden_dim=hidden_dim
        )
        capacity_params[capacity_name] = sum(
            parameter.numel()
            for parameter in reference_model.parameters()
            if parameter.requires_grad
        )

        seed_accuracies = []
        seed_f1s = []
        seed_bwts = []
        seed_stage_accuracies = []

        for seed in seed_list:
            acc, bwt, _, f1, _, _, R_matrix = run_qhat_capacity_experiment(
                seed=seed,
                task_sequence=task_sequence,
                tasks_data=tasks_data,
                num_tasks=num_tasks,
                hidden_dim=hidden_dim,
                verbose=False,
                epochs=epochs
            )

            seed_accuracies.append(acc)
            seed_f1s.append(f1)
            seed_bwts.append(bwt)

            stage_accuracies = []
            for stage in range(num_tasks):
                seen_tasks = task_sequence[:stage + 1]
                stage_accuracies.append(safe_nanmean([
                    R_matrix[stage, task_id] for task_id in seen_tasks
                ]))
            seed_stage_accuracies.append(stage_accuracies)

        mean_acc = safe_nanmean(seed_accuracies)
        mean_f1 = safe_nanmean(seed_f1s)
        mean_bwt = safe_nanmean(seed_bwts)
        stage_array = np.asarray(seed_stage_accuracies, dtype=np.float64)

        capacity_final_results[capacity_name] = {
            'accuracy': mean_acc,
            'f1': mean_f1,
            'bwt': mean_bwt
        }
        stage_wise_means[capacity_name] = np.nanmean(stage_array, axis=0)
        stage_wise_stds[capacity_name] = (
            np.nanstd(stage_array, axis=0, ddof=1)
            if len(seed_list) > 1
            else np.zeros(num_tasks, dtype=np.float64)
        )

        print(
            f"{capacity_name:<12} {hidden_dim:<12} "
            f"{capacity_params[capacity_name]:<22} "
            f"{mean_acc * 100:<11.2f}% {mean_f1 * 100:<11.2f}% "
            f"{mean_bwt:<10.4f}"
        )

    print("\nMean stage-wise accuracy (percentage):")
    stage_rows = []
    for capacity_name, hidden_dim in capacities:
        row = {
            'Capacity': capacity_name,
            'Hidden Dimension': hidden_dim,
            'Parameters': capacity_params[capacity_name]
        }
        for stage in range(num_tasks):
            row[f'Task Stage {stage + 1}'] = (
                stage_wise_means[capacity_name][stage] * 100
            )
        stage_rows.append(row)
    print(pd.DataFrame(stage_rows).to_string(index=False))

    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(10, 6))
    tasks_x = np.arange(1, num_tasks + 1)
    markers = ['o', 's', '^', 'D', 'v', 'P']
    colors = ['r', 'b', 'g', 'm', 'c', 'orange']

    for idx, (capacity_name, hidden_dim) in enumerate(capacities):
        mean_values = stage_wise_means[capacity_name] * 100
        std_values = stage_wise_stds[capacity_name] * 100
        parameter_count = capacity_params[capacity_name]

        ax.plot(
            tasks_x,
            mean_values,
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            linewidth=2.5,
            label=(
                f"{capacity_name} (hidden_dim={hidden_dim}, "
                f"{parameter_count:,} params)"
            )
        )
        ax.fill_between(
            tasks_x,
            mean_values - std_values,
            mean_values + std_values,
            color=colors[idx % len(colors)],
            alpha=0.12
        )

    ax.set_title(
        "Empirical Effect of QHAT Masking Capacity on Continual-Learning Performance\n"
        f"{len(seed_list)}-seed mean ± SD; sequence "
        f"{''.join(str(task_id + 1) for task_id in task_sequence)}; "
        f"{epochs} epochs/task",
        fontsize=13,
        pad=15
    )
    ax.set_xlabel("Number of Tasks Learned", fontsize=12)
    ax.set_ylabel("Average Accuracy on Seen Tasks (%)", fontsize=12)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.set_xticks(tasks_x)
    ax.set_xlim(0.8, num_tasks + 0.2)
    ax.set_ylim(0, 105)
    ax.legend(loc='lower left', fontsize=9, framealpha=0.9, edgecolor='#E0E0E0')

    for spine in ax.spines.values():
        spine.set_edgecolor('#B0B0B0')
        spine.set_linewidth(1.0)

    plt.tight_layout()
    plt.savefig(
        'figures/qhat_masking_capacity_empirical.png',
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()

    return capacity_params, capacity_final_results, stage_wise_means


# ======================================================================
# 11. ADDITIONAL RESEARCH DIAGNOSTICS & VALIDATION TUNING — UNSW-NB15
# ======================================================================
def run_qhat_diagnostic_experiment(
    seed,
    task_sequence,
    tasks_data,
    num_tasks,
    verbose=True,
    epochs=None,
    diagnostics=None,
    protection="gradient",
):
    if epochs is None:
        epochs = EPOCHS

    if protection not in ("gradient", "update"):
        raise ValueError("Unknown protection mode")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.use_deterministic_algorithms(True, warn_only=True)

    task_sequence = validate_task_sequence(task_sequence, num_tasks)

    model = QHATQuantumClassifier(num_tasks).to(device)
    criterion = nn.CrossEntropyLoss()

    R_matrix = np.full(
        (num_tasks, num_tasks), np.nan, dtype=np.float64
    )

    F1_matrix = np.full(
        (num_tasks, num_tasks), np.nan, dtype=np.float64
    )

    Prec_matrix = np.full(
        (num_tasks, num_tasks), np.nan, dtype=np.float64
    )

    Rec_matrix = np.full(
        (num_tasks, num_tasks), np.nan, dtype=np.float64
    )

    epoch_learning_curve = []

    if verbose:
        print(
            f"\n>>> Starting QHAT Run | Seed: {seed} "
            f"| Sequence: {task_sequence} | Epochs: {epochs} "
            f"| LR: {LR} | S_MAX: {S_MAX} | C_REG: {C_REG} <<<"
        )

    R_initial = np.full(num_tasks, np.nan, dtype=np.float64)

    model.eval()

    with torch.no_grad():

        for dataset_idx in range(num_tasks):

            acc, _, _, _ = evaluate_model_on_task(
                model, dataset_idx, tasks_data
            )

            R_initial[dataset_idx] = acc

    if diagnostics is not None:
        diagnostics.start_run(model, seed, task_sequence, epochs, protection)

    last_avg_acc = float("nan")
    last_bwt = float("nan")
    last_fwt = float("nan")

    last_avg_f1 = float("nan")
    last_avg_prec = float("nan")
    last_avg_rec = float("nan")

    for current_task_step, dataset_idx in enumerate(task_sequence):

        if verbose:
            print(
                f"\n--- Training Task Step "
                f"{current_task_step + 1}/{num_tasks} "
                f"(Dataset {dataset_idx}) ---"
            )

        (X_train, y_train), (X_test, y_test) = tasks_data[dataset_idx]

        if len(X_train) == 0:
            continue

        # Isolate classifier-head updates to ONLY the active task.
        # Shared quantum and feed-forward parameters remain trainable. The
        # paper-style direct skip paths add no separate trainable parameters.
        for i in range(num_tasks):

            model.fc2[i].weight.requires_grad = (i == dataset_idx)
            model.fc2[i].bias.requires_grad = (i == dataset_idx)

        # Re-initialize optimizer for each task
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR
        )

        num_batches_per_epoch = max(
            1, math.ceil(len(X_train) / BATCH_SIZE)
        )

        previous_task_ids = task_sequence[:current_task_step]
        pairs = protection_pairs(model, previous_task_ids)
        if diagnostics is not None:
            diagnostics.start_stage(model, current_task_step, dataset_idx, pairs)

        for epoch in range(epochs):

            model.train()

            perm = torch.randperm(len(X_train))

            X_train_shuffled = X_train[perm]
            y_train_shuffled = y_train[perm]

            for batch_idx, start in enumerate(
                range(0, len(X_train_shuffled), BATCH_SIZE)
            ):

                end = min(start + BATCH_SIZE, len(X_train_shuffled))

                batch_X = X_train_shuffled[start:end].to(device)
                batch_y = y_train_shuffled[start:end].to(device)

                # Equation 2: s scheduling (fixed multiplication operator)
                if num_batches_per_epoch <= 1:
                    s_val = S_MAX
                else:
                    s_val = (
                        (1.0 / S_MAX)
                        + (S_MAX - 1.0 / S_MAX)
                        * (batch_idx / (num_batches_per_epoch - 1))
                    )

                optimizer.zero_grad()

                outputs = model(batch_X, dataset_idx, s=s_val)

                loss = criterion(outputs, batch_y)

                # Capacity regularization based on current and cumulative
                # attention across the quantum circuit and both classical layers.
                previous_task_ids = task_sequence[:current_task_step]

                loss += C_REG * compute_capacity_loss(
                    model,
                    dataset_idx,
                    previous_task_ids,
                    s_val
                )

                loss.backward()

                # QHAT gradient masking using cumulative attention from
                # the tasks that were actually trained before this task.
                if previous_task_ids and protection == "gradient":

                    with torch.no_grad():

                        a_prev_q = get_cumulative_attention(
                            model.e_q, previous_task_ids
                        ).detach()

                        a_prev_fc1 = get_cumulative_attention(
                            model.e_fc1, previous_task_ids
                        ).detach()

                        a_prev_fc2 = get_cumulative_attention(
                            model.e_fc2, previous_task_ids
                        ).detach()

                        # Quantum parameter masking
                        if model.q_weights.grad is not None:
                            model.q_weights.grad *= (1 - a_prev_q)

                        # First classical layer:
                        # the preceding quantum-output layer has no
                        # classical node-attention mask, so its mask is ones.
                        if model.fc1.weight.grad is not None:

                            a_current = a_prev_fc1.view(-1, 1)

                            a_preceding = torch.ones(
                                1, NUM_QUBITS, device=device
                            )

                            mask_fc1 = 1.0 - torch.minimum(
                                a_current, a_preceding
                            )

                            model.fc1.weight.grad.data *= mask_fc1

                        if model.fc1.bias.grad is not None:
                            model.fc1.bias.grad *= (1 - a_prev_fc1)

                        # Second classical layer:
                        # mask each connection using attention at both
                        # its current and preceding hidden-layer nodes.
                        if model.fc_hidden2.weight.grad is not None:

                            a_current = a_prev_fc2.view(-1, 1)
                            a_preceding = a_prev_fc1.view(1, -1)

                            mask_fc_hidden2 = 1.0 - torch.minimum(
                                a_current, a_preceding
                            )

                            model.fc_hidden2.weight.grad.data *= mask_fc_hidden2

                        if model.fc_hidden2.bias.grad is not None:
                            model.fc_hidden2.bias.grad *= (1 - a_prev_fc2)

                # Ensure task embeddings for other tasks don't get updated
                with torch.no_grad():

                    if model.e_q.grad is not None:

                        mask = torch.zeros_like(model.e_q)
                        mask[dataset_idx] = 1.0

                        model.e_q.grad *= mask

                    if model.e_fc1.grad is not None:

                        mask = torch.zeros_like(model.e_fc1)
                        mask[dataset_idx] = 1.0

                        model.e_fc1.grad *= mask

                    if model.e_fc2.grad is not None:

                        mask = torch.zeros_like(model.e_fc2)
                        mask[dataset_idx] = 1.0

                        model.e_fc2.grad *= mask

                # Snapshot actual weights; no RNG or gradient changes for original QHAT.
                snapshots = ([(p, m, p.detach().clone()) for _, p, m in pairs]
                             if diagnostics is not None or protection == "update" else [])
                optimizer.step()
                if protection == "update":
                    with torch.no_grad():
                        for p, m, old in snapshots:
                            p.copy_(old + m * (p - old))
                if diagnostics is not None:
                    diagnostics.record_step(snapshots)

            model.eval()

            with torch.no_grad():

                acc, _, _, _ = evaluate_model_on_task(
                    model, dataset_idx, tasks_data
                )

                epoch_learning_curve.append(
                    (current_task_step + 1, epoch + 1, acc)
                )

        # Evaluate all tasks after current task training
        model.eval()

        with torch.no_grad():

            for eval_step in range(num_tasks):

                eval_dataset_idx = task_sequence[eval_step]

                acc, prec, rec, f1 = evaluate_model_on_task(
                    model, eval_dataset_idx, tasks_data
                )

                R_matrix[current_task_step, eval_dataset_idx] = acc
                F1_matrix[current_task_step, eval_dataset_idx] = f1
                Prec_matrix[current_task_step, eval_dataset_idx] = prec
                Rec_matrix[current_task_step, eval_dataset_idx] = rec

        seen_datasets = task_sequence[:current_task_step + 1]

        last_avg_acc = safe_nanmean([
            R_matrix[current_task_step, d] for d in seen_datasets
        ])

        last_avg_f1 = safe_nanmean([
            F1_matrix[current_task_step, d] for d in seen_datasets
        ])

        last_avg_prec = safe_nanmean([
            Prec_matrix[current_task_step, d] for d in seen_datasets
        ])

        last_avg_rec = safe_nanmean([
            Rec_matrix[current_task_step, d] for d in seen_datasets
        ])

        if current_task_step > 0:

            bwt_terms = [
                R_matrix[current_task_step, task_sequence[k]]
                - R_matrix[k, task_sequence[k]]
                for k in range(current_task_step)
                if np.isfinite(
                    R_matrix[current_task_step, task_sequence[k]]
                )
                and np.isfinite(
                    R_matrix[k, task_sequence[k]]
                )
            ]

            step_bwt = (
                safe_nanmean(bwt_terms) if bwt_terms else 0.0
            )

            fwt_terms = [
                R_matrix[k - 1, task_sequence[k]]
                - R_initial[task_sequence[k]]
                for k in range(1, current_task_step + 1)
                if np.isfinite(
                    R_matrix[k - 1, task_sequence[k]]
                )
                and np.isfinite(
                    R_initial[task_sequence[k]]
                )
            ]

            step_fwt = (
                safe_nanmean(fwt_terms) if fwt_terms else 0.0
            )

        else:
            step_bwt, step_fwt = 0.0, 0.0

        if diagnostics is not None:
            diagnostics.end_stage(model, task_sequence[:current_task_step + 1],
                                  last_avg_acc, last_avg_f1, last_avg_rec,
                                  step_bwt, step_fwt, R_matrix[current_task_step, dataset_idx])

        if verbose:

            print(
                f"End Step {current_task_step + 1} "
                f"| Acc: {last_avg_acc:.4f} "
                f"| F1: {last_avg_f1:.4f} "
                f"| Prec: {last_avg_prec:.4f} "
                f"| Rec: {last_avg_rec:.4f} "
                f"| BWT (rolling): {step_bwt:.4f} "
                f"| FWT (rolling): {step_fwt:.4f}"
            )

    final_bwt, final_fwt = 0.0, 0.0

    if num_tasks > 1:

        final_bwt_terms = [
            R_matrix[-1, task_sequence[k]]
            - R_matrix[k, task_sequence[k]]
            for k in range(num_tasks - 1)
            if np.isfinite(R_matrix[-1, task_sequence[k]])
            and np.isfinite(R_matrix[k, task_sequence[k]])
        ]

        final_bwt = (
            safe_nanmean(final_bwt_terms)
            if final_bwt_terms else 0.0
        )

        final_fwt_terms = [
            R_matrix[k - 1, task_sequence[k]]
            - R_initial[task_sequence[k]]
            for k in range(1, num_tasks)
            if np.isfinite(R_matrix[k - 1, task_sequence[k]])
            and np.isfinite(R_initial[task_sequence[k]])
        ]

        final_fwt = (
            safe_nanmean(final_fwt_terms)
            if final_fwt_terms else 0.0
        )

    if diagnostics is not None:
        diagnostics.matrices = {"accuracy": R_matrix.copy(), "macro_f1": F1_matrix.copy(),
                                "macro_precision": Prec_matrix.copy(), "macro_recall": Rec_matrix.copy()}
        diagnostics.initial = R_initial.copy()
    return (
        last_avg_acc,
        final_bwt,
        final_fwt,
        last_avg_f1,
        last_avg_prec,
        last_avg_rec,
        R_matrix,
        R_initial,
        epoch_learning_curve
    )


SEEDS = [11, 123, 66, 24, 0]
THRESHOLDS = (0.90, 0.95, 0.99)
PALETTE = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#56B4E9', '#E69F00']
MARKERS = ['o', 's', '^', 'D', 'v', 'P']
STYLES = ['-', '--', '-.', ':', '-', '--']
METRICS = ['Avg ACC', 'F1-Score', 'Precision', 'Recall', 'BWT', 'FWT']


def strict_load(path, split):
    """No replacement, renormalization or repartition of the prepared NPZ.
    Validate raw labels before casting. Amplitude normalization in QNode unchanged.
    This checks array integrity, not dataset provenance or cross-split leakage.
    """
    tasks = []
    with np.load(path, allow_pickle=False) as f:
        for t in range(1, NUM_TASKS_EXPECTED + 1):
            prefixes = [k[:-8] for k in f.files if k.startswith(f'task_{t}_') and k.endswith('_X_train')]
            if len(prefixes) != 1:
                raise ValueError(f'Task {t}: expected exactly one prefix, found {prefixes}')
            p = prefixes[0]
            parts = []
            for part in ('train', split):
                x = np.asarray(f[f'{p}_X_{part}'], dtype=np.float32)
                y = np.asarray(f[f'{p}_y_{part}'])
                if x.ndim != 2 or x.shape[1] != FEATURE_DIM or not len(x) or y.shape != (len(x),):
                    raise ValueError(f'{p}/{part}: invalid shapes')
                if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x.astype(np.float64), axis=1), 1., atol=1e-5, rtol=0):
                    raise ValueError(f'{p}/{part}: nonfinite or non-unit amplitudes')
                if not np.array_equal(np.unique(y), [0, 1]):
                    raise ValueError(f'{p}/{part}: both binary labels required')
                parts.append((torch.tensor(x), torch.tensor(y, dtype=torch.long)))
            tasks.append(tuple(parts))
    return tasks


@torch.no_grad()
def protection_pairs(model, seen):
    """Original QHAT protection map, including the original FC2 min rule.
    The update control differs only in where this map is applied.
    """
    aq = get_cumulative_attention(model.e_q, seen)
    a1 = get_cumulative_attention(model.e_fc1, seen)
    a2 = get_cumulative_attention(model.e_fc2, seen)
    return [('Quantum', model.q_weights, 1 - aq),
            ('FC1', model.fc1.weight, (1 - a1[:, None]).expand_as(model.fc1.weight)),
            ('FC1', model.fc1.bias, 1 - a1),
            ('FC2', model.fc_hidden2.weight, 1 - torch.minimum(a2[:, None], a1[None, :])),
            ('FC2', model.fc_hidden2.bias, 1 - a2)]


class ResearchDiagnostics:
    """Measure actual per-step changes, stage net changes and mask occupancy.
    No forward/backward evaluations, RNG draws or parameter mutation in logger.
    RMS is normalized per scalar weight, so differently sized groups are comparable.
    """
    def __init__(self, protocol):
        self.protocol = protocol
        self.mask_rows, self.update_rows, self.slot_rows, self.stage_rows = [], [], [], []

    def start_run(self, model, seed, order, epochs, protection):
        self.meta = {'Protocol': self.protocol, 'Mode': protection, 'Seed': seed,
                     'Order': '-'.join(str(t + 1) for t in order), 'Epochs': epochs}
        self.registered = sum(p.numel() for p in model.parameters())
        self.shared = sum(p.numel() for _, p, _ in protection_pairs(model, []))
        self.old_masks = {}

    @torch.no_grad()
    def start_stage(self, model, stage, task, pairs):
        self.stage = {**self.meta, 'Stage': stage + 1, 'Task': task + 1}
        self.pairs = pairs
        self.start = [p.detach().clone() for _, p, _ in pairs]
        self.steps = 0
        self.sum_sq = [torch.zeros_like(p, dtype=torch.float64) for _, p, _ in pairs]
        self.sum_abs = [torch.zeros_like(p, dtype=torch.float64) for _, p, _ in pairs]
        self.max_abs = [torch.zeros_like(p) for _, p, _ in pairs]
        self.eligible = sum(p.numel() for p in model.parameters() if p.requires_grad)

    @torch.no_grad()
    def record_step(self, snapshots):
        self.steps += 1
        for i, (p, m, old) in enumerate(snapshots):
            delta = (p.detach() - old).abs()
            self.sum_sq[i].add_(delta.double().square())
            self.sum_abs[i].add_(delta.double())
            self.max_abs[i] = torch.maximum(self.max_abs[i], delta)

    @torch.no_grad()
    def end_stage(self, model, seen, acc, f1, recall, bwt, fwt, current_acc):
        assert self.steps > 0
        now = [('Quantum', get_cumulative_attention(model.e_q, seen).flatten()),
               ('FC1', get_cumulative_attention(model.e_fc1, seen).flatten()),
               ('FC2', get_cumulative_attention(model.e_fc2, seen).flatten())]
        for group, a in now:
            for i, value in enumerate(a.tolist()):
                self.slot_rows.append({**self.stage, 'Group': group, 'Slot': i + 1, 'Attention': value})
        for group, a in now + [('All masks', torch.cat([a for _, a in now]))]:
            row = {**self.stage, 'Group': group, 'Mask slots': a.numel(),
                   'Remaining soft-mask mass': float((1 - a).mean())}
            for threshold in THRESHOLDS:
                row[f'Saturation >= {threshold:.2f}'] = float((a >= threshold).float().mean())
                row[f'Saturated count >= {threshold:.2f}'] = int((a >= threshold).sum())
            self.mask_rows.append(row)
        after_pairs = protection_pairs(model, seen)
        for group in ('Quantum', 'FC1', 'FC2', 'All shared'):
            ids = [i for i, (g, _, _) in enumerate(self.pairs) if g == group or group == 'All shared']
            cat = lambda xs: torch.cat([xs[i].reshape(-1) for i in ids])
            before_mask = cat([m for _, _, m in self.pairs])
            after_mask = cat([m for _, _, m in after_pairs])
            ss = cat(self.sum_sq)
            sa = cat(self.sum_abs)
            mx = cat(self.max_abs)
            net = cat([(p.detach() - v).double() for (_, p, _), v in zip(self.pairs, self.start)])
            # Coefficients are fixed across a stage because old embeddings are frozen.
            # A pre-stage coefficient of zero is exact protection, not merely saturation.
            for band, sel in [('All slots', torch.ones_like(before_mask, dtype=torch.bool)),
                              ('Exact zero', before_mask == 0),
                              ('Strongly protected', (before_mask > 0) & (before_mask <= .01)),
                              ('Partly protected', (before_mask > .01) & (before_mask < .99)),
                              ('Almost free', before_mask >= .99)]:
                count = int(sel.sum())
                rms = float((ss[sel].mean() / self.steps).sqrt()) if count else np.nan
                mean_abs = float(sa[sel].mean() / self.steps) if count else np.nan
                max_abs = float(mx[sel].max()) if count else np.nan
                net_l2 = float(net[sel].norm()) if count else np.nan
                self.update_rows.append({**self.stage, 'Group': group, 'Band': band,
                    'Slots': count, 'Steps': self.steps,
                    'Pre-stage nominal update mass': float(before_mask[sel].mean()) if count else np.nan,
                    'Post-stage nominal update mass': float(after_mask[sel].mean()) if count else np.nan,
                    'Actual step RMS': rms, 'Actual mean absolute step': mean_abs,
                    'Actual max absolute step': max_abs, 'Stage net L2': net_l2,
                    'Stage net RMS': float(net[sel].square().mean().sqrt()) if count else np.nan})
                if self.meta['Mode'] == 'update' and band == 'Exact zero' and count and max_abs != 0:
                    raise RuntimeError('Exact-zero update mask failed to freeze a shared weight')
        # Verify old mask stability rather than assuming it.
        drift = 0.
        for t in seen:
            a = torch.cat([torch.sigmoid(S_MAX * e[t]).flatten() for e in (model.e_q, model.e_fc1, model.e_fc2)])
            if t in self.old_masks:
                drift = max(drift, float((a - self.old_masks[t]).abs().max()))
            else:
                self.old_masks[t] = a.clone()
        self.stage_rows.append({**self.stage, 'Seen ACC': acc, 'Seen F1': f1,
                                'Seen BA': recall, 'BWT': bwt, 'FWT': fwt,
                                'Current task ACC': current_acc, 'Old mask drift': drift,
                                'Registered parameters (preallocated)': self.registered,
                                'Shared parameters': self.shared,
                                'Requires-grad tensor slots': self.eligible,
                                'Task-eligible slots before shared masking': self.shared + model.e_q[0].numel() + model.e_fc1[0].numel() + model.e_fc2[0].numel() + sum(p.numel() for p in model.fc2[0].parameters())})

    def save_matrices(self, out, stem, run):
        labels = [f'Task {i + 1}' for i in range(len(run[7]))]
        for name, mat in self.matrices.items():
            if name == 'accuracy':
                mat = np.vstack([self.initial, mat])
                idx = range(len(mat))
            else:
                idx = range(1, len(mat) + 1)
            pd.DataFrame(mat, index=idx, columns=labels).to_csv(out / f'{stem}_{name}_matrix.csv', index_label='Stage')
        pd.DataFrame(run[8], columns=['Stage', 'Epoch', 'Evaluation ACC']).to_csv(out / f'{stem}_epochs.csv', index=False)


def publication_style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 10,
                         'axes.titlesize': 10, 'legend.fontsize': 8, 'lines.linewidth': 1.6,
                         'lines.markersize': 4, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'figure.facecolor': 'white'})


def finish_plot(fig, out, name, show=False):
    fig.tight_layout()
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'{name}.{ext}', dpi=600 if ext == 'png' else 300, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def axes_style(ax, n=6, zero=True):
    ax.set_xticks(range(0 if zero else 1, n + 1))
    ax.set_xlabel('Number of tasks learned')
    ax.grid(axis='y', alpha=.18, linewidth=.6)
    ax.set_axisbelow(True)


def draw_series(ax, x, y, sd, index, label, factor=1.):
    x, y, sd = np.asarray(x), np.asarray(y) * factor, np.asarray(sd) * factor
    c = PALETTE[index % len(PALETTE)]
    ax.plot(x, y, color=c, marker=MARKERS[index % len(MARKERS)], linestyle=STYLES[index % len(STYLES)], label=label)
    if np.isfinite(sd).any():
        ax.fill_between(x, y - sd, y + sd, color=c, alpha=.12, linewidth=0)


def diagnostic_parameter_growth(num_tasks, out, show=False):
    # Counts refer to separately instantiated model sizes, not dynamic allocations.
    rows = []
    with torch.random.fork_rng(devices=[]):
        for t in range(1, num_tasks + 1):
            model = QHATQuantumClassifier(t)
            total = sum(p.numel() for p in model.parameters())
            shared = sum(p.numel() for _, p, _ in protection_pairs(model, []))
            q = model.q_weights.numel()
            attention = sum(e.numel() for e in (model.e_q, model.e_fc1, model.e_fc2))
            heads = sum(p.numel() for p in model.fc2.parameters())
            if total != shared + attention + heads:
                raise RuntimeError('Parameter count mismatch')
            rows.append({'Tasks': t, 'Total registered parameters': total, 'Shared parameters': shared,
                         'Shared quantum parameters': q, 'Task-specific parameters': attention + heads,
                         'Task-specific attention': attention, 'Task-specific heads': heads})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'qhat_parameter_growth.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    for i, col in enumerate(['Total registered parameters', 'Task-specific parameters', 'Shared parameters', 'Shared quantum parameters']):
        draw_series(ax, df.Tasks, df[col], np.zeros(len(df)), i, col)
    axes_style(ax, num_tasks, False)
    ax.set_ylabel('Registered scalar parameters')
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper left', frameon=False, ncol=2)
    ax.set_title('QHAT parameter scaling (+50 registered parameters/task)')
    finish_plot(fig, out, 'qhat_parameter_growth', show)
    print('\nPARAMETER SCALING (separate model sizes)\n' + df.to_string(index=False))
    return df


def metric_row(run):
    a, b, w, f, p, r = run[:6]
    return dict(zip(METRICS, [a, f, p, r, b, w]))


def table(rows, key, out, stem):
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {key: 'average', **df[METRICS].mean().to_dict()}
    df.to_csv(out / f'{stem}.csv', index=False)
    print('\n' + stem + '\n' + df.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    return df


def diagnostic_figures(loggers, out, show=False):
    mask = pd.DataFrame([r for d in loggers for r in d.mask_rows])
    upd = pd.DataFrame([r for d in loggers for r in d.update_rows])
    slots = pd.DataFrame([r for d in loggers for r in d.slot_rows])
    stages = pd.DataFrame([r for d in loggers for r in d.stage_rows])
    for name, df in [('mask_diagnostics', mask), ('update_diagnostics', upd), ('cumulative_masks', slots), ('stage_diagnostics', stages)]:
        df.to_csv(out / f'qhat_{name}.csv', index=False)
    # Canonical paired seeds only; exclude canonical single run and shuffled tables.
    a = mask[mask.Protocol == 'canonical-paired']
    b = upd[upd.Protocol == 'canonical-paired']
    c = stages[stages.Protocol == 'canonical-paired']
    if a.empty:
        return
    group_keys = ['Mode', 'Stage', 'Group']
    a.groupby(group_keys)[['Remaining soft-mask mass', *[f'Saturation >= {t:.2f}' for t in THRESHOLDS]]].agg(['mean', 'std', 'count']).to_csv(out / 'qhat_mask_summary.csv')
    b.groupby(group_keys + ['Band'])[['Pre-stage nominal update mass', 'Post-stage nominal update mass', 'Actual step RMS', 'Stage net RMS', 'Slots']].agg(['mean', 'std', 'count']).to_csv(out / 'qhat_update_summary.csv')
    c.groupby(['Mode', 'Stage'])[['Seen ACC', 'Seen F1', 'Seen BA', 'Current task ACC', 'BWT', 'FWT']].agg(['mean', 'std', 'count']).to_csv(out / 'qhat_capacity_summary.csv')
    orig = b[(b.Mode == 'gradient') & (b.Band == 'All slots')]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for i, g in enumerate(['Quantum', 'FC1', 'FC2', 'All shared']):
        z = orig[orig.Group == g].groupby('Stage')['Post-stage nominal update mass'].agg(['mean', 'std'])
        draw_series(ax, z.index, z['mean'], z['std'], i, g, 100)
    axes_style(ax, NUM_TASKS_EXPECTED, False)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Remaining nominal update mass (%)')
    ax.legend(frameon=False, ncol=2)
    ax.set_title('QHAT nominal protection after each task (mean ± SD)')
    finish_plot(fig, out, 'qhat_update_flexibility', show)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, col, label in zip(axes, ['Actual step RMS', 'Stage net RMS'], ['Actual step RMS (per scalar)', 'Stage net displacement RMS']):
        for i, g in enumerate(['Quantum', 'FC1', 'FC2', 'All shared']):
            z = orig[orig.Group == g].groupby('Stage')[col].agg(['mean', 'std'])
            draw_series(ax, z.index, z['mean'], z['std'], i, g)
        axes_style(ax, NUM_TASKS_EXPECTED, False)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    finish_plot(fig, out, 'qhat_actual_parameter_updates', show)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.2), sharey=True)
    for ax, t in zip(axes, THRESHOLDS):
        for i, g in enumerate(['Quantum', 'FC1', 'FC2', 'All masks']):
            z = a[(a.Mode == 'gradient') & (a.Group == g)].groupby('Stage')[f'Saturation >= {t:.2f}'].agg(['mean', 'std'])
            draw_series(ax, z.index, z['mean'], z['std'], i, g, 100)
        axes_style(ax, NUM_TASKS_EXPECTED, False)
        ax.set_xlabel('Tasks learned')
        ax.set_ylim(0, 100)
        ax.set_title(f'Attention ≥ {t:.2f}')
    axes[0].set_ylabel('Saturated mask slots (%)')
    axes[-1].legend(frameon=False, loc='best')
    finish_plot(fig, out, 'qhat_mask_saturation', show)
    # Average cumulative masks over seeds, not a synthetic representative run.
    hs = slots[(slots.Protocol == 'canonical-paired') & (slots.Mode == 'gradient')]
    mats = [hs[hs.Group == g].pivot_table(index='Stage', columns='Slot', values='Attention', aggfunc='mean').to_numpy() for g in ['Quantum', 'FC1', 'FC2']]
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    im = ax.imshow(np.concatenate(mats, axis=1), aspect='auto', vmin=0, vmax=1, cmap='viridis', interpolation='nearest')
    ax.axvline(23.5, color='white', lw=1)
    ax.axvline(29.5, color='white', lw=1)
    ax.set_xticks([11.5, 26.5, 32.5], ['Quantum (24)', 'FC1 (6)', 'FC2 (6)'])
    ax.set_yticks(range(NUM_TASKS_EXPECTED), range(1, NUM_TASKS_EXPECTED + 1))
    ax.set_ylabel('Tasks learned')
    ax.set_title('Mean cumulative attention (canonical order)')
    fig.colorbar(im, ax=ax, label='Attention', fraction=.035, pad=.03)
    finish_plot(fig, out, 'qhat_mask_heatmap', show)
    # Direct test of the Adam issue: realized updates in mask bands, and matched update-only control.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for i, mode in enumerate(c.Mode.unique()):
        name = 'Gradient-gated QHAT' if mode == 'gradient' else 'Update-gated QHAT'
        z = c[c.Mode == mode].groupby('Stage')['Seen ACC'].agg(['mean', 'std'])
        draw_series(axes[0], z.index, z['mean'], z['std'], i, name, 100)
        z = b[(b.Mode == mode) & (b.Group == 'Quantum') & (b.Band == 'Strongly protected')].groupby('Stage')['Actual step RMS'].agg(['mean', 'std'])
        draw_series(axes[1], z.index, z['mean'], z['std'], i, name)
    for ax in axes:
        axes_style(ax, NUM_TASKS_EXPECTED, False)
        ax.legend(frameon=False)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel('Seen-task accuracy (%)')
    axes[1].set_ylim(bottom=0)
    axes[1].set_ylabel('Quantum update RMS (0 < mask ≤ .01)')
    finish_plot(fig, out, 'qhat_protection_control', show)


def width_sweep(tasks, n, seeds, epochs, out, show):
    rows = []
    stages = []
    for width in [4, HIDDEN_DIM, 16, 32]:
        # Count without instantiating models, no extra RNG use.
        shared = NUM_QUBITS * 4 + (NUM_QUBITS + 1) * width + (width * width + width) + (0 if width == NUM_QUBITS else 2 * NUM_QUBITS * width)
        count = shared + n * (NUM_QUBITS * 4 + 2 * width + NUM_CLASSES * (width + 1))
        for seed in seeds:
            run = run_qhat_capacity_experiment(seed, list(range(n)), tasks, n, width, False, epochs)
            rows.append({'Hidden width': width, 'Mask positions': NUM_QUBITS * 4 + 2 * width, 'Registered parameters': count, 'Seed': seed, **metric_row(run)})
            for i in range(n):
                stages.append({'Hidden width': width, 'Seed': seed, 'Stage': i + 1, 'Seen ACC': float(run[6][i, :i + 1].mean())})
    df = pd.DataFrame(rows)
    ss = pd.DataFrame(stages)
    df.to_csv(out / 'qhat_width_per_seed.csv', index=False)
    ss.to_csv(out / 'qhat_width_stage_per_seed.csv', index=False)
    summary = df.groupby(['Hidden width', 'Mask positions', 'Registered parameters'])[METRICS].agg(['mean', 'std'])
    summary.to_csv(out / 'qhat_width_summary.csv')
    print('\nHIDDEN-WIDTH SENSITIVITY\n' + summary.to_string())
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    for i, w in enumerate([4, HIDDEN_DIM, 16, 32]):
        z = ss[ss['Hidden width'] == w].groupby('Stage')['Seen ACC'].agg(['mean', 'std'])
        draw_series(ax, z.index, z['mean'], z['std'], i, f'H={w}', 100)
    axes_style(ax, n, False)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Seen-task accuracy (%)')
    ax.set_title('QHAT hidden-width and attention-size sensitivity')
    ax.legend(frameon=False, ncol=2)
    finish_plot(fig, out, 'qhat_masking_capacity_empirical', show)
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    for i, w in enumerate([4, HIDDEN_DIM, 16, 32]):
        z = ss[ss['Hidden width'] == w].groupby('Stage')['Seen ACC'].agg(['mean', 'std'])
        draw_series(ax, z.index, z['mean'], z['std'], i, f'H={w}', 100)
    axes_style(ax, n, False)
    ax.set_ylabel('Seen-task accuracy (%)')
    ax.set_title('Hidden-width sensitivity (expanded vertical scale)')
    ax.legend(frameon=False, ncol=2)
    finish_plot(fig, out, 'qhat_width_zoom', show)


def normal_diagnostic_main(args, tasks, out):
    n = len(tasks)
    publication_style()
    config = experiment_config(args, out, args.eval_split)
    config.update({"canonical_order": order_label(list(range(n))), "table1_order": order_label(list(range(n))), "mode_control": "update-only gating; original FC2 protection map unchanged"})
    (out / "configuration.json").write_text(json.dumps(config, indent=2))
    loggers = []
    cache = {}
    run_rows = []

    def execute(seed, order, epochs, protocol, stem, mode='gradient', verbose=False):
        d = ResearchDiagnostics(protocol)
        start = time.perf_counter()
        r = run_qhat_diagnostic_experiment(seed, order, tasks, n, verbose, epochs, d, mode)
        d.save_matrices(out, stem, r)
        loggers.append(d)
        run_rows.append({**d.meta, **metric_row(r), 'Run seconds (training + evaluation + diagnostics)': time.perf_counter() - start})
        return r

    canonical = list(range(n))
    shifted = list(range(n))
    canonical_runs = []
    for seed in args.seeds:
        r = execute(seed, canonical, args.epochs, 'canonical-paired', f'canonical_seed{seed}', verbose=(seed == 24))
        canonical_runs.append(r)
        cache[seed] = r
    r = cache[24] if 24 in cache else execute(24, canonical, args.epochs, 'canonical-single', 'canonical_seed24', verbose=True)
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    for i in range(n):
        draw_series(ax, range(n + 1), np.r_[r[7][i], r[6][:, i]], np.zeros(n + 1), i, f'Task {i + 1}', 100)
    axes_style(ax, n)
    ax.set_ylabel('Task accuracy (%)')
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=3)
    ax.set_title('QHAT task-wise accuracy (seed 24, canonical order)')
    finish_plot(fig, out, 'qhat_learning_curve', args.show)
    rows = []
    for seed in args.seeds:
        r = execute(seed, shifted, args.epochs, 'table1', f'table1_seed{seed}')
        rows.append({'Seed': str(seed), **metric_row(r)})
    table(rows, 'Seed', out, 'table1')
    rows = []
    for seq, name in build_sequence_list(n):
        r = execute(24, seq, args.sequence_epochs, 'table2', f'table2_{name}')
        rows.append({'Task Sequence': name, **metric_row(r)})
    table(rows, 'Task Sequence', out, 'table2')
    if not args.skip_update_control:
        for seed in args.seeds:
            execute(seed, canonical, args.epochs, 'canonical-paired', f'update_canonical_seed{seed}', mode='update')
    pd.DataFrame(run_rows).to_csv(out / 'qhat_run_metrics.csv', index=False)
    diagnostic_parameter_growth(n, out, args.show)
    diagnostic_figures(loggers, out, args.show)
    if not args.skip_width_sweep:
        width_sweep(tasks, n, args.seeds, args.epochs, out, args.show)
    graph_parameter_count_vs_mask_positions(out, args.show)
    print(f'\nAll outputs: {out.resolve()}')


def run_tuning_sweep(args, tasks, out):
    """Run staged validation hyperparameter experiments (E1-E9) cleanly.

    Monitors accuracy, F1, Precision, Recall, BWT, FWT, and remaining mask
    capacity together while keeping architecture and parameter count (608) fixed.
    """
    global LR, S_MAX, C_REG
    orig_lr, orig_s_max, orig_c_reg = LR, S_MAX, C_REG

    n = len(tasks)
    canonical = list(range(n))
    sequences = build_sequence_list(n)

    selected = [
        exp for exp in TUNING_EXPERIMENTS
        if args.tuning_experiments is None or exp[0] in args.tuning_experiments
    ]
    if not selected:
        raise ValueError("No valid experiment IDs matched --tuning-experiments.")

    summary_rows = []
    try:
        for exp_id, lr_val, s_max_val, c_reg_val in selected:
            LR, S_MAX, C_REG = lr_val, s_max_val, c_reg_val
            exp_out = out / exp_id
            exp_out.mkdir(parents=True, exist_ok=True)

            cfg = experiment_config(args, exp_out, args.eval_split)
            cfg["experiment_id"] = exp_id
            (exp_out / "configuration.json").write_text(json.dumps(cfg, indent=2))

            print(
                f"\n{'=' * 78}\n"
                f" TUNING {exp_id} | Split={args.eval_split} | LR={LR} | "
                f"S_MAX={S_MAX} | C_REG={C_REG} | Q_INIT_STD={Q_INIT_STD} | "
                f"EMB_INIT_STD={EMB_INIT_STD}\n"
                f"{'=' * 78}",
                flush=True
            )

            t0 = time.perf_counter()
            t1_rows = []
            final_rem_mass = []
            final_sat_99 = []

            for seed in args.seeds:
                diag = ResearchDiagnostics('tuning-table1')
                r = run_qhat_diagnostic_experiment(
                    seed, canonical, tasks, n,
                    verbose=False, epochs=args.epochs, diagnostics=diag, protection='gradient'
                )
                t1_rows.append({'Seed': str(seed), **metric_row(r)})
                final_mask = [
                    row for row in diag.mask_rows
                    if row['Group'] == 'All masks' and row['Stage'] == n
                ]
                if final_mask:
                    final_rem_mass.append(final_mask[-1]['Remaining soft-mask mass'])
                    final_sat_99.append(final_mask[-1]['Saturation >= 0.99'])

            t1_df = table(t1_rows, 'Seed', exp_out, f'{exp_id}_table1')
            t1_avg = t1_df.iloc[-1]

            t2_rows = []
            for seq, seq_name in sequences:
                r = run_qhat_diagnostic_experiment(
                    24, seq, tasks, n,
                    verbose=False, epochs=args.sequence_epochs, diagnostics=None, protection='gradient'
                )
                t2_rows.append({'Task Sequence': seq_name, **metric_row(r)})

            t2_df = table(t2_rows, 'Task Sequence', exp_out, f'{exp_id}_table2')
            t2_avg = t2_df.iloc[-1]

            summary_rows.append({
                'Experiment': exp_id,
                'LR': lr_val,
                'S_MAX': s_max_val,
                'C_REG': c_reg_val,
                'Q_INIT_STD': Q_INIT_STD,
                'EMB_INIT_STD': EMB_INIT_STD,
                'Epochs_T1': args.epochs,
                'Epochs_T2': args.sequence_epochs,
                'T1 Avg ACC': float(t1_avg['Avg ACC']),
                'T1 F1-Score': float(t1_avg['F1-Score']),
                'T1 Precision': float(t1_avg['Precision']),
                'T1 Recall': float(t1_avg['Recall']),
                'T1 BWT': float(t1_avg['BWT']),
                'T1 FWT': float(t1_avg['FWT']),
                'T1 Remaining Mask Mass': safe_nanmean(final_rem_mass),
                'T1 Saturation >= 0.99': safe_nanmean(final_sat_99),
                'T2 Avg ACC': float(t2_avg['Avg ACC']),
                'T2 F1-Score': float(t2_avg['F1-Score']),
                'T2 BWT': float(t2_avg['BWT']),
                'T2 FWT': float(t2_avg['FWT']),
                'Elapsed Seconds': time.perf_counter() - t0,
            })

            summary_df = pd.DataFrame(summary_rows)
            summary_df.to_csv(out / 'tuning_summary.csv', index=False)
    finally:
        LR, S_MAX, C_REG = orig_lr, orig_s_max, orig_c_reg

    ranked = pd.DataFrame(summary_rows).sort_values(
        by=['T1 Avg ACC', 'T1 BWT'], ascending=[False, False]
    )
    ranked.to_csv(out / 'tuning_summary_ranked.csv', index=False)
    print("\n" + "=" * 95)
    print(f" STAGED TUNING SUMMARY ({args.eval_split} split, ranked by T1 Avg ACC)")
    print("=" * 95)
    print(ranked.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("=" * 95)
    print(f"Saved tuning summaries to: {out.resolve()}")


STUDY_BUDGETS = (6, 12, 18, 24)
STUDY_LOCKS = (0, 6, 12, 18, 24)


def study_slot_order(seed):
    """Nested, seed-paired selection: each group of six spans all wires.
    Dedicated RNG leaves original parameter and training RNG unchanged.
    """
    gen = torch.Generator().manual_seed(int(seed) + 700001)
    per_wire = torch.stack([torch.randperm(4, generator=gen) for _ in range(NUM_QUBITS)])
    return (4 * torch.arange(NUM_QUBITS)[:, None] + per_wire).T.flatten()


class QHATBudgetStudy(QHATQuantumClassifier):
    """Same six-qubit circuit and head. Only selected quantum angles and
    corresponding task mask entries can learn. Other effective angles are
    fixed at half their common initial shared angle, for every task.
    Tensors remain preallocated at the original size; report eligible slots,
    NOT a reduced registered parameter count or physical circuit depth.
    """
    def __init__(self, num_tasks, budget, slot_order):
        super().__init__(num_tasks)
        allowed = torch.zeros(NUM_QUBITS * 4, dtype=torch.bool)
        allowed[slot_order[:budget]] = True
        self.register_buffer('allowed', allowed.reshape(NUM_QUBITS, 4))
        self.register_buffer('fixed_angles', self.q_weights.detach().clone() * .5)

    def effective_angles(self, task, s=None):
        if s is None:
            s = S_MAX
        return torch.where(self.allowed, self.q_weights * torch.sigmoid(s * self.e_q[task]), self.fixed_angles)

    def forward(self, x, dataset_idx, s=None):
        if s is None:
            s = S_MAX
        if x.ndim == 1:
            x = x.unsqueeze(0)
        out = quantum_circuit(x.to(dtype=torch.float32, device='cpu'), self.effective_angles(dataset_idx, s))
        if isinstance(out, (list, tuple)):
            z = (torch.stack(out, dim=1).float() if out[0].ndim == 1
                 else torch.stack(out, dim=0).unsqueeze(0).float())
        else:
            z = out.float() if out.ndim == 2 else out.unsqueeze(0).float()
        z = z.to(x.device)
        h1 = self.relu(self.fc1(z)) * torch.sigmoid(s * self.e_fc1[dataset_idx]) + z
        h2 = self.relu(self.fc_hidden2(h1)) * torch.sigmoid(s * self.e_fc2[dataset_idx]) + z
        return self.fc2[dataset_idx](h2)


def study_capacity_loss(model, task, seen, s):
    """Original capacity penalty, excluding unavailable quantum mask slots."""
    if bool(model.allowed.all()):
        return compute_capacity_loss(model, task, seen, s)
    a = [torch.sigmoid(s * model.e_q[task])[model.allowed],
         torch.sigmoid(s * model.e_fc1[task]), torch.sigmoid(s * model.e_fc2[task])]
    prev = [get_cumulative_attention(model.e_q, seen)[model.allowed].detach(),
            get_cumulative_attention(model.e_fc1, seen).detach(),
            get_cumulative_attention(model.e_fc2, seen).detach()]
    free = [1 - p for p in prev]
    den = sum(f.sum() for f in free)
    return sum((v * f).sum() for v, f in zip(a, free)) / den if den.item() > 0 else a[0].sum() * 0


@torch.no_grad()
def study_update_pairs(model, seen, mode, imposed):
    """Use the original protection map, applied to actual Adam updates.
    'ungated' removes cumulative shared-update gating, NOT forward attention.
    Stress sets selected quantum protection coefficients to zero after task 1;
    it does not overwrite learned forward masks, embeddings or old predictions.
    """
    pairs = []
    for group, p, m in protection_pairs(model, seen):
        m = torch.ones_like(p) if mode == 'ungated' else m.clone()
        if group == 'Quantum':
            m = m * model.allowed
            if seen:
                m = m.masked_fill(imposed, 0.)
        pairs.append((group, p, m))
    return pairs


def run_quantum_capacity_study(tasks, seed, order, epochs, budget=24, mode='update', locks=0):
    if budget not in STUDY_BUDGETS or mode not in ('update', 'ungated') or locks not in STUDY_LOCKS:
        raise ValueError('Invalid study configuration')
    if locks and (budget != 24 or mode != 'update'):
        raise ValueError('Stress intervention requires full budget and update gating')
    n = len(tasks)
    order = validate_task_sequence(order, n)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    slots = study_slot_order(seed)
    model = QHATBudgetStudy(n, budget, slots).to(device)
    imposed = torch.zeros(24, dtype=torch.bool)
    imposed[slots[:locks]] = True
    imposed = imposed.reshape(NUM_QUBITS, 4)
    initial = np.array([evaluate_model_on_task(model, t, tasks)[0] for t in range(n)])
    matrix = np.empty((n, n, 4))
    rows = []
    masks = []
    base_meta = {'Seed': seed, 'Order': '-'.join(str(t + 1) for t in order), 'Epochs': epochs,
                 'Quantum budget': budget, 'Protection': mode, 'Imposed locks': locks,
                 'Registered parameters': sum(p.numel() for p in model.parameters()),
                 'Task-eligible scalar slots before protection': 84 + budget + 12 + budget + 14}
    loss_fn = nn.CrossEntropyLoss()
    for stage, t in enumerate(order):
        seen = order[:stage]
        x, y = tasks[t][0]
        for i, head in enumerate(model.fc2):
            head.requires_grad_(i == t)
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
        pairs = study_update_pairs(model, seen, mode, imposed)
        qmask = pairs[0][2]
        allowed = model.allowed
        oldq = model.q_weights.detach().clone()
        olde = model.e_q.detach().clone()
        old_fc_masks = [e.detach().clone() for e in (model.e_fc1, model.e_fc2)]
        with torch.no_grad():
            oldangles = model.effective_angles(t).clone()
            natural_pre = get_cumulative_attention(model.e_q, seen)[allowed]
        sq = torch.zeros_like(oldq, dtype=torch.float64)
        steps = 0
        batches = math.ceil(len(y) / BATCH_SIZE)
        before_acc = initial[t] if stage == 0 else matrix[stage - 1, t, 0]
        before_f1 = evaluate_model_on_task(model, t, tasks)[3] if stage == 0 else matrix[stage - 1, t, 3]
        for ep in range(epochs):
            model.train()
            for b, ix in enumerate(torch.randperm(len(y)).split(BATCH_SIZE)):
                s = S_MAX if batches <= 1 else 1 / S_MAX + (S_MAX - 1 / S_MAX) * b / (batches - 1)
                optimizer.zero_grad()
                loss = loss_fn(model(x[ix], t, s), y[ix]) + C_REG * study_capacity_loss(model, t, seen, s)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite study loss')
                loss.backward()
                with torch.no_grad():
                    for e in (model.e_q, model.e_fc1, model.e_fc2):
                        if e.grad is not None:
                            keep = torch.zeros_like(e.grad)
                            keep[t] = 1
                            e.grad.mul_(keep)
                    if model.e_q.grad is not None:
                        model.e_q.grad.mul_(allowed)
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise FloatingPointError('Nonfinite study gradient')
                    snapshots = [p.detach().clone() for _, p, _ in pairs]
                optimizer.step()
                with torch.no_grad():
                    for (_, p, m), old in zip(pairs, snapshots):
                        # Do not recompute p when all coefficients are one.
                        if not bool((m == 1).all()):
                            p.copy_(torch.where(m == 1, p, old + m * (p - old)))
                    delta = model.q_weights.detach() - snapshots[0]
                    if bool((delta[qmask == 0] != 0).any()):
                        raise RuntimeError('Locked angle moved')
                    sq.add_(delta.double().square())
                    steps += 1
        with torch.no_grad():
            if bool((model.q_weights[~allowed] != oldq[~allowed]).any()):
                raise RuntimeError('Excluded quantum weight changed')
            if bool((model.e_q[:, ~allowed] != olde[:, ~allowed]).any()):
                raise RuntimeError('Excluded mask coefficient changed')
            if seen:
                if not torch.equal(model.e_q[seen], olde[seen]):
                    raise RuntimeError('Old quantum masks changed')
                for e, old in zip((model.e_fc1, model.e_fc2), old_fc_masks):
                    if not torch.equal(e[seen], old[seen]):
                        raise RuntimeError('Old classical masks changed')
            natural_post = get_cumulative_attention(model.e_q, order[:stage + 1])[allowed]
            nominal_post = study_update_pairs(model, order[:stage + 1], mode, imposed)[0][2][allowed]
            qeff = qmask[allowed]
            for j in range(24):
                masks.append({**base_meta, 'Stage': stage + 1, 'Task': t + 1, 'Slot': j + 1,
                              'Eligible': bool(allowed.flatten()[j]), 'Imposed at this stage': bool(stage and imposed.flatten()[j]),
                              'Natural cumulative attention': float(get_cumulative_attention(model.e_q, order[:stage + 1]).flatten()[j]) if allowed.flatten()[j] else np.nan,
                              'Applied pre-stage update coefficient': float(qmask.flatten()[j])})

            def rms(sel):
                return float((sq[sel].mean() / steps).sqrt()) if bool(sel.any()) else np.nan

            row = {**base_meta, 'Stage': stage + 1, 'Task': t + 1,
                   'Natural pre free mass (slots)': float((1 - natural_pre).sum()),
                   'Natural post free mass (slots)': float((1 - natural_post).sum()),
                   'Natural post saturated count': int((natural_post >= .99).sum()),
                   'Natural post saturation fraction': float((natural_post >= .99).float().mean()),
                   'Applied free mass (slots)': float(qeff.sum()),
                   'Applied free fraction': float(qeff.mean()),
                   'Applied exact locked count': int((qeff == 0).sum()),
                   'Applied near-locked count': int((qeff <= .01).sum()),
                   'Next-stage applied free mass (slots)': float(nominal_post.sum()),
                   'Quantum actual step RMS (all 24)': rms(torch.ones_like(allowed)),
                   'Quantum actual step RMS (eligible)': rms(allowed),
                   'Quantum actual step RMS (unlocked)': rms(allowed & (qmask > 0)),
                   'Quantum actual step RMS (exact locked eligible)': rms(allowed & (qmask == 0)),
                   'Quantum stage net RMS (all 24)': float((model.q_weights - oldq).square().mean().sqrt()),
                   'Effective current-task angle net RMS': float((model.effective_angles(t) - oldangles).square().mean().sqrt()),
                   'Current mask coefficient net RMS': float((model.e_q[t][allowed] - olde[t][allowed]).square().mean().sqrt()),
                   'Actual imposed locks': locks if stage else 0,
                   'Train steps': steps}
        for d in range(n):
            matrix[stage, d] = evaluate_model_on_task(model, d, tasks)
        idx = order[:stage + 1]
        row.update({'Current ACC': matrix[stage, t, 0], 'Current F1': matrix[stage, t, 3],
                    'Current BA': matrix[stage, t, 2], 'Current ACC gain': matrix[stage, t, 0] - before_acc,
                    'Current F1 gain': matrix[stage, t, 3] - before_f1,
                    'Seen ACC': matrix[stage, idx, 0].mean(), 'Seen F1': matrix[stage, idx, 3].mean(),
                    'Seen BA': matrix[stage, idx, 2].mean(),
                    'BWT': np.mean([matrix[stage, k, 0] - matrix[j, k, 0] for j, k in enumerate(seen)]) if seen else 0.,
                    'FWT': np.mean([matrix[j - 1, k, 0] - initial[k] for j, k in enumerate(idx) if j]) if seen else 0.})
        rows.append(row)
    last = rows[-1]
    summary = {**base_meta, 'Avg ACC': last['Seen ACC'], 'F1-Score': last['Seen F1'],
               'Precision': matrix[-1, :, 1].mean(), 'Recall': last['Seen BA'], 'BWT': last['BWT'], 'FWT': last['FWT'],
               'Mean new-task ACC (stages 2+)': np.mean([r['Current ACC'] for r in rows[1:]]),
               'Mean new-task F1 (stages 2+)': np.mean([r['Current F1'] for r in rows[1:]]),
               'Forgetting': np.mean([matrix[j:, k, 0].max() - matrix[-1, k, 0] for j, k in enumerate(order[:-1])])}
    return summary, rows, masks, matrix, initial


def capacity_study_figures(df, summary, out, show=False):
    """Measured values only; uncertainty is across matched seeds."""
    def plot(ax, data, x, col, group, value, idx, label, factor=1.):
        z = data[data[group] == value].groupby(x)[col].agg(['mean', 'std']).sort_index()
        draw_series(ax, z.index, z['mean'], z['std'], idx, label, factor)

    natural = df[(df['Protection'] == 'update') & (df['Imposed locks'] == 0)]
    stress = df[(df['Protection'] == 'update') & (df['Quantum budget'] == 24)]
    # Figure 1: natural capacity is a count, not a percentage of unequal budgets.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for i, b in enumerate(STUDY_BUDGETS):
        plot(axes[0], natural, 'Stage', 'Natural post free mass (slots)', 'Quantum budget', b, i, f'{b} slots')
        plot(axes[1], natural, 'Stage', 'Natural post saturation fraction', 'Quantum budget', b, i, f'{b} slots', 100)
    for ax in axes:
        axes_style(ax, NUM_TASKS_EXPECTED, False)
    axes[0].set_ylabel('Natural remaining soft-mask mass (slots)')
    axes[0].set_ylim(0, 24.5)
    axes[1].set_ylabel('Naturally saturated slots (%)')
    axes[1].set_ylim(0, 100)
    axes[1].legend(frameon=False)
    axes[0].set_title('(a) Absolute remaining capacity')
    axes[1].set_title('(b) Attention ≥ 0.99')
    finish_plot(fig, out, 'study_01_natural_mask_capacity', show)
    # Figure 2: imposed restriction, realized optimizer steps and effective angle movement.
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.6))
    for i, k in enumerate(STUDY_LOCKS):
        label = f'{k}/24 imposed locks'
        plot(axes[0], stress, 'Stage', 'Applied free fraction', 'Imposed locks', k, i, label, 100)
        plot(axes[1], stress, 'Stage', 'Quantum actual step RMS (all 24)', 'Imposed locks', k, i, label)
        plot(axes[2], stress, 'Stage', 'Effective current-task angle net RMS', 'Imposed locks', k, i, label)
    for ax in axes:
        axes_style(ax, NUM_TASKS_EXPECTED, False)
        ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel('Applied quantum update mass (%)')
    axes[0].set_title('(a) Imposed restriction')
    axes[1].set_ylabel('Shared quantum step RMS')
    axes[1].set_title('(b) Actual shared updates')
    axes[2].set_ylabel('Effective angle net RMS')
    axes[2].set_title('(c) Task-angle adaptation')
    axes[2].legend(frameon=False, fontsize=7)
    finish_plot(fig, out, 'study_02_controlled_trainable_restriction', show)
    # Figure 3: model capacity vs protection effect, under identical angle budget.
    ss = summary[summary['Imposed locks'] == 0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for i, m in enumerate(('ungated', 'update')):
        label = 'No cumulative update gating' if m == 'ungated' else 'Update-gated QHAT'
        plot(axes[0], ss, 'Quantum budget', 'Mean new-task F1 (stages 2+)', 'Protection', m, i, label, 100)
        plot(axes[1], ss, 'Quantum budget', 'F1-Score', 'Protection', m, i, label, 100)
    for ax in axes:
        ax.set_xticks(STUDY_BUDGETS)
        ax.set_xlabel('Eligible quantum mask/weight slots')
        ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=.18)
    axes[0].set_ylabel('Mean new-task macro-F1 (%)')
    axes[0].set_title('(a) Subsequent-task learning')
    axes[1].set_ylabel('Final mean macro-F1 (%)')
    axes[1].set_title('(b) All-task performance')
    axes[1].legend(frameon=False, fontsize=7)
    finish_plot(fig, out, 'study_03_budget_and_protection_performance', show)
    # Figure 4: paired stress effects; zero is the natural update-gated control.
    keys = ['Seed', 'Order', 'Epochs', 'Stage', 'Task']
    cols = ['Current F1', 'Current ACC', 'Seen F1', 'Seen ACC', 'BWT']
    ref = stress[stress['Imposed locks'] == 0][keys + cols].rename(columns={v: v + ' reference' for v in cols})
    paired = stress.merge(ref, on=keys, validate='many_to_one')
    for v in cols:
        paired[v + ' delta'] = paired[v] - paired[v + ' reference']
    paired.to_csv(out / 'study_stress_paired_stage_differences.csv', index=False)
    later = paired[paired.Stage > 1].groupby(['Seed', 'Order', 'Epochs', 'Imposed locks'], as_index=False)[[v + ' delta' for v in cols]].mean()
    later.to_csv(out / 'study_stress_paired_per_seed.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for i, k in enumerate(STUDY_LOCKS):
        plot(axes[0], paired, 'Stage', 'Current F1 delta', 'Imposed locks', k, i, f'{k}/24', 100)
    for i, col in enumerate(('Current F1 delta', 'Seen F1 delta')):
        z = later.groupby('Imposed locks')[col].agg(['mean', 'std'])
        draw_series(axes[1], 100 * z.index.to_numpy() / 24, z['mean'], z['std'], i, col.replace(' delta', ''), 100)
    axes_style(axes[0], NUM_TASKS_EXPECTED, False)
    axes[0].set_ylabel('New-task macro-F1 change (pp)')
    axes[0].set_title('(a) Paired stage effects')
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    axes[1].set_xticks([0, 25, 50, 75, 100])
    axes[1].set_xlabel('Imposed quantum locks (%)')
    axes[1].set_ylabel('Mean change, stages 2–10 (pp)')
    axes[1].set_title('(b) Paired dose response')
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.axhline(0, color='0.3', lw=.8)
        ax.grid(axis='y', alpha=.18)
    finish_plot(fig, out, 'study_04_causal_protection_stress', show)
    # Figure 5: Matched budget contrast (same forward architecture and eligible slots).
    keys = ['Seed', 'Order', 'Epochs', 'Quantum budget']
    metrics = ['Avg ACC', 'F1-Score', 'BWT', 'FWT', 'Mean new-task F1 (stages 2+)']
    a = ss[ss.Protection == 'update'][keys + metrics]
    b = ss[ss.Protection == 'ungated'][keys + metrics].rename(columns={v: v + ' ungated' for v in metrics})
    pairs = a.merge(b, on=keys, validate='one_to_one')
    for v in metrics:
        pairs[v + ' delta'] = pairs[v] - pairs[v + ' ungated']
    pairs.to_csv(out / 'study_budget_paired_differences.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, col in enumerate(('Mean new-task F1 (stages 2+) delta', 'F1-Score delta')):
        z = pairs.groupby('Quantum budget')[col].agg(['mean', 'std'])
        draw_series(ax, z.index, z['mean'], z['std'], i, ('New-task macro-F1' if i == 0 else 'Final macro-F1'), 100)
    ax.axhline(0, color='0.3', lw=.8)
    ax.set_xticks(STUDY_BUDGETS)
    ax.set_xlabel('Eligible quantum mask/weight slots')
    ax.set_ylabel('Gated − ungated (percentage points)')
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False)
    ax.set_title('Paired effect of cumulative update protection')
    finish_plot(fig, out, 'study_05_budget_matched_protection_gap', show)


def graph_parameter_count_vs_mask_positions(out, show=False):
    """Count real instantiated models, without advancing the training RNG."""
    rows = []
    expected = {4: (540, 32), 6: (608, 36), 16: (1500, 56), 32: (3228, 88)}
    with torch.random.fork_rng(devices=[]):
        for width, (expected_p, expected_d) in expected.items():
            model = QHATCapacityClassifier(NUM_TASKS_EXPECTED, hidden_dim=width)
            p = sum(v.numel() for v in model.parameters())
            q = model.e_q[0].numel()
            c = model.e_fc1[0].numel() + model.e_fc2[0].numel()
            d = q + c
            if (p, d) != (expected_p, expected_d):
                raise RuntimeError(f'Unexpected architecture count: width={width}, P={p}, D={d}')
            rows.append({'Hidden width': width, 'Registered parameters': p,
                         'Quantum mask positions': q, 'Classical mask positions': c,
                         'Total mask positions per task': d})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'graph_01_parameter_count_vs_mask_positions.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    x = df['Registered parameters'].to_numpy()
    y = df['Total mask positions per task'].to_numpy()
    ax.scatter(x, y, s=48, color=PALETTE[0], zorder=3)
    offsets = [(-8, -14), (9, 9), (9, 8), (-9, 10)]
    for i, row in df.iterrows():
        ax.annotate(f'H={int(row["Hidden width"])}: ({int(row["Registered parameters"]):,}, '
                    f'{int(row["Total mask positions per task"])})',
                    (row['Registered parameters'], row['Total mask positions per task']),
                    xytext=offsets[i], textcoords='offset points',
                    ha='right' if i == 3 else 'left',
                    va='top' if i == 0 else 'bottom', fontsize=8)
    ax.set_xscale('linear')
    ax.set_xlim(0, 3700)
    ax.set_xticks(range(0, 3501, 500), [f'{v:,}' for v in range(0, 3501, 500)])
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel('Total registered model parameters (ten tasks)')
    ax.set_ylabel('Available attention-mask positions per task')
    ax.set_title('QHAT model parameter count versus masking capacity')
    ax.grid(axis='both', alpha=.18, linewidth=.6)
    ax.set_axisbelow(True)
    finish_plot(fig, out, 'graph_01_parameter_count_vs_mask_positions', show)
    print('\nGRAPH 1 — VERIFIED ARCHITECTURAL COUNTS\n' + df.to_string(index=False), flush=True)


def graph_natural_mask_capacity(df, out, show=False):
    """Unforced cumulative occupation at 6/12/18/24 eligible quantum slots.

    Same 608 registered parameters; changing eligible slots is not changing
    the registered model size. Only the natural, zero-imposed-lock runs enter.
    """
    natural = df[(df['Protection'] == 'update') & (df['Imposed locks'] == 0)].copy()
    keys = ['Seed', 'Order', 'Epochs', 'Quantum budget', 'Stage']
    if natural.duplicated(keys).any() or natural.empty:
        raise ValueError('Missing or duplicate natural capacity runs')
    expected = set(STUDY_BUDGETS)
    for _, part in natural.groupby(['Seed', 'Order', 'Epochs']):
        if set(part['Quantum budget']) != expected or any(
                set(g.Stage) != set(range(1, NUM_TASKS_EXPECTED + 1))
                for _, g in part.groupby('Quantum budget')):
            raise ValueError('Incomplete natural capacity study')
    mass = natural['Natural post free mass (slots)']
    budget = natural['Quantum budget']
    if not np.isfinite(mass).all() or ((mass < -1e-6) | (mass > budget + 1e-6)).any():
        raise ValueError('Invalid measured natural mask mass')
    natural['Natural remaining mass fraction'] = mass / budget
    natural['Natural unsaturated slot count'] = budget - natural['Natural post saturated count']
    cols = ['Natural post free mass (slots)', 'Natural remaining mass fraction',
            'Natural post saturation fraction', 'Natural post saturated count',
            'Natural unsaturated slot count']
    if not np.isfinite(natural[cols].to_numpy()).all():
        raise ValueError('Nonfinite capacity observation')
    natural.to_csv(out / 'graph_02_natural_capacity_per_seed.csv', index=False)
    stats = natural.groupby(['Quantum budget', 'Stage'])[cols].agg(['mean', 'std', 'count'])
    stats.to_csv(out / 'graph_02_natural_capacity_summary.csv')
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.7))
    panels = [(cols[0], 1., 'Remaining soft-mask mass (slots)', '(a) Absolute capacity'),
              (cols[1], 100., 'Remaining soft-mask mass (%)', '(b) Relative capacity'),
              (cols[2], 100., 'Saturated positions (%)', '(c) Attention ≥ 0.99')]
    for ax, (col, factor, ylabel, title) in zip(axes, panels):
        for i, b in enumerate(STUDY_BUDGETS):
            z = stats.loc[b, col]
            draw_series(ax, z.index, z['mean'], z['std'], i, f'{b} eligible angles', factor)
        axes_style(ax, NUM_TASKS_EXPECTED, False)
        ax.set_xlabel('Tasks learned')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, 24.5 if factor == 1. else 100)
    axes[0].legend(frameon=False, fontsize=8)
    finish_plot(fig, out, 'graph_02_remaining_mask_capacity', show)
    print('\nGRAPH 2 — NATURAL REMAINING CAPACITY, FINAL STAGE\n' +
          natural[natural.Stage == NUM_TASKS_EXPECTED].groupby('Quantum budget')[cols].mean().to_string(), flush=True)


def graph_controlled_restriction(df, out, show=False):
    """Paired effect of additional exact quantum locks from stage 2 onward.

    Natural update-gated QHAT (0 additional locks) is the reference, not an
    unrestricted model. No forward attention values are overwritten. This
    intervention tests imposed update protection, not natural saturation.
    """
    stress = df[(df['Protection'] == 'update') & (df['Quantum budget'] == 24)].copy()
    keys = ['Seed', 'Order', 'Epochs']
    stages = set(range(1, NUM_TASKS_EXPECTED + 1))
    if stress.empty or stress.duplicated(keys + ['Imposed locks', 'Stage']).any():
        raise ValueError('Missing or duplicate stress runs')
    rows = []
    for k, part in stress.groupby(keys):
        if set(part['Imposed locks']) != set(STUDY_LOCKS):
            raise ValueError('Incomplete paired restriction levels')
        reference = part[part['Imposed locks'] == 0].sort_values('Stage')
        for locks, run in part.groupby('Imposed locks'):
            run = run.sort_values('Stage')
            if set(run.Stage) != stages or not np.array_equal(run.Task, reference.Task):
                raise ValueError('Unmatched stage/task order')
            first = ['Current ACC', 'Current F1', 'Seen ACC', 'Seen F1', 'Natural post free mass (slots)']
            if not np.allclose(run[first].iloc[0], reference[first].iloc[0], rtol=0, atol=1e-7):
                raise RuntimeError('Stage-1 paired control mismatch before intervention')
            later = run[run.Stage > 1]
            if (later['Actual imposed locks'] != locks).any():
                raise RuntimeError('Unexpected intervention dose')
            if (later['Applied exact locked count'] < locks).any():
                raise RuntimeError('Imposed locks not reflected in the applied protection map')
            if locks == 24 and not np.all(later['Quantum actual step RMS (all 24)'] == 0):
                raise RuntimeError('Fully locked shared quantum parameters moved')
            rows.append({**dict(zip(keys, k)), 'Imposed locks': int(locks),
                         'Imposed restriction (%)': 100 * locks / 24,
                         'Mean actual locked fraction': later['Applied exact locked count'].mean() / 24,
                         'Mean applied remaining fraction': later['Applied free fraction'].mean(),
                         'New-task ACC': later['Current ACC'].mean(),
                         'New-task F1': later['Current F1'].mean(),
                         'Final ACC': run['Seen ACC'].iloc[-1],
                         'Final F1': run['Seen F1'].iloc[-1],
                         'Final BWT': run['BWT'].iloc[-1], 'Final FWT': run['FWT'].iloc[-1]})
    per = pd.DataFrame(rows)
    metrics = ['New-task ACC', 'New-task F1', 'Final ACC', 'Final F1']
    if not np.isfinite(per[metrics].to_numpy()).all():
        raise ValueError('Nonfinite stress classification metrics')
    ref = per[per['Imposed locks'] == 0][keys + metrics].rename(columns={m: m + ' reference' for m in metrics})
    paired = per.merge(ref, on=keys, validate='many_to_one')
    for m in metrics:
        paired[m + ' delta'] = paired[m] - paired[m + ' reference']
    paired.to_csv(out / 'graph_03_controlled_restriction_per_seed.csv', index=False)
    stats = paired.groupby('Imposed restriction (%)')[metrics + [m + ' delta' for m in metrics] +
                    ['Mean actual locked fraction', 'Mean applied remaining fraction', 'Final BWT', 'Final FWT']].agg(['mean', 'std', 'count'])
    stats.to_csv(out / 'graph_03_controlled_restriction_summary.csv')
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    for ax, label, title in zip(axes[:2], ['New-task', 'Final'],
                                 ['(a) New-task learning, stages 2–10', '(b) Final all-task performance']):
        for i, met in enumerate(['ACC', 'F1']):
            z = stats[label + ' ' + met]
            draw_series(ax, z.index, z['mean'], z['std'], i, 'Accuracy' if met == 'ACC' else 'Macro-F1', 100)
        ax.set_ylim(0, 100)
        ax.set_ylabel('Classification score (%)')
        ax.set_title(title)
        ax.legend(frameon=False)
    for i, label in enumerate(['New-task', 'Final']):
        z = stats[label + ' F1 delta']
        draw_series(axes[2], z.index, z['mean'], z['std'], i, label + ' macro-F1', 100)
    axes[2].axhline(0, color='0.3', lw=.8, linestyle='--')
    axes[2].set_ylabel('Paired macro-F1 change (pp)')
    axes[2].set_title('(c) Effect vs. 0 additional locks')
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel('Additional quantum update locks (%)')
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    finish_plot(fig, out, 'graph_03_classification_vs_controlled_restriction', show)
    print('\nGRAPH 3 — CONTROLLED RESTRICTION (paired means)\n' +
          paired.groupby('Imposed restriction (%)')[metrics + [m + ' delta' for m in metrics]].mean().to_string(), flush=True)


def focused_restriction_graph(df, out, show=False):
    """Reuse existing paired diagnostics; export the requested two-curve plot.

    Primary outcome: mean current-task macro-F1, stages 2–10. Accuracy is
    secondary. The reference retains natural cumulative update protection.
    The intervention locks shared base angles, not task attention embeddings.
    """
    from scipy.stats import t as student_t
    from itertools import product

    if not (df['Registered parameters'] == 608).all():
        raise ValueError('All compared models must have 608 registered parameters')
    graph_controlled_restriction(df, out, False)
    stem = 'graph_03_classification_vs_controlled_restriction'
    # Preserve the existing three-panel figure under a separate name.
    for ext in ('png', 'pdf', 'svg'):
        (out / f'{stem}.{ext}').replace(out / f'graph_03_restriction_diagnostics.{ext}')
    per = pd.read_csv(out / 'graph_03_controlled_restriction_per_seed.csv')
    metrics = ['New-task ACC', 'New-task F1', 'Final ACC', 'Final F1']
    stats = []
    for locks, group in per.groupby('Imposed locks', sort=True):
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            delta = group[metric + ' delta'].to_numpy(dtype=float)
            n = len(values)
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if n > 1 else np.nan
            dmean = float(delta.mean())
            dsd = float(delta.std(ddof=1)) if n > 1 else np.nan
            half = float(student_t.ppf(.975, n - 1) * dsd / np.sqrt(n)) if n > 1 else np.nan
            # Exact sign-flip test for paired effects, conditional on sign symmetry.
            # With 5 seeds the smallest two-sided p-value is 0.0625.
            pvalue = np.nan
            if locks and 2 <= n <= 16:
                null = np.array([abs(np.mean(delta * np.array(signs)))
                                 for signs in product((-1, 1), repeat=n)])
                pvalue = float(np.mean(null >= abs(dmean) - 1e-12))
            stats.append({'Imposed locks': int(locks), 'Restriction (%)': 100 * locks / 24,
                          'Metric': metric, 'Seeds': n, 'Mean': mean, 'SD': sd,
                          'Paired mean difference': dmean, 'Paired difference SD': dsd,
                          'Paired 95% t CI lower': dmean - half,
                          'Paired 95% t CI upper': dmean + half,
                          'Two-sided sign-flip p (unadjusted)': pvalue,
                          'Primary contrast': bool(locks == 24 and metric == 'New-task F1')})
    stats = pd.DataFrame(stats)
    stats.to_csv(out / 'graph_03_paired_effects.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for i, (metric, label) in enumerate([('New-task ACC', 'Accuracy'), ('New-task F1', 'Macro-F1')]):
        z = stats[stats.Metric == metric].sort_values('Restriction (%)')
        draw_series(ax, z['Restriction (%)'], z.Mean, z.SD, i, label, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlim(-3, 103)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Additional shared quantum update restriction')
    ax.set_ylabel('New-task classification performance (%)')
    ax.set_title('Impact of controlled capacity reduction on QHAT performance')
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='best')
    fig.text(.5, .005, 'Mean ± SD across seeds; stages 2–10; 608 registered parameters.',
             ha='center', fontsize=8)
    fig.subplots_adjust(bottom=.18)
    finish_plot(fig, out, stem, show)
    print('\nFOCUSED GRAPH 3 — MEASURED SCORES (fractions)\n' +
          stats[stats.Metric.isin(metrics[:2])].to_string(index=False), flush=True)
    return stats


def order_label(order):
    return '-'.join(str(t + 1) for t in order)


def experiment_config(args, out, split):
    return {**vars(args), 'data': str(args.data.resolve()), 'output': str(out.resolve()),
            'eval_split': split, 'data_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'qubits': NUM_QUBITS, 'hidden_dim': HIDDEN_DIM, 'tasks': NUM_TASKS_EXPECTED,
            'lr': LR, 'batch_size': BATCH_SIZE, 'eval_batch_size': EVAL_BATCH_SIZE,
            's_max': S_MAX, 'c_reg': C_REG, 'q_init_std': Q_INIT_STD,
            'emb_init_std': EMB_INIT_STD, 'torch': str(torch.__version__),
            'pennylane': qml.__version__, 'numpy': np.__version__}


def fresh_output(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory not empty: {out}; choose a fresh --output.')
    out.mkdir(parents=True, exist_ok=True)


def write_study_config(args, out, focused_only, reused=None):
    cfg = experiment_config(args, out, args.eval_split)
    cfg.update({'registered_parameters': 608, 'quantum_budget': 24, 'budgets': list(STUDY_BUDGETS),
                'imposed_locks': list(STUDY_LOCKS), 'order': args.order, 'stress_starts_stage': 2,
                'focused_only': focused_only, 'reused_from': str(reused.resolve()) if reused else None,
                'saturation_threshold': .99, 'frozen_angles': 'half initial shared angle, task independent',
                'primary_outcome': 'mean new-task macro-F1, stages 2–10',
                'primary_contrast': '100% versus 0% additional locks, paired by seed',
                'warning': 'Additional locks restrict shared base angles, not forward task masks. This intervention does not establish natural exhaustion.'})
    (out / 'study_configuration.json').write_text(json.dumps(cfg, indent=2))


def write_study_data(out, summary, stages, masks):
    summary.to_csv(out / 'study_run_metrics.csv', index=False)
    stages.to_csv(out / 'study_stage_diagnostics.csv', index=False)
    masks.to_csv(out / 'study_quantum_masks.csv', index=False)


def run_study(args, tasks, out, focused_only=False):
    write_study_config(args, out, focused_only)
    n = len(tasks)
    order = [int(t) - 1 for t in args.order.split('-')]
    order = validate_task_sequence(order, n)
    configs = ([(24, 'update', k) for k in STUDY_LOCKS] if focused_only else
               [(b, m, 0) for b in STUDY_BUDGETS for m in ('update', 'ungated')] + [(24, 'update', k) for k in STUDY_LOCKS if k])
    summaries = []
    stages = []
    masks = []
    for seed in args.seeds:
        ref_initial = ref_first = None
        for budget, mode, locks in configs:
            start = time.perf_counter()
            s, rows, slots, mat, initial = run_quantum_capacity_study(tasks, seed, order, args.epochs, budget, mode, locks)
            if s['Registered parameters'] != 608:
                raise RuntimeError('Unexpected parameter count')
            if budget == 24 and mode == 'update':
                if locks == 0:
                    ref_initial = initial.copy()
                    ref_first = mat[0].copy()
                elif ref_initial is None or not (np.array_equal(initial, ref_initial) and np.array_equal(mat[0], ref_first)):
                    raise RuntimeError('Paired first-stage control mismatch')
            s['Run seconds'] = time.perf_counter() - start
            summaries.append(s)
            stages.extend(rows)
            masks.extend(slots)
            stem = f'budget{budget}_{mode}_locks{locks}_seed{seed}'
            for i, name in enumerate(('accuracy', 'macro_precision', 'macro_recall', 'macro_f1')):
                arr = np.vstack([initial, mat[:, :, i]]) if i == 0 else mat[:, :, i]
                pd.DataFrame(arr, columns=[f'Task {j + 1}' for j in range(n)], index=range(0 if i == 0 else 1, n + 1)).to_csv(out / f'{stem}_{name}_matrix.csv', index_label='Stage')
            write_study_data(out, pd.DataFrame(summaries), pd.DataFrame(stages), pd.DataFrame(masks))
            print(f'{stem}: ACC={s["Avg ACC"]:.4f} F1={s["F1-Score"]:.4f}', flush=True)
    summary, df, mask = map(pd.DataFrame, (summaries, stages, masks))
    if len(df) != len(args.seeds) * len(configs) * n:
        raise RuntimeError('Incomplete study')
    if focused_only:
        focused_restriction_graph(df, out, args.show)
    else:
        graph_parameter_count_vs_mask_positions(out, args.show)
        summary.groupby(['Quantum budget', 'Protection', 'Imposed locks'])[METRICS + ['Mean new-task F1 (stages 2+)', 'Forgetting']].agg(['mean', 'std', 'count']).to_csv(out / 'study_summary.csv')
        capacity_study_figures(df, summary, out, args.show)
        graph_natural_mask_capacity(df, out, args.show)
        graph_controlled_restriction(df, out, args.show)
    return summary, df, mask


def export_focused_from_full(args, full_out, out, results):
    # The 25 focused runs are an exact subset of the 60 full-capacity runs.
    # Copy their actual data; never rerun or invent scores.
    write_study_config(args, out, True, reused=full_out)
    summary, df, mask = (x[(x['Quantum budget'] == 24) & (x['Protection'] == 'update')].copy() for x in results)
    if len(summary) != len(args.seeds) * len(STUDY_LOCKS):
        raise RuntimeError('Incomplete focused subset')
    for seed in args.seeds:
        for k in STUDY_LOCKS:
            for name in ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1'):
                f = f'budget24_update_locks{k}_seed{seed}_{name}_matrix.csv'
                shutil.copy2(full_out / f, out / f)
    write_study_data(out, summary, df, mask)
    focused_restriction_graph(df, out, args.show)


def enhanced_main(argv=None):
    global LR, S_MAX, C_REG, Q_INIT_STD, EMB_INIT_STD, BATCH_SIZE

    p = argparse.ArgumentParser(description='UNSW-NB15 QHAT: all requested graphs, tables, CSVs, and validation tuning')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--normal-only', action='store_true')
    modes.add_argument('--capacity-study-only', action='store_true')
    modes.add_argument('--restriction-study-only', action='store_true')
    modes.add_argument('--tuning-sweep', action='store_true',
                       help='Run staged E1-E9 validation hyperparameter sweep')
    modes.add_argument('--graph-only', action='store_true')

    p.add_argument('--data', type=Path, default=Path('unsw_qcl_v2/unsw_qhat_tasks.npz'))
    p.add_argument('--output', type=Path, default=Path('unsw_qhat_all_outputs'))
    p.add_argument('--eval-split', choices=['test', 'validation'], default=None)
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--sequence-epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    p.add_argument('--lr', type=float, default=LR)
    p.add_argument('--s-max', type=float, default=S_MAX)
    p.add_argument('--c-reg', type=float, default=C_REG)
    p.add_argument('--q-init-std', type=float, default=Q_INIT_STD)
    p.add_argument('--emb-init-std', type=float, default=EMB_INIT_STD)
    p.add_argument('--tuning-experiments', nargs='+', choices=[e[0] for e in TUNING_EXPERIMENTS], default=None,
                   help='Optional subset of experiment IDs (e.g. E1 E6 E8) when using --tuning-sweep')
    p.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    p.add_argument('--order', choices=[name for _, name in build_sequence_list(NUM_TASKS_EXPECTED)],
                   default=order_label(list(range(NUM_TASKS_EXPECTED))))
    p.add_argument('--skip-update-control', action='store_true')
    p.add_argument('--skip-width-sweep', action='store_true')
    p.add_argument('--show', action='store_true')

    args = p.parse_args(argv)
    if min(args.epochs, args.sequence_epochs, args.threads, args.batch_size) < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error('Invalid epochs, batch size, threads, or duplicate seeds')
    if args.lr <= 0 or args.s_max <= 0 or args.c_reg < 0 or args.q_init_std <= 0 or args.emb_init_std <= 0:
        p.error('Hyperparameters lr, s-max, q-init-std, and emb-init-std must be positive; c-reg must be non-negative')

    # Apply runtime hyperparameter overrides
    LR = args.lr
    S_MAX = args.s_max
    C_REG = args.c_reg
    Q_INIT_STD = args.q_init_std
    EMB_INIT_STD = args.emb_init_std
    BATCH_SIZE = args.batch_size

    if args.eval_split is None:
        args.eval_split = 'validation' if (args.capacity_study_only or args.restriction_study_only or args.tuning_sweep) else 'test'

    torch.set_num_threads(args.threads)
    publication_style()
    if not args.show:
        plt.switch_backend('Agg')

    if args.graph_only:
        out = args.output / 'architecture'
        fresh_output(out)
        graph_parameter_count_vs_mask_positions(out, args.show)
        return

    if args.tuning_sweep:
        out = args.output / 'tuning' / args.eval_split
        fresh_output(out)
        tasks_tune = strict_load(args.data, args.eval_split)
        run_tuning_sweep(args, tasks_tune, out)
        return

    normal = not (args.capacity_study_only or args.restriction_study_only)
    full = not (args.normal_only or args.restriction_study_only)
    focused = not (args.normal_only or args.capacity_study_only)
    paths = {'normal': args.output / 'normal' / args.eval_split,
             'capacity': args.output / 'capacity' / args.eval_split / args.order,
             'restriction': args.output / 'restriction' / args.eval_split / args.order}
    active = [paths[key] for key, flag in [('normal', normal), ('capacity', full), ('restriction', focused)] if flag]
    for out in active:
        if out.exists() and any(out.iterdir()):
            p.error(f'Output already exists: {out}; choose fresh --output')

    # Keep original data loader semantics for baseline test execution.
    # Additional controlled studies validate exact array integrity before training.
    tasks_normal = (
        load_preprocessed_quantum_tasks(str(args.data))
        if normal and args.eval_split == 'test'
        else (strict_load(args.data, args.eval_split) if normal else None)
    )
    tasks_study = strict_load(args.data, args.eval_split) if full or focused else None
    if normal and len(tasks_normal) != NUM_TASKS_EXPECTED:
        raise ValueError('Expected 10 UNSW-NB15 tasks')
    for out in active:
        fresh_output(out)
    if normal:
        normal_diagnostic_main(args, tasks_normal, paths['normal'])
    if full:
        result = run_study(args, tasks_study, paths['capacity'])
    if focused:
        if full:
            export_focused_from_full(args, paths['capacity'], paths['restriction'], result)
        else:
            run_study(args, tasks_study, paths['restriction'], focused_only=True)
    print('All requested outputs saved to:', args.output.resolve(), flush=True)


# Default execution adds all research outputs; --original-only retains the
# original main block below, unchanged. The original callable functions are
# also unchanged and importable for independent reproduction.
if __name__ == '__main__' and '--original-only' not in sys.argv:
    enhanced_main()
    sys.exit(0)

if __name__ == "__main__":

    print("\n--- Initializing Data ---")

    tasks_data = load_preprocessed_quantum_tasks()
    num_tasks = len(tasks_data)

    baseline_seed = 24
    baseline_sequence = list(range(num_tasks))

    print("\n========================================================")
    print(" EXECUTING QHAT RUN (For Learning Curve) ")
    print("========================================================")

    (
        final_acc,
        final_bwt,
        final_fwt,
        final_f1,
        final_prec,
        final_rec,
        R_matrix,
        R_initial,
        epoch_learning_curve
    ) = run_qhat_experiment(
        seed=baseline_seed,
        task_sequence=baseline_sequence,
        tasks_data=tasks_data,
        num_tasks=num_tasks,
        verbose=True
    )

    # ==========================================
    # UPDATED LEARNING CURVE: QHAT VERSION 2 STYLE
    # ==========================================
    plt.style.use('default')

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ['m', 'y', 'g', 'c', 'b', 'r', 'orange', 'brown']

    for d in range(num_tasks):
        x_axis = list(range(num_tasks + 1))
        y_axis = [R_initial[d]] + list(R_matrix[:, d])
        y_axis = [
            value * 100 if np.isfinite(value) else np.nan
            for value in y_axis
        ]

        ax.plot(
            x_axis,
            y_axis,
            marker='o',
            markersize=8,
            linewidth=1.5,
            label=f'Task {d + 1}',
            color=colors[d % len(colors)]
        )

    ax.set_title(
        "QHAT Task-Wise Accuracy Across Sequential Learning Stages",
        fontsize=14
    )
    ax.set_xlabel("Number of Tasks Learned", fontsize=14)
    ax.set_ylabel("Task Accuracy (%)", fontsize=14)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(num_tasks + 1))
    ax.tick_params(axis='both', which='major', labelsize=12)

    for spine in ax.spines.values():
        spine.set_edgecolor('#B0B0B0')
        spine.set_linewidth(1.0)

    ax.legend(
        loc='upper left',
        fontsize=12,
        framealpha=0.8,
        edgecolor='#E0E0E0'
    )

    plt.tight_layout()
    plt.show()

    # ==========================================
    # ROBUSTNESS EXPERIMENTS: SEEDS AND SEQUENCES
    # ==========================================
    print("\n========================================================")
    print(" EXECUTING ROBUSTNESS EXPERIMENTS (Generating Tables) ")
    print(" Note: Execution is accelerated via batching.")
    print("========================================================\n")

    seed_list = [11, 123, 66, 24, 0]
    table_1_sequence = list(range(num_tasks))

    seed_results = []
    seed_accs = []
    seed_f1s = []
    seed_precs = []
    seed_recs = []
    seed_bwts = []
    seed_fwts = []

    print("--> Generating Table 1: Testing QHAT Method Seeds...")

    for s in seed_list:
        acc, bwt, fwt, f1, prec, rec, _, _, _ = run_qhat_experiment(
            seed=s,
            task_sequence=table_1_sequence,
            tasks_data=tasks_data,
            num_tasks=num_tasks,
            verbose=False
        )

        seed_accs.append(acc)
        seed_f1s.append(f1)
        seed_precs.append(prec)
        seed_recs.append(rec)
        seed_bwts.append(bwt)
        seed_fwts.append(fwt)

        seed_results.append({
            'Seed': str(s),
            'Avg ACC': f"{acc:.4f}",
            'F1-Score': f"{f1:.4f}",
            'Precision': f"{prec:.4f}",
            'Recall': f"{rec:.4f}",
            'BWT': f"{bwt:.4f}",
            'FWT': f"{fwt:.4f}"
        })

    seed_results.append({
        'Seed': 'average',
        'Avg ACC': f"{np.nanmean(seed_accs):.4f}",
        'F1-Score': f"{np.nanmean(seed_f1s):.4f}",
        'Precision': f"{np.nanmean(seed_precs):.4f}",
        'Recall': f"{np.nanmean(seed_recs):.4f}",
        'BWT': f"{np.nanmean(seed_bwts):.4f}",
        'FWT': f"{np.nanmean(seed_fwts):.4f}"
    })

    df_seeds = pd.DataFrame(seed_results)

    print("\n" + "=" * 85)
    print(" TABLE 1: Full Evaluation Metrics for Different Seeds (QHAT Setup)")
    print("=" * 85)
    print(df_seeds.to_string(index=False))
    print("=" * 85 + "\n")

    sequence_list = build_sequence_list(num_tasks)
    seq_results = []
    seq_metrics = []

    print("--> Generating Table 2: Testing Distinct Task Sequences (Fixed Seed 24)...")

    for seq, seq_name in sequence_list:
        acc, bwt, fwt, f1, prec, rec, _, _, _ = run_qhat_experiment(
            seed=24,
            task_sequence=seq,
            tasks_data=tasks_data,
            num_tasks=num_tasks,
            verbose=False,
            epochs=2
        )

        seq_metrics.append((acc, f1, prec, rec, bwt, fwt))

        seq_results.append({
            'Task Sequence': seq_name,
            'Avg ACC': f"{acc:.4f}",
            'F1-Score': f"{f1:.4f}",
            'Precision': f"{prec:.4f}",
            'Recall': f"{rec:.4f}",
            'BWT': f"{bwt:.4f}",
            'FWT': f"{fwt:.4f}"
        })

    seq_average = np.nanmean(np.asarray(seq_metrics, dtype=np.float64), axis=0)
    seq_results.append({
        'Task Sequence': 'average',
        'Avg ACC': f"{seq_average[0]:.4f}",
        'F1-Score': f"{seq_average[1]:.4f}",
        'Precision': f"{seq_average[2]:.4f}",
        'Recall': f"{seq_average[3]:.4f}",
        'BWT': f"{seq_average[4]:.4f}",
        'FWT': f"{seq_average[5]:.4f}"
    })

    df_seqs = pd.DataFrame(seq_results)

    print("\n" + "=" * 95)
    print(" TABLE 2: Full Evaluation Metrics for Distinct Task Sequences (QHAT)")
    print("=" * 95)
    print(df_seqs.to_string(index=False))
    print("=" * 95 + "\n")

    # ==========================================
    # PARAMETER GROWTH GRAPH
    # ==========================================
    print("\n========================================================")
    print(" GENERATING QHAT PARAMETER GROWTH GRAPH ")
    print("========================================================")
    os.makedirs('figures', exist_ok=True)
    generate_parameter_growth_graph(num_tasks)

    # ==========================================
    # EMPIRICAL MASKING-CAPACITY GRAPH
    # ==========================================
    masking_capacity_params, masking_capacity_results, masking_stage_means = (
        generate_masking_capacity_graph(
            tasks_data=tasks_data,
            num_tasks=num_tasks,
            task_sequence=baseline_sequence,
            seed_list=[11, 123, 66, 24, 0]
        )
    )

    print("\nSaved additional QHAT figures:")
    print("  figures/qhat_parameter_growth.png")
    print("  figures/qhat_masking_capacity_empirical.png")