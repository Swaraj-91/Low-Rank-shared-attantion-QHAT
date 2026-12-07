#!/usr/bin/env python3
"""Instrumented MalayaNetwork_GT QHAT, with a separate update-gated control.
Original reference training, metric formulas and architecture are preserved.
All diagnostics are measured, never simulated or filled with illustrative values.
"""
import os
import argparse
import sys
import json
import hashlib
import time
from pathlib import Path
import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")
import math
import random
import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

# Optimize PyTorch CPU core usage for Quantum Simulations
# CPU threads configured in main; training remains CPU-only.

# ==========================================
# 1. HYPERPARAMETERS & SETUP
# ==========================================
NUM_QUBITS = 7
# The paper adds the quantum output directly to each attention-gated layer.
# Match the hidden width to the quantum readout width so this is dimensionally valid.
HIDDEN_DIM = NUM_QUBITS
FEATURE_DIM = 2 ** NUM_QUBITS
NUM_TASKS_EXPECTED = 6
NUM_CLASSES = 2
EPOCHS = 4

BATCH_SIZE = 4
EVAL_BATCH_SIZE = 256
LR = 0.01

# --- QHAT HYPERPARAMETERS ---
S_MAX = 400.0
C_REG = 0.5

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
    npz_path="Data/malaya_qhat_tasks.npz",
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
    if num_tasks != 6:
        raise ValueError("Paper sequences are defined only for 6 tasks.")

    return [
        ([2, 1, 0, 3, 4, 5], "321456"),
        ([1, 2, 3, 4, 5, 0], "234561"),
        ([3, 2, 5, 1, 4, 0], "436251"),
        ([0, 1, 2, 3, 4, 5], "123456"),
        ([1, 3, 5, 2, 4, 0], "246351"),
    ]


# ==========================================
# 4. QUANTUM CIRCUIT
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
    for k in range(2):
        for i in range((NUM_QUBITS - 1) // 2):
            qml.CNOT(wires=[2*i+1, 2*i+2])

        for i in range(NUM_QUBITS // 2):
            qml.CNOT(wires=[2*i, 2*i+1])

    # Layer 3: Rz
    for i in range(NUM_QUBITS):
        qml.RZ(weights[i, 2], wires=i)

    # Layer 4: Rx
    for i in range(NUM_QUBITS):
        qml.RX(weights[i, 3], wires=i)

    return [qml.expval(qml.PauliZ(i)) for i in range(NUM_QUBITS)]


# ==========================================
# 5. QHAT MODEL IMPLEMENTATION
# ==========================================
class QHATQuantumClassifier(nn.Module):

    def __init__(self, num_tasks):
        super().__init__()

        self.num_tasks = num_tasks

        # Shared Quantum Parameters
        self.q_weights = nn.Parameter(torch.randn(NUM_QUBITS, 4))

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
            torch.randn(num_tasks, NUM_QUBITS, 4) * 0.01
        )

        # Separate task attention embeddings for both classical hidden layers
        self.e_fc1 = nn.Parameter(
            torch.randn(num_tasks, HIDDEN_DIM) * 0.01
        )

        self.e_fc2 = nn.Parameter(
            torch.randn(num_tasks, HIDDEN_DIM) * 0.01
        )

    def forward(self, x, dataset_idx, s=S_MAX):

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
def get_cumulative_attention(emb, previous_task_ids):

    # Task embeddings are indexed by dataset identity, not sequence position.
    # Therefore, collect the embeddings of the tasks actually trained before
    # the current task, including when the task sequence is shuffled.
    if len(previous_task_ids) == 0:
        return torch.zeros_like(emb[0])

    past_embs = emb[previous_task_ids]
    a_past = torch.sigmoid(S_MAX * past_embs)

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

    # Penalize the current task for consuming capacity not yet used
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
# 7. METRIC HELPERS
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
    epochs=EPOCHS,
    diagnostics=None,
    protection="gradient",
):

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
            f"| Sequence: {task_sequence} | Epochs: {epochs} <<<"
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

                # Equation 2: s scheduling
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


# ==========================================
# 9. PARAMETER GROWTH GRAPH (QHAT V2 STYLE)
# ==========================================
class QHATCapacityClassifier(nn.Module):
    """Additional variable-width capacity sweep.

    At hidden_dim == NUM_QUBITS, this uses the paper's direct quantum-output
    skips. Other widths use learned skip projections solely to make the
    supplementary width sweep dimensionally valid.
    """
    def __init__(self, num_tasks, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.num_tasks = num_tasks
        self.hidden_dim = hidden_dim

        self.q_weights = nn.Parameter(torch.randn(NUM_QUBITS, 4))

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
            torch.randn(num_tasks, NUM_QUBITS, 4) * 0.01
        )
        self.e_fc1 = nn.Parameter(
            torch.randn(num_tasks, hidden_dim) * 0.01
        )
        self.e_fc2 = nn.Parameter(
            torch.randn(num_tasks, hidden_dim) * 0.01
        )

    def forward(self, x, dataset_idx, s=S_MAX):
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
    epochs=EPOCHS
):
    """Train one variable-capacity model using the main QHAT training protocol."""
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



# ==========================================
# 11. NON-INVASIVE RESEARCH DIAGNOSTICS
# ==========================================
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
    return [('Quantum', model.q_weights, 1-aq),
            ('FC1', model.fc1.weight, (1-a1[:, None]).expand_as(model.fc1.weight)),
            ('FC1', model.fc1.bias, 1-a1),
            ('FC2', model.fc_hidden2.weight, 1-torch.minimum(a2[:, None], a1[None, :])),
            ('FC2', model.fc_hidden2.bias, 1-a2)]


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
                     'Order': ''.join(str(t+1) for t in order), 'Epochs': epochs}
        self.registered = sum(p.numel() for p in model.parameters())
        self.shared = sum(p.numel() for _, p, _ in protection_pairs(model, []))
        self.old_masks = {}

    @torch.no_grad()
    def start_stage(self, model, stage, task, pairs):
        self.stage = {**self.meta, 'Stage': stage+1, 'Task': task+1}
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
                self.slot_rows.append({**self.stage, 'Group': group, 'Slot': i+1, 'Attention': value})
        for group, a in now + [('All masks', torch.cat([a for _, a in now]))]:
            row = {**self.stage, 'Group': group, 'Mask slots': a.numel(),
                   'Remaining soft-mask mass': float((1-a).mean())}
            for threshold in THRESHOLDS:
                row[f'Saturation >= {threshold:.2f}'] = float((a>=threshold).float().mean())
                row[f'Saturated count >= {threshold:.2f}'] = int((a>=threshold).sum())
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
            net = cat([(p.detach()-v).double() for (_, p, _), v in zip(self.pairs, self.start)])
            # Coefficients are fixed across a stage because old embeddings are frozen.
            # A pre-stage coefficient of zero is exact protection, not merely saturation.
            for band, sel in [('All slots', torch.ones_like(before_mask, dtype=torch.bool)),
                              ('Exact zero', before_mask == 0),
                              ('Strongly protected', (before_mask > 0) & (before_mask <= .01)),
                              ('Partly protected', (before_mask > .01) & (before_mask < .99)),
                              ('Almost free', before_mask >= .99)]:
                count = int(sel.sum())
                rms = float((ss[sel].mean()/self.steps).sqrt()) if count else np.nan
                mean_abs = float(sa[sel].mean()/self.steps) if count else np.nan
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
            a = torch.cat([torch.sigmoid(S_MAX*e[t]).flatten() for e in (model.e_q, model.e_fc1, model.e_fc2)])
            if t in self.old_masks:
                drift = max(drift, float((a-self.old_masks[t]).abs().max()))
            else:
                self.old_masks[t] = a.clone()
        self.stage_rows.append({**self.stage, 'Seen ACC': acc, 'Seen F1': f1,
                                'Seen BA': recall, 'BWT': bwt, 'FWT': fwt,
                                'Current task ACC': current_acc, 'Old mask drift': drift,
                                'Registered parameters (preallocated)': self.registered,
                                'Shared parameters': self.shared,
                                'Requires-grad tensor slots': self.eligible,
                                'Task-eligible slots before shared masking': self.shared+58})

    def save_matrices(self, out, stem, run):
        labels = [f'Task {i+1}' for i in range(len(run[7]))]
        for name, mat in self.matrices.items():
            if name == 'accuracy':
                mat = np.vstack([self.initial, mat])
                idx = range(len(mat))
            else:
                idx = range(1, len(mat)+1)
            pd.DataFrame(mat, index=idx, columns=labels).to_csv(out/f'{stem}_{name}_matrix.csv', index_label='Stage')
        pd.DataFrame(run[8], columns=['Stage','Epoch','Evaluation ACC']).to_csv(out/f'{stem}_epochs.csv', index=False)


def publication_style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 10,
                         'axes.titlesize': 10, 'legend.fontsize': 8, 'lines.linewidth': 1.6,
                         'lines.markersize': 4, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'figure.facecolor': 'white'})


def finish_plot(fig, out, name, show=False):
    fig.tight_layout()
    for ext in ('png','pdf','svg'):
        fig.savefig(out/f'{name}.{ext}', dpi=600 if ext=='png' else 300, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def axes_style(ax, n=6, zero=True):
    ax.set_xticks(range(0 if zero else 1, n+1))
    ax.set_xlabel('Number of tasks learned')
    ax.grid(axis='y', alpha=.18, linewidth=.6)
    ax.set_axisbelow(True)


def draw_series(ax, x, y, sd, index, label, factor=1.):
    x,y,sd = np.asarray(x), np.asarray(y)*factor, np.asarray(sd)*factor
    c = PALETTE[index % len(PALETTE)]
    ax.plot(x,y,color=c,marker=MARKERS[index%len(MARKERS)],linestyle=STYLES[index%len(STYLES)],label=label)
    if np.isfinite(sd).any():
        ax.fill_between(x,y-sd,y+sd,color=c,alpha=.12,linewidth=0)


def generate_parameter_growth_graph(num_tasks, out, show=False):
    # Counts refer to separately instantiated model sizes, not dynamic allocations.
    rows=[]
    for t in range(1,num_tasks+1):
        total=140+58*t
        rows.append({'Tasks':t,'Total registered parameters':total,'Shared parameters':140,
                     'Shared quantum parameters':28,'Task-specific parameters':58*t,
                     'Task-specific attention':42*t,'Task-specific heads':16*t})
    df=pd.DataFrame(rows)
    df.to_csv(out/'qhat_parameter_growth.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.8,3.7))
    for i,col in enumerate(['Total registered parameters','Task-specific parameters','Shared parameters','Shared quantum parameters']):
        draw_series(ax,df.Tasks,df[col],np.zeros(len(df)),i,col)
    axes_style(ax,num_tasks,False); ax.set_ylabel('Registered scalar parameters'); ax.set_ylim(bottom=0)
    ax.legend(loc='upper left',frameon=False,ncol=2)
    ax.set_title('QHAT parameter scaling (+58 learned parameters/task)')
    finish_plot(fig,out,'qhat_parameter_growth',show)
    print('\nPARAMETER SCALING (separate model sizes)\n'+df.to_string(index=False))
    return df


def metric_row(run):
    a,b,w,f,p,r=run[:6]
    return dict(zip(METRICS,[a,f,p,r,b,w]))


def table(rows, key, out, stem):
    df=pd.DataFrame(rows)
    df.loc[len(df)]={key:'average',**df[METRICS].mean().to_dict()}
    df.to_csv(out/f'{stem}.csv',index=False)
    print('\n'+stem+'\n'+df.to_string(index=False,float_format=lambda v:f'{v:.4f}'))


def diagnostic_figures(loggers, out, show=False):
    mask=pd.DataFrame([r for d in loggers for r in d.mask_rows]); upd=pd.DataFrame([r for d in loggers for r in d.update_rows])
    slots=pd.DataFrame([r for d in loggers for r in d.slot_rows]); stages=pd.DataFrame([r for d in loggers for r in d.stage_rows])
    for name,df in [('mask_diagnostics',mask),('update_diagnostics',upd),('cumulative_masks',slots),('stage_diagnostics',stages)]:
        df.to_csv(out/f'qhat_{name}.csv',index=False)
    # Canonical paired seeds only; exclude canonical single run and shuffled tables.
    a=mask[mask.Protocol=='canonical-paired']; b=upd[upd.Protocol=='canonical-paired']; c=stages[stages.Protocol=='canonical-paired']
    if a.empty: return
    group_keys=['Mode','Stage','Group']
    a.groupby(group_keys)[['Remaining soft-mask mass',*[f'Saturation >= {t:.2f}' for t in THRESHOLDS]]].agg(['mean','std','count']).to_csv(out/'qhat_mask_summary.csv')
    b.groupby(group_keys+['Band'])[['Pre-stage nominal update mass','Post-stage nominal update mass','Actual step RMS','Stage net RMS','Slots']].agg(['mean','std','count']).to_csv(out/'qhat_update_summary.csv')
    c.groupby(['Mode','Stage'])[['Seen ACC','Seen F1','Seen BA','Current task ACC','BWT','FWT']].agg(['mean','std','count']).to_csv(out/'qhat_capacity_summary.csv')
    orig=b[(b.Mode=='gradient')&(b.Band=='All slots')]
    fig,ax=plt.subplots(figsize=(6.8,3.6))
    for i,g in enumerate(['Quantum','FC1','FC2','All shared']):
        z=orig[orig.Group==g].groupby('Stage')['Post-stage nominal update mass'].agg(['mean','std'])
        draw_series(ax,z.index,z['mean'],z['std'],i,g,100)
    axes_style(ax,6,False);ax.set_ylim(0,100);ax.set_ylabel('Remaining nominal update mass (%)');ax.legend(frameon=False,ncol=2)
    ax.set_title('QHAT nominal protection after each task (mean ± SD)')
    finish_plot(fig,out,'qhat_update_flexibility',show)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.6))
    for ax,col,label in zip(axes,['Actual step RMS','Stage net RMS'],['Actual step RMS (per scalar)','Stage net displacement RMS']):
        for i,g in enumerate(['Quantum','FC1','FC2','All shared']):
            z=orig[orig.Group==g].groupby('Stage')[col].agg(['mean','std'])
            draw_series(ax,z.index,z['mean'],z['std'],i,g)
        axes_style(ax,6,False);ax.set_ylabel(label); ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False);finish_plot(fig,out,'qhat_actual_parameter_updates',show)
    fig,axes=plt.subplots(1,3,figsize=(7.4,3.2),sharey=True)
    for ax,t in zip(axes,THRESHOLDS):
        for i,g in enumerate(['Quantum','FC1','FC2','All masks']):
            z=a[(a.Mode=='gradient')&(a.Group==g)].groupby('Stage')[f'Saturation >= {t:.2f}'].agg(['mean','std'])
            draw_series(ax,z.index,z['mean'],z['std'],i,g,100)
        axes_style(ax,6,False);ax.set_xlabel('Tasks learned');ax.set_ylim(0,100);ax.set_title(f'Attention ≥ {t:.2f}')
    axes[0].set_ylabel('Saturated mask slots (%)');axes[-1].legend(frameon=False,loc='best')
    finish_plot(fig,out,'qhat_mask_saturation',show)
    # Average cumulative masks over seeds, not a synthetic representative run.
    hs=slots[(slots.Protocol=='canonical-paired')&(slots.Mode=='gradient')]
    mats=[hs[hs.Group==g].pivot_table(index='Stage',columns='Slot',values='Attention',aggfunc='mean').to_numpy() for g in ['Quantum','FC1','FC2']]
    fig,ax=plt.subplots(figsize=(7.2,3.1)); im=ax.imshow(np.concatenate(mats,axis=1),aspect='auto',vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
    ax.axvline(27.5,color='white',lw=1);ax.axvline(34.5,color='white',lw=1)
    ax.set_xticks([13.5,31,38],['Quantum (28)','FC1 (7)','FC2 (7)']);ax.set_yticks(range(6),range(1,7));ax.set_ylabel('Tasks learned');ax.set_title('Mean cumulative attention (canonical order)')
    fig.colorbar(im,ax=ax,label='Attention',fraction=.035,pad=.03);finish_plot(fig,out,'qhat_mask_heatmap',show)
    # Direct test of the Adam issue: realized updates in mask bands, and matched update-only control.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.6))
    for i,mode in enumerate(c.Mode.unique()):
        name='Gradient-gated QHAT' if mode=='gradient' else 'Update-gated QHAT'
        z=c[c.Mode==mode].groupby('Stage')['Seen ACC'].agg(['mean','std']);draw_series(axes[0],z.index,z['mean'],z['std'],i,name,100)
        z=b[(b.Mode==mode)&(b.Group=='Quantum')&(b.Band=='Strongly protected')].groupby('Stage')['Actual step RMS'].agg(['mean','std']);draw_series(axes[1],z.index,z['mean'],z['std'],i,name)
    for ax in axes: axes_style(ax,6,False);ax.legend(frameon=False)
    axes[0].set_ylim(0,100);axes[0].set_ylabel('Seen-task accuracy (%)');axes[1].set_ylim(bottom=0);axes[1].set_ylabel('Quantum update RMS (0 < mask ≤ .01)')
    finish_plot(fig,out,'qhat_protection_control',show)


def width_sweep(tasks,n,seeds,epochs,out,show):
    rows=[]; stages=[]
    for width in [4,7,16,32]:
        # Count without instantiating models, no extra RNG use.
        shared=28+8*width+(width*width+width)+(0 if width==7 else 14*width)
        count=shared+n*(28+2*width+2*(width+1))
        for seed in seeds:
            run=run_qhat_capacity_experiment(seed,list(range(n)),tasks,n,width,False,epochs)
            rows.append({'Hidden width':width,'Mask positions':28+2*width,'Registered parameters':count,'Seed':seed,**metric_row(run)})
            for i in range(n):
                stages.append({'Hidden width':width,'Seed':seed,'Stage':i+1,'Seen ACC':float(run[6][i,:i+1].mean())})
    df=pd.DataFrame(rows); ss=pd.DataFrame(stages);df.to_csv(out/'qhat_width_per_seed.csv',index=False);ss.to_csv(out/'qhat_width_stage_per_seed.csv',index=False)
    summary=df.groupby(['Hidden width','Mask positions','Registered parameters'])[METRICS].agg(['mean','std']);summary.to_csv(out/'qhat_width_summary.csv');print('\nHIDDEN-WIDTH SENSITIVITY\n'+summary.to_string())
    fig,ax=plt.subplots(figsize=(6.8,3.7))
    for i,w in enumerate([4,7,16,32]):
        z=ss[ss['Hidden width']==w].groupby('Stage')['Seen ACC'].agg(['mean','std']);draw_series(ax,z.index,z['mean'],z['std'],i,f'H={w}',100)
    axes_style(ax,n,False);ax.set_ylim(0,100);ax.set_ylabel('Seen-task accuracy (%)');ax.set_title('QHAT hidden-width and attention-size sensitivity');ax.legend(frameon=False,ncol=2)
    finish_plot(fig,out,'qhat_masking_capacity_empirical',show)
    fig,ax=plt.subplots(figsize=(6.8,3.7))
    for i,w in enumerate([4,7,16,32]):
        z=ss[ss['Hidden width']==w].groupby('Stage')['Seen ACC'].agg(['mean','std']);draw_series(ax,z.index,z['mean'],z['std'],i,f'H={w}',100)
    axes_style(ax,n,False);ax.set_ylabel('Seen-task accuracy (%)');ax.set_title('Hidden-width sensitivity (expanded vertical scale)');ax.legend(frameon=False,ncol=2)
    finish_plot(fig,out,'qhat_width_zoom',show)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('Data/malaya_qhat_tasks.npz'))
    p.add_argument('--output',type=Path,default=Path('qhat_research_diagnostics'))
    p.add_argument('--eval-split',choices=['test','validation'],default='test')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--epochs',type=int,default=EPOCHS)
    p.add_argument('--sequence-epochs',type=int,default=2)
    p.add_argument('--threads',type=int,default=os.cpu_count() or 1)
    p.add_argument('--skip-update-control',action='store_true')
    p.add_argument('--skip-width-sweep',action='store_true')
    p.add_argument('--normal-only',action='store_true',help='Run original baseline diagnostics without the new three-graph study')
    p.add_argument('--show',action='store_true')
    args=p.parse_args()
    if min(args.epochs,args.sequence_epochs,args.threads)<1 or len(set(args.seeds))!=len(args.seeds): p.error('Invalid epochs, threads or repeated seeds')
    torch.set_num_threads(args.threads)
    out=args.output/args.eval_split;out.mkdir(parents=True,exist_ok=True);publication_style()
    if (out/'configuration.json').exists(): p.error(f'Output exists: {out}. Choose a new --output directory to prevent mixed runs.')
    tasks=strict_load(args.data,args.eval_split);n=len(tasks)
    config={**vars(args),'data':str(args.data.resolve()),'output':str(out.resolve()),'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'qubits':NUM_QUBITS,'hidden_dim':HIDDEN_DIM,'lr':LR,'batch_size':BATCH_SIZE,'s_max':S_MAX,'c_reg':C_REG,
            'torch':torch.__version__,'pennylane':qml.__version__,'numpy':np.__version__,'mode_control':'update-only gating; original FC2 protection map unchanged','canonical_order':'123456','table1_order':'234561'}
    (out/'configuration.json').write_text(json.dumps(config,indent=2))
    loggers=[]; cache={}; run_rows=[]
    def execute(seed,order,epochs,protocol,stem,mode='gradient',verbose=False):
        d=ResearchDiagnostics(protocol); start=time.perf_counter()
        r=run_qhat_experiment(seed,order,tasks,n,verbose,epochs,d,mode)
        d.save_matrices(out,stem,r);loggers.append(d)
        run_rows.append({**d.meta,**metric_row(r),'Run seconds (training + evaluation + diagnostics)':time.perf_counter()-start})
        return r
    canonical=list(range(n)); shifted=list(range(1,n))+[0]
    canonical_runs=[]
    for seed in args.seeds:
        r=execute(seed,canonical,args.epochs,'canonical-paired',f'canonical_seed{seed}',verbose=(seed==24));canonical_runs.append(r);cache[seed]=r
    r=cache[24] if 24 in cache else execute(24,canonical,args.epochs,'canonical-single','canonical_seed24',verbose=True)
    fig,ax=plt.subplots(figsize=(6.8,3.7))
    for i in range(n): draw_series(ax,range(n+1),np.r_[r[7][i],r[6][:,i]],np.zeros(n+1),i,f'Task {i+1}',100)
    axes_style(ax,n);ax.set_ylabel('Task accuracy (%)');ax.set_ylim(0,100);ax.legend(frameon=False,ncol=3);ax.set_title('QHAT task-wise accuracy (seed 24, order 123456)');finish_plot(fig,out,'qhat_learning_curve',args.show)
    rows=[]
    for seed in args.seeds:
        r=execute(seed,shifted,args.epochs,'table1',f'table1_seed{seed}');rows.append({'Seed':str(seed),**metric_row(r)})
    table(rows,'Seed',out,'table1')
    rows=[]
    for seq,name in build_sequence_list(n):
        r=execute(24,seq,args.sequence_epochs,'table2',f'table2_{name}');rows.append({'Task Sequence':name,**metric_row(r)})
    table(rows,'Task Sequence',out,'table2')
    if not args.skip_update_control:
        for seed in args.seeds:
            execute(seed,canonical,args.epochs,'canonical-paired',f'update_canonical_seed{seed}',mode='update')
    pd.DataFrame(run_rows).to_csv(out/'qhat_run_metrics.csv',index=False)
    generate_parameter_growth_graph(n,out,args.show)
    diagnostic_figures(loggers,out,args.show)
    if not args.skip_width_sweep: width_sweep(tasks,n,args.seeds,args.epochs,out,args.show)
    graph_parameter_count_vs_mask_positions(out, args.show)
    print(f'\nAll outputs: {out.resolve()}')
    if not args.normal_only:
        run_three_graphs(tasks,args.seeds,args.epochs,out/'three_graphs'/'123456',args.show,
                         data_path=args.data,eval_split=args.eval_split,order=canonical,threads=args.threads)


# ======================================================================
# 12. OPTIONAL CONTROLLED QUANTUM CAPACITY STUDY (separate from baseline)
# ======================================================================
# No original training, metric, data or graph functions are overwritten.
# Run using --capacity-study-only. Default CLI is the original main().
# A stress intervention tests causal effects of imposed protection; it is
# NOT evidence that unmodified QHAT naturally reaches that protection level.
STUDY_BUDGETS = (7, 14, 21, 28)
STUDY_LOCKS = (0, 7, 14, 21, 28)


def study_slot_order(seed):
    """Nested, seed-paired selection: each group of seven spans all wires.
    Dedicated RNG leaves original parameter and training RNG unchanged.
    """
    gen = torch.Generator().manual_seed(int(seed) + 700001)
    per_wire = torch.stack([torch.randperm(4, generator=gen) for _ in range(NUM_QUBITS)])
    return (4 * torch.arange(NUM_QUBITS)[:, None] + per_wire).T.flatten()


class QHATBudgetStudy(QHATQuantumClassifier):
    """Same seven-qubit circuit and head. Only selected quantum angles and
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

    def effective_angles(self, task, s=S_MAX):
        return torch.where(self.allowed, self.q_weights * torch.sigmoid(s*self.e_q[task]), self.fixed_angles)

    def forward(self, x, dataset_idx, s=S_MAX):
        if x.ndim == 1:
            x = x.unsqueeze(0)
        out = quantum_circuit(x.to(dtype=torch.float32, device='cpu'), self.effective_angles(dataset_idx, s))
        if isinstance(out, (list, tuple)):
            z = (torch.stack(out, dim=1).float() if out[0].ndim == 1
                 else torch.stack(out, dim=0).unsqueeze(0).float())
        else:
            z = out.float() if out.ndim == 2 else out.unsqueeze(0).float()
        z = z.to(x.device)
        h1 = self.relu(self.fc1(z)) * torch.sigmoid(s*self.e_fc1[dataset_idx]) + z
        h2 = self.relu(self.fc_hidden2(h1)) * torch.sigmoid(s*self.e_fc2[dataset_idx]) + z
        return self.fc2[dataset_idx](h2)


def study_capacity_loss(model, task, seen, s):
    """Original capacity penalty, excluding unavailable quantum mask slots."""
    if bool(model.allowed.all()):
        return compute_capacity_loss(model, task, seen, s)
    a = [torch.sigmoid(s*model.e_q[task])[model.allowed],
         torch.sigmoid(s*model.e_fc1[task]), torch.sigmoid(s*model.e_fc2[task])]
    prev = [get_cumulative_attention(model.e_q, seen)[model.allowed].detach(),
            get_cumulative_attention(model.e_fc1, seen).detach(),
            get_cumulative_attention(model.e_fc2, seen).detach()]
    free = [1-p for p in prev]
    den = sum(f.sum() for f in free)
    return sum((v*f).sum() for v,f in zip(a,free))/den if den.item()>0 else a[0].sum()*0


@torch.no_grad()
def study_update_pairs(model, seen, mode, imposed):
    """Use the original protection map, applied to actual Adam updates.
    'ungated' removes cumulative shared-update gating, NOT forward attention.
    Stress sets selected quantum protection coefficients to zero after task 1;
    it does not overwrite learned forward masks, embeddings or old predictions.
    """
    pairs=[]
    for group,p,m in protection_pairs(model,seen):
        m = torch.ones_like(p) if mode=='ungated' else m.clone()
        if group=='Quantum':
            m = m * model.allowed
            if seen:
                m = m.masked_fill(imposed,0.)
        pairs.append((group,p,m))
    return pairs


def run_quantum_capacity_study(tasks, seed, order, epochs, budget=28, mode='update', locks=0):
    if budget not in STUDY_BUDGETS or mode not in ('update','ungated') or locks not in STUDY_LOCKS:
        raise ValueError('Invalid study configuration')
    if locks and (budget!=28 or mode!='update'):
        raise ValueError('Stress intervention requires full budget and update gating')
    n=len(tasks); order=validate_task_sequence(order,n)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True,warn_only=True)
    slots=study_slot_order(seed)
    model=QHATBudgetStudy(n,budget,slots).to(device)
    imposed=torch.zeros(28,dtype=torch.bool); imposed[slots[:locks]]=True; imposed=imposed.reshape(7,4)
    study='stress' if locks else 'budget'
    initial=np.array([evaluate_model_on_task(model,t,tasks)[0] for t in range(n)])
    matrix=np.empty((n,n,4)); rows=[]; masks=[]
    base_meta={'Seed':seed,'Order':''.join(str(t+1) for t in order),'Epochs':epochs,
               'Quantum budget':budget,'Protection':mode,'Imposed locks':locks,
               'Registered parameters':sum(p.numel() for p in model.parameters()),
               'Task-eligible scalar slots before protection': 112+budget+14+budget+16}
    loss_fn=nn.CrossEntropyLoss()
    for stage,t in enumerate(order):
        seen=order[:stage]; x,y=tasks[t][0]
        for i,head in enumerate(model.fc2):
            head.requires_grad_(i==t)
        optimizer=optim.Adam(filter(lambda p:p.requires_grad,model.parameters()),lr=LR)
        pairs=study_update_pairs(model,seen,mode,imposed)
        qmask=pairs[0][2]; allowed=model.allowed
        oldq=model.q_weights.detach().clone(); olde=model.e_q.detach().clone()
        old_fc_masks=[e.detach().clone() for e in (model.e_fc1,model.e_fc2)]
        with torch.no_grad():
            oldangles=model.effective_angles(t).clone()
            natural_pre=get_cumulative_attention(model.e_q,seen)[allowed]
        sq=torch.zeros_like(oldq,dtype=torch.float64); steps=0
        batches=math.ceil(len(y)/BATCH_SIZE)
        before_acc=initial[t] if stage==0 else matrix[stage-1,t,0]
        before_f1=evaluate_model_on_task(model,t,tasks)[3] if stage==0 else matrix[stage-1,t,3]
        for ep in range(epochs):
            model.train()
            for b,ix in enumerate(torch.randperm(len(y)).split(BATCH_SIZE)):
                s=S_MAX if batches<=1 else 1/S_MAX+(S_MAX-1/S_MAX)*b/(batches-1)
                optimizer.zero_grad()
                loss=loss_fn(model(x[ix],t,s),y[ix])+C_REG*study_capacity_loss(model,t,seen,s)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite study loss')
                loss.backward()
                with torch.no_grad():
                    for e in (model.e_q,model.e_fc1,model.e_fc2):
                        if e.grad is not None:
                            keep=torch.zeros_like(e.grad);keep[t]=1
                            e.grad.mul_(keep)
                    if model.e_q.grad is not None: model.e_q.grad.mul_(allowed)
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise FloatingPointError('Nonfinite study gradient')
                    snapshots=[p.detach().clone() for _,p,_ in pairs]
                optimizer.step()
                with torch.no_grad():
                    for (_,p,m),old in zip(pairs,snapshots):
                        # Do not recompute p when all coefficients are one.
                        if not bool((m==1).all()): p.copy_(torch.where(m==1,p,old+m*(p-old)))
                    delta=model.q_weights.detach()-snapshots[0]
                    if bool((delta[qmask==0]!=0).any()): raise RuntimeError('Locked angle moved')
                    sq.add_(delta.double().square());steps+=1
        with torch.no_grad():
            if bool((model.q_weights[~allowed]!=oldq[~allowed]).any()): raise RuntimeError('Excluded quantum weight changed')
            if bool((model.e_q[:,~allowed]!=olde[:,~allowed]).any()): raise RuntimeError('Excluded mask coefficient changed')
            if seen:
                if not torch.equal(model.e_q[seen],olde[seen]): raise RuntimeError('Old quantum masks changed')
                for e,old in zip((model.e_fc1,model.e_fc2),old_fc_masks):
                    if not torch.equal(e[seen],old[seen]): raise RuntimeError('Old classical masks changed')
            natural_post=get_cumulative_attention(model.e_q,order[:stage+1])[allowed]
            nominal_post=study_update_pairs(model,order[:stage+1],mode,imposed)[0][2][allowed]
            qeff=qmask[allowed]
            for j in range(28):
                masks.append({**base_meta,'Stage':stage+1,'Task':t+1,'Slot':j+1,
                              'Eligible':bool(allowed.flatten()[j]),'Imposed at this stage':bool(stage and imposed.flatten()[j]),
                              'Natural cumulative attention':float(get_cumulative_attention(model.e_q,order[:stage+1]).flatten()[j]) if allowed.flatten()[j] else np.nan,
                              'Applied pre-stage update coefficient':float(qmask.flatten()[j])})
            def rms(sel):
                return float((sq[sel].mean()/steps).sqrt()) if bool(sel.any()) else np.nan
            row={**base_meta,'Stage':stage+1,'Task':t+1,
                 'Natural pre free mass (slots)':float((1-natural_pre).sum()),
                 'Natural post free mass (slots)':float((1-natural_post).sum()),
                 'Natural post saturated count':int((natural_post>=.99).sum()),
                 'Natural post saturation fraction':float((natural_post>=.99).float().mean()),
                 'Applied free mass (slots)':float(qeff.sum()),
                 'Applied free fraction':float(qeff.mean()),
                 'Applied exact locked count':int((qeff==0).sum()),
                 'Applied near-locked count':int((qeff<=.01).sum()),
                 'Next-stage applied free mass (slots)':float(nominal_post.sum()),
                 'Quantum actual step RMS (all 28)':rms(torch.ones_like(allowed)),
                 'Quantum actual step RMS (eligible)':rms(allowed),
                 'Quantum actual step RMS (unlocked)':rms(allowed & (qmask>0)),
                 'Quantum actual step RMS (exact locked eligible)':rms(allowed & (qmask==0)),
                 'Quantum stage net RMS (all 28)':float((model.q_weights-oldq).square().mean().sqrt()),
                 'Effective current-task angle net RMS':float((model.effective_angles(t)-oldangles).square().mean().sqrt()),
                 'Current mask coefficient net RMS':float((model.e_q[t][allowed]-olde[t][allowed]).square().mean().sqrt()),
                 'Actual imposed locks':locks if stage else 0,
                 'Train steps':steps}
        for d in range(n): matrix[stage,d]=evaluate_model_on_task(model,d,tasks)
        idx=order[:stage+1]
        row.update({'Current ACC':matrix[stage,t,0],'Current F1':matrix[stage,t,3],
                    'Current BA':matrix[stage,t,2], 'Current ACC gain':matrix[stage,t,0]-before_acc,
                    'Current F1 gain':matrix[stage,t,3]-before_f1,
                    'Seen ACC':matrix[stage,idx,0].mean(),'Seen F1':matrix[stage,idx,3].mean(),
                    'Seen BA':matrix[stage,idx,2].mean(),
                    'BWT':np.mean([matrix[stage,k,0]-matrix[j,k,0] for j,k in enumerate(seen)]) if seen else 0.,
                    'FWT':np.mean([matrix[j-1,k,0]-initial[k] for j,k in enumerate(idx) if j]) if seen else 0.})
        rows.append(row)
    last=rows[-1]
    summary={**base_meta,'Avg ACC':last['Seen ACC'],'F1-Score':last['Seen F1'],
             'Precision':matrix[-1,:,1].mean(),'Recall':last['Seen BA'],'BWT':last['BWT'],'FWT':last['FWT'],
             'Mean new-task ACC (stages 2+)':np.mean([r['Current ACC'] for r in rows[1:]]),
             'Mean new-task F1 (stages 2+)':np.mean([r['Current F1'] for r in rows[1:]]),
             'Forgetting':np.mean([matrix[j:,k,0].max()-matrix[-1,k,0] for j,k in enumerate(order[:-1])])}
    return summary,rows,masks,matrix,initial


def capacity_study_figures(df,summary,out,show=False):
    """Measured values only; uncertainty is across matched seeds."""
    def plot(ax,data,x,col,group,value,idx,label,factor=1.):
        z=data[data[group]==value].groupby(x)[col].agg(['mean','std']).sort_index()
        draw_series(ax,z.index,z['mean'],z['std'],idx,label,factor)
    natural=df[(df['Protection']=='update')&(df['Imposed locks']==0)]
    stress=df[(df['Protection']=='update')&(df['Quantum budget']==28)]
    # Figure 1: natural capacity is a count, not a percentage of unequal budgets.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.6))
    for i,b in enumerate(STUDY_BUDGETS):
        plot(axes[0],natural,'Stage','Natural post free mass (slots)','Quantum budget',b,i,f'{b} slots')
        plot(axes[1],natural,'Stage','Natural post saturation fraction','Quantum budget',b,i,f'{b} slots',100)
    for ax in axes: axes_style(ax,6,False)
    axes[0].set_ylabel('Natural remaining soft-mask mass (slots)');axes[0].set_ylim(0,28.5)
    axes[1].set_ylabel('Naturally saturated slots (%)');axes[1].set_ylim(0,100);axes[1].legend(frameon=False)
    axes[0].set_title('(a) Absolute remaining capacity');axes[1].set_title('(b) Attention ≥ 0.99')
    finish_plot(fig,out,'study_01_natural_mask_capacity',show)
    # Figure 2: imposed restriction, realized optimizer steps and effective angle movement.
    fig,axes=plt.subplots(1,3,figsize=(9.8,3.6))
    for i,k in enumerate(STUDY_LOCKS):
        label=f'{k}/28 imposed locks'
        plot(axes[0],stress,'Stage','Applied free fraction','Imposed locks',k,i,label,100)
        plot(axes[1],stress,'Stage','Quantum actual step RMS (all 28)','Imposed locks',k,i,label)
        plot(axes[2],stress,'Stage','Effective current-task angle net RMS','Imposed locks',k,i,label)
    for ax in axes: axes_style(ax,6,False);ax.set_ylim(bottom=0)
    axes[0].set_ylim(0,100);axes[0].set_ylabel('Applied quantum update mass (%)');axes[0].set_title('(a) Imposed restriction')
    axes[1].set_ylabel('Shared quantum step RMS');axes[1].set_title('(b) Actual shared updates')
    axes[2].set_ylabel('Effective angle net RMS');axes[2].set_title('(c) Task-angle adaptation');axes[2].legend(frameon=False,fontsize=7)
    finish_plot(fig,out,'study_02_controlled_trainable_restriction',show)
    # Figure 3: model capacity vs protection effect, under identical angle budget.
    ss=summary[summary['Imposed locks']==0]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.6))
    for i,m in enumerate(('ungated','update')):
        label='No cumulative update gating' if m=='ungated' else 'Update-gated QHAT'
        plot(axes[0],ss,'Quantum budget','Mean new-task F1 (stages 2+)','Protection',m,i,label,100)
        plot(axes[1],ss,'Quantum budget','F1-Score','Protection',m,i,label,100)
    for ax in axes:
        ax.set_xticks(STUDY_BUDGETS);ax.set_xlabel('Eligible quantum mask/weight slots');ax.set_ylim(0,100);ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Mean new-task macro-F1 (%)');axes[0].set_title('(a) Subsequent-task learning')
    axes[1].set_ylabel('Final mean macro-F1 (%)');axes[1].set_title('(b) All-task performance');axes[1].legend(frameon=False,fontsize=7)
    finish_plot(fig,out,'study_03_budget_and_protection_performance',show)
    # Figure 4: paired stress effects; zero is the natural update-gated control.
    keys=['Seed','Order','Epochs','Stage','Task']
    cols=['Current F1','Current ACC','Seen F1','Seen ACC','BWT']
    ref=stress[stress['Imposed locks']==0][keys+cols].rename(columns={v:v+' reference' for v in cols})
    paired=stress.merge(ref,on=keys,validate='many_to_one')
    for v in cols: paired[v+' delta']=paired[v]-paired[v+' reference']
    paired.to_csv(out/'study_stress_paired_stage_differences.csv',index=False)
    later=paired[paired.Stage>1].groupby(['Seed','Order','Epochs','Imposed locks'],as_index=False)[[v+' delta' for v in cols]].mean()
    later.to_csv(out/'study_stress_paired_per_seed.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.6))
    for i,k in enumerate(STUDY_LOCKS):
        plot(axes[0],paired,'Stage','Current F1 delta','Imposed locks',k,i,f'{k}/28',100)
    for i,col in enumerate(('Current F1 delta','Seen F1 delta')):
        z=later.groupby('Imposed locks')[col].agg(['mean','std'])
        draw_series(axes[1],100*z.index.to_numpy()/28,z['mean'],z['std'],i,col.replace(' delta',''),100)
    axes_style(axes[0],6,False);axes[0].set_ylabel('New-task macro-F1 change (pp)');axes[0].set_title('(a) Paired stage effects');axes[0].legend(frameon=False,fontsize=7,ncol=2)
    axes[1].set_xticks([0,25,50,75,100]);axes[1].set_xlabel('Imposed quantum locks (%)');axes[1].set_ylabel('Mean change, stages 2–6 (pp)');axes[1].set_title('(b) Paired dose response');axes[1].legend(frameon=False)
    for ax in axes: ax.axhline(0,color='0.3',lw=.8);ax.grid(axis='y',alpha=.18)
    finish_plot(fig,out,'study_04_causal_protection_stress',show)
    # Figure 5: actual natural cumulative mask heatmaps, one per seed, at full budget.
    # The per-slot CSV also supports independent threshold checks.
    # Matched budget contrast (same forward architecture and eligible slots).
    keys=['Seed','Order','Epochs','Quantum budget']
    metrics=['Avg ACC','F1-Score','BWT','FWT','Mean new-task F1 (stages 2+)']
    a=ss[ss.Protection=='update'][keys+metrics]
    b=ss[ss.Protection=='ungated'][keys+metrics].rename(columns={v:v+' ungated' for v in metrics})
    pairs=a.merge(b,on=keys,validate='one_to_one')
    for v in metrics:pairs[v+' delta']=pairs[v]-pairs[v+' ungated']
    pairs.to_csv(out/'study_budget_paired_differences.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.5,3.6))
    for i,col in enumerate(('Mean new-task F1 (stages 2+) delta','F1-Score delta')):
        z=pairs.groupby('Quantum budget')[col].agg(['mean','std'])
        draw_series(ax,z.index,z['mean'],z['std'],i,('New-task macro-F1' if i==0 else 'Final macro-F1'),100)
    ax.axhline(0,color='0.3',lw=.8);ax.set_xticks(STUDY_BUDGETS);ax.set_xlabel('Eligible quantum mask/weight slots');ax.set_ylabel('Gated − ungated (percentage points)');ax.grid(axis='y',alpha=.18);ax.legend(frameon=False);ax.set_title('Paired effect of cumulative update protection')
    finish_plot(fig,out,'study_05_budget_matched_protection_gap',show)


def capacity_study_main(argv):
    p=argparse.ArgumentParser(description='Separate QHAT capacity and protection study')
    p.add_argument('--data',type=Path,default=Path('Data/malaya_qhat_tasks.npz'))
    p.add_argument('--output',type=Path,default=Path('qhat_quantum_capacity_study'))
    p.add_argument('--eval-split',choices=['validation','test'],default='validation')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--epochs',type=int,default=EPOCHS)
    p.add_argument('--threads',type=int,default=os.cpu_count() or 1)
    p.add_argument('--order',choices=['123456','234561','321456','436251','246351'],default='123456')
    p.add_argument('--show',action='store_true')
    args=p.parse_args(argv)
    if min(args.epochs,args.threads)<1 or len(set(args.seeds))!=len(args.seeds):p.error('Invalid configuration')
    torch.set_num_threads(args.threads);publication_style()
    out=args.output/args.eval_split/args.order
    if out.exists() and any(out.iterdir()):p.error(f'Output already exists: {out}; use a fresh --output')
    out.mkdir(parents=True,exist_ok=True)
    tasks=strict_load(args.data,args.eval_split);order=[int(c)-1 for c in args.order]
    config={**vars(args),'data':str(args.data.resolve()),'output':str(out.resolve()),'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'torch':torch.__version__,'pennylane':qml.__version__,
            'budgets':STUDY_BUDGETS,'imposed_locks':STUDY_LOCKS,'lr':LR,'batch_size':BATCH_SIZE,'s_max':S_MAX,'c_reg':C_REG,
            'saturation_threshold':.99,'stress_starts_stage':2,'frozen_angles':'half initial shared angle, task independent',
            'warning':'Stress is an intervention, not natural exhaustion. Original metrics and default experiment untouched.'}
    (out/'study_configuration.json').write_text(json.dumps(config,indent=2))
    graph_parameter_count_vs_mask_positions(out, args.show)
    all_rows=[];all_masks=[];all_summary=[]
    configs=[(b,m,0) for b in STUDY_BUDGETS for m in ('update','ungated')]+[(28,'update',k) for k in STUDY_LOCKS if k]
    for seed in args.seeds:
        for budget,mode,locks in configs:
            started=time.perf_counter()
            s,rows,masks,mat,initial=run_quantum_capacity_study(tasks,seed,order,args.epochs,budget,mode,locks)
            s['Run seconds']=time.perf_counter()-started
            all_summary.append(s);all_rows.extend(rows);all_masks.extend(masks)
            stem=f'budget{budget}_{mode}_locks{locks}_seed{seed}'
            for i,name in enumerate(('accuracy','macro_precision','macro_recall','macro_f1')):
                arr=np.vstack([initial,mat[:,:,i]]) if i==0 else mat[:,:,i]
                pd.DataFrame(arr,columns=[f'Task {j+1}' for j in range(6)],index=range(0 if i==0 else 1,7)).to_csv(out/f'{stem}_{name}_matrix.csv',index_label='Stage')
            # Persist completed runs to enable inspection even if a later run fails.
            pd.DataFrame(all_summary).to_csv(out/'study_run_metrics.csv',index=False)
            pd.DataFrame(all_rows).to_csv(out/'study_stage_diagnostics.csv',index=False)
            pd.DataFrame(all_masks).to_csv(out/'study_quantum_masks.csv',index=False)
            print(f'{stem}: ACC={s["Avg ACC"]:.4f} F1={s["F1-Score"]:.4f} BWT={s["BWT"]:.4f} FWT={s["FWT"]:.4f}',flush=True)
    df=pd.DataFrame(all_rows);summary=pd.DataFrame(all_summary)
    summary.groupby(['Quantum budget','Protection','Imposed locks'])[METRICS+['Mean new-task F1 (stages 2+)','Forgetting']].agg(['mean','std','count']).to_csv(out/'study_summary.csv')
    capacity_study_figures(df,summary,out,args.show)
    graph_natural_mask_capacity(df, out, args.show)
    graph_controlled_restriction(df, out, args.show)
    print(f'Capacity study outputs: {out.resolve()}')


# ======================================================================
# 13. THREE REQUESTED PUBLICATION FIGURES (additive, measured data only)
# ======================================================================
# Graph 1 uses exact model counts; graphs 2 and 3 reuse the independent
# capacity-study runs, with no changes to training or evaluation matrices.


def graph_parameter_count_vs_mask_positions(out, show=False):
    """Count real instantiated models, without advancing the training RNG."""
    rows = []
    expected = {4: (412, 36), 7: (488, 42), 16: (1216, 60), 32: (2736, 92)}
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
    df.to_csv(out/'graph_01_parameter_count_vs_mask_positions.csv', index=False)
    # Use the requested scatter plot with a linear numerical x-axis.
    # Each point is one separately instantiated six-task architecture.
    # No fitted trend or training-performance measurements are implied.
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
    ax.set_xlim(0, 3000)
    ax.set_xticks(range(0, 3001, 500), [f'{v:,}' for v in range(0, 3001, 500)])
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel('Total registered model parameters (six tasks)')
    ax.set_ylabel('Available attention-mask positions per task')
    ax.set_title('QHAT model parameter count versus masking capacity')
    ax.grid(axis='both', alpha=.18, linewidth=.6)
    ax.set_axisbelow(True)
    finish_plot(fig, out, 'graph_01_parameter_count_vs_mask_positions', show)
    print('\nGRAPH 1 — VERIFIED ARCHITECTURAL COUNTS\n' + df.to_string(index=False), flush=True)


def graph_natural_mask_capacity(df, out, show=False):
    """Unforced cumulative occupation at 7/14/21/28 eligible quantum slots.

    Same 488 registered parameters; changing eligible slots is not changing
    the registered model size. Only the natural, zero-imposed-lock runs enter.
    """
    natural = df[(df['Protection']=='update') & (df['Imposed locks']==0)].copy()
    keys = ['Seed', 'Order', 'Epochs', 'Quantum budget', 'Stage']
    if natural.duplicated(keys).any() or natural.empty:
        raise ValueError('Missing or duplicate natural capacity runs')
    expected = set(STUDY_BUDGETS)
    for _, part in natural.groupby(['Seed','Order','Epochs']):
        if set(part['Quantum budget']) != expected or any(
                set(g.Stage) != set(range(1, NUM_TASKS_EXPECTED+1))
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
    natural.to_csv(out/'graph_02_natural_capacity_per_seed.csv', index=False)
    stats = natural.groupby(['Quantum budget','Stage'])[cols].agg(['mean','std','count'])
    stats.to_csv(out/'graph_02_natural_capacity_summary.csv')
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
        ax.set_ylim(0, 28.5 if factor == 1. else 100)
    axes[0].legend(frameon=False, fontsize=8)
    finish_plot(fig, out, 'graph_02_remaining_mask_capacity', show)
    print('\nGRAPH 2 — NATURAL REMAINING CAPACITY, FINAL STAGE\n' +
          natural[natural.Stage==NUM_TASKS_EXPECTED].groupby('Quantum budget')[cols].mean().to_string(), flush=True)


def graph_controlled_restriction(df, out, show=False):
    """Paired effect of additional exact quantum locks from stage 2 onward.

    Natural update-gated QHAT (0 additional locks) is the reference, not an
    unrestricted model. No forward attention values are overwritten. This
    intervention tests imposed update protection, not natural saturation.
    """
    stress = df[(df['Protection']=='update') & (df['Quantum budget']==28)].copy()
    keys = ['Seed','Order','Epochs']
    stages = set(range(1, NUM_TASKS_EXPECTED+1))
    if stress.empty or stress.duplicated(keys+['Imposed locks','Stage']).any():
        raise ValueError('Missing or duplicate stress runs')
    rows = []
    for k, part in stress.groupby(keys):
        if set(part['Imposed locks']) != set(STUDY_LOCKS):
            raise ValueError('Incomplete paired restriction levels')
        reference = part[part['Imposed locks']==0].sort_values('Stage')
        for locks, run in part.groupby('Imposed locks'):
            run = run.sort_values('Stage')
            if set(run.Stage) != stages or not np.array_equal(run.Task, reference.Task):
                raise ValueError('Unmatched stage/task order')
            first = ['Current ACC','Current F1','Seen ACC','Seen F1','Natural post free mass (slots)']
            if not np.allclose(run[first].iloc[0], reference[first].iloc[0], rtol=0, atol=1e-7):
                raise RuntimeError('Stage-1 paired control mismatch before intervention')
            later = run[run.Stage>1]
            if (later['Actual imposed locks'] != locks).any():
                raise RuntimeError('Unexpected intervention dose')
            if (later['Applied exact locked count'] < locks).any():
                raise RuntimeError('Imposed locks not reflected in the applied protection map')
            if locks == 28 and not np.all(later['Quantum actual step RMS (all 28)']==0):
                raise RuntimeError('Fully locked shared quantum parameters moved')
            rows.append({**dict(zip(keys,k)), 'Imposed locks': int(locks),
                         'Imposed restriction (%)': 100*locks/28,
                         'Mean actual locked fraction': later['Applied exact locked count'].mean()/28,
                         'Mean applied remaining fraction': later['Applied free fraction'].mean(),
                         'New-task ACC': later['Current ACC'].mean(),
                         'New-task F1': later['Current F1'].mean(),
                         'Final ACC': run['Seen ACC'].iloc[-1],
                         'Final F1': run['Seen F1'].iloc[-1],
                         'Final BWT': run['BWT'].iloc[-1], 'Final FWT': run['FWT'].iloc[-1]})
    per = pd.DataFrame(rows)
    metrics = ['New-task ACC','New-task F1','Final ACC','Final F1']
    if not np.isfinite(per[metrics].to_numpy()).all():
        raise ValueError('Nonfinite stress classification metrics')
    ref = per[per['Imposed locks']==0][keys+metrics].rename(columns={m:m+' reference' for m in metrics})
    paired = per.merge(ref, on=keys, validate='many_to_one')
    for m in metrics:
        paired[m+' delta'] = paired[m]-paired[m+' reference']
    paired.to_csv(out/'graph_03_controlled_restriction_per_seed.csv', index=False)
    stats = paired.groupby('Imposed restriction (%)')[metrics + [m+' delta' for m in metrics] +
                    ['Mean actual locked fraction','Mean applied remaining fraction','Final BWT','Final FWT']].agg(['mean','std','count'])
    stats.to_csv(out/'graph_03_controlled_restriction_summary.csv')
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    for ax, label, title in zip(axes[:2], ['New-task','Final'],
                                 ['(a) New-task learning, stages 2–6','(b) Final all-task performance']):
        for i, met in enumerate(['ACC','F1']):
            z = stats[label+' '+met]
            draw_series(ax, z.index, z['mean'], z['std'], i, 'Accuracy' if met=='ACC' else 'Macro-F1', 100)
        ax.set_ylim(0,100)
        ax.set_ylabel('Classification score (%)')
        ax.set_title(title)
        ax.legend(frameon=False)
    for i, label in enumerate(['New-task','Final']):
        z = stats[label+' F1 delta']
        draw_series(axes[2], z.index, z['mean'], z['std'], i, label+' macro-F1', 100)
    axes[2].axhline(0,color='0.3',lw=.8,linestyle='--')
    axes[2].set_ylabel('Paired macro-F1 change (pp)')
    axes[2].set_title('(c) Effect vs. 0 additional locks')
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.set_xticks([0,25,50,75,100])
        ax.set_xlabel('Additional quantum update locks (%)')
        ax.grid(axis='y',alpha=.18)
        ax.set_axisbelow(True)
    finish_plot(fig, out, 'graph_03_classification_vs_controlled_restriction', show)
    print('\nGRAPH 3 — CONTROLLED RESTRICTION (paired means)\n' +
          paired.groupby('Imposed restriction (%)')[metrics+[m+' delta' for m in metrics]].mean().to_string(), flush=True)


def architecture_graph_main(argv):
    """Generate Graph 1 without loading a dataset or training any model."""
    parser = argparse.ArgumentParser(description='QHAT architectural masking-capacity graph only')
    parser.add_argument('--output', type=Path, default=Path('qhat_architecture_graph'))
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    publication_style()
    graph_parameter_count_vs_mask_positions(args.output, args.show)
    print(f'Architecture graph outputs: {args.output.resolve()}')



# ======================================================================
# 14. FOCUSED GRAPH 3 STUDY (additive; original experiments untouched)
# ======================================================================
def focused_restriction_graph(df, out, show=False):
    """Reuse existing paired diagnostics; export the requested two-curve plot.

    Primary outcome: mean current-task macro-F1, stages 2–6. Accuracy is
    secondary. The reference retains natural cumulative update protection.
    The intervention locks shared base angles, not task attention embeddings.
    """
    from scipy.stats import t as student_t
    from itertools import product

    if not (df['Registered parameters'] == 488).all():
        raise ValueError('All compared models must have 488 registered parameters')
    graph_controlled_restriction(df, out, False)
    stem = 'graph_03_classification_vs_controlled_restriction'
    # Preserve the existing three-panel figure under a separate name.
    for ext in ('png', 'pdf', 'svg'):
        (out/f'{stem}.{ext}').replace(out/f'graph_03_restriction_diagnostics.{ext}')
    per = pd.read_csv(out/'graph_03_controlled_restriction_per_seed.csv')
    metrics = ['New-task ACC', 'New-task F1', 'Final ACC', 'Final F1']
    stats = []
    for locks, group in per.groupby('Imposed locks', sort=True):
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            delta = group[metric+' delta'].to_numpy(dtype=float)
            n = len(values)
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if n > 1 else np.nan
            dmean = float(delta.mean())
            dsd = float(delta.std(ddof=1)) if n > 1 else np.nan
            half = float(student_t.ppf(.975, n-1)*dsd/np.sqrt(n)) if n > 1 else np.nan
            # Exact sign-flip test for paired effects, conditional on sign symmetry.
            # With 5 seeds the smallest two-sided p-value is 0.0625.
            pvalue = np.nan
            if locks and 2 <= n <= 16:
                null = np.array([abs(np.mean(delta*np.array(signs)))
                                 for signs in product((-1, 1), repeat=n)])
                pvalue = float(np.mean(null >= abs(dmean)-1e-12))
            stats.append({'Imposed locks':int(locks), 'Restriction (%)':100*locks/28,
                          'Metric':metric, 'Seeds':n, 'Mean':mean, 'SD':sd,
                          'Paired mean difference':dmean, 'Paired difference SD':dsd,
                          'Paired 95% t CI lower':dmean-half,
                          'Paired 95% t CI upper':dmean+half,
                          'Two-sided sign-flip p (unadjusted)':pvalue,
                          'Primary contrast':bool(locks==28 and metric=='New-task F1')})
    stats = pd.DataFrame(stats)
    stats.to_csv(out/'graph_03_paired_effects.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for i, (metric, label) in enumerate([('New-task ACC','Accuracy'), ('New-task F1','Macro-F1')]):
        z = stats[stats.Metric==metric].sort_values('Restriction (%)')
        draw_series(ax, z['Restriction (%)'], z.Mean, z.SD, i, label, 100)
    ax.set_xticks([0,25,50,75,100], ['0%','25%','50%','75%','100%'])
    ax.set_xlim(-3,103)
    ax.set_ylim(0,100)
    ax.set_xlabel('Additional shared quantum update restriction')
    ax.set_ylabel('New-task classification performance (%)')
    ax.set_title('Impact of controlled capacity reduction on QHAT performance')
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='best')
    fig.text(.5,.005,'Mean ± SD across seeds; stages 2–6; 488 registered parameters.',
             ha='center',fontsize=8)
    fig.subplots_adjust(bottom=.18)
    finish_plot(fig,out,stem,show)
    print('\nFOCUSED GRAPH 3 — MEASURED SCORES (fractions)\n'+
          stats[stats.Metric.isin(metrics[:2])].to_string(index=False),flush=True)
    return stats


def restriction_study_main(argv):
    """Run just the 5 matched stress levels; no width sweep or baseline rerun."""
    p=argparse.ArgumentParser(description='QHAT focused controlled restriction study (Graph 3)')
    p.add_argument('--data',type=Path,default=Path('Data/malaya_qhat_tasks.npz'))
    p.add_argument('--output',type=Path,default=Path('qhat_restriction_study'))
    p.add_argument('--eval-split',choices=['validation','test'],default='validation')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--epochs',type=int,default=EPOCHS)
    p.add_argument('--threads',type=int,default=os.cpu_count() or 1)
    p.add_argument('--order',choices=['123456','234561','321456','436251','246351'],default='123456')
    p.add_argument('--show',action='store_true')
    args=p.parse_args(argv)
    if min(args.epochs,args.threads)<1 or len(set(args.seeds))!=len(args.seeds):
        p.error('Invalid epochs, threads or repeated seeds')
    torch.set_num_threads(args.threads)
    publication_style()
    tasks=strict_load(args.data,args.eval_split)
    order=[int(c)-1 for c in args.order]
    out=args.output/args.eval_split/args.order
    if out.exists() and any(out.iterdir()):
        p.error(f'Output already exists: {out}; use a fresh --output')
    out.mkdir(parents=True,exist_ok=True)
    config={**vars(args),'data':str(args.data.resolve()),'output':str(out.resolve()),
            'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'torch':torch.__version__,'pennylane':qml.__version__,'numpy':np.__version__,
            'registered_parameters':488,'quantum_budget':28,'imposed_locks':STUDY_LOCKS,
            'lr':LR,'batch_size':BATCH_SIZE,'s_max':S_MAX,'c_reg':C_REG,
            'protection':'update','stress_starts_stage':2,
            'primary_outcome':'mean current-task macro-F1 at stages 2–6',
            'primary_contrast':'100% versus 0% additional locks, paired by seed',
            'warning':'Imposed shared weight locks, not natural saturation; task masks remain trainable.'}
    (out/'study_configuration.json').write_text(json.dumps(config,indent=2))
    all_rows=[]; all_masks=[]; all_summary=[]
    for seed in args.seeds:
        for locks in STUDY_LOCKS:
            started=time.perf_counter()
            summary,rows,masks,mat,initial=run_quantum_capacity_study(
                tasks,seed,order,args.epochs,budget=28,mode='update',locks=locks)
            if summary['Registered parameters'] != 488:
                raise RuntimeError('Unexpected registered parameter count')
            if locks==0:
                ref_initial=initial.copy(); ref_first=mat[0].copy()
            elif not (np.array_equal(initial,ref_initial) and np.array_equal(mat[0],ref_first)):
                raise RuntimeError('Initial or first-stage evaluation differs before intervention')
            summary['Run seconds']=time.perf_counter()-started
            all_summary.append(summary); all_rows.extend(rows); all_masks.extend(masks)
            stem=f'budget28_update_locks{locks}_seed{seed}'
            for i,name in enumerate(('accuracy','macro_precision','macro_recall','macro_f1')):
                arr=np.vstack([initial,mat[:,:,i]]) if i==0 else mat[:,:,i]
                pd.DataFrame(arr,columns=[f'Task {j+1}' for j in range(6)],
                             index=range(0 if i==0 else 1,7)).to_csv(out/f'{stem}_{name}_matrix.csv',index_label='Stage')
            pd.DataFrame(all_summary).to_csv(out/'study_run_metrics.csv',index=False)
            pd.DataFrame(all_rows).to_csv(out/'study_stage_diagnostics.csv',index=False)
            pd.DataFrame(all_masks).to_csv(out/'study_quantum_masks.csv',index=False)
            print(f'{stem}: ACC={summary["Avg ACC"]:.4f} F1={summary["F1-Score"]:.4f}',flush=True)
    df=pd.DataFrame(all_rows)
    if len(df)!=len(args.seeds)*len(STUDY_LOCKS)*NUM_TASKS_EXPECTED:
        raise RuntimeError('Incomplete focused study')
    focused_restriction_graph(df,out,args.show)
    print(f'Focused restriction study outputs: {out.resolve()}',flush=True)



# ======================================================================
# 15. THREE RESEARCH GRAPHS IN ONE RUN (additive execution workflow)
# ======================================================================
def run_three_graphs(tasks, seeds, epochs, out, show=False, *, data_path,
                     eval_split, order, threads):
    """Run the eight unique update-gated configurations per seed.

    Four natural budgets plus four nonzero restriction levels. The full
    budget/zero-lock run is shared by Graphs 2 and 3. No ungated comparisons
    are needed for these three figures; the original full study remains
    available separately. Never synthesize or import another dataset's scores.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output already exists: {out}; choose a fresh --output')
    out.mkdir(parents=True, exist_ok=True)
    order = validate_task_sequence(order, NUM_TASKS_EXPECTED)
    if len(tasks) != NUM_TASKS_EXPECTED or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Expected six tasks and unique, nonempty seeds')
    if epochs < 1 or threads < 1:
        raise ValueError('Epochs and threads must be positive')
    configs = [(b, 'update', 0) for b in STUDY_BUDGETS]
    configs += [(28, 'update', k) for k in STUDY_LOCKS if k]
    config = {
        'data': str(Path(data_path).resolve()), 'output': str(out.resolve()),
        'data_sha256': hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'eval_split': eval_split, 'order': ''.join(str(t+1) for t in order),
        'seeds': list(seeds), 'epochs': epochs, 'threads': threads,
        'torch': torch.__version__, 'pennylane': qml.__version__, 'numpy': np.__version__,
        'qubits': NUM_QUBITS, 'hidden_dim': HIDDEN_DIM, 'registered_parameters': 488,
        'budgets': STUDY_BUDGETS, 'imposed_locks': STUDY_LOCKS,
        'configurations': configs, 'expected_runs': len(seeds)*len(configs),
        'lr': LR, 'batch_size': BATCH_SIZE, 's_max': S_MAX, 'c_reg': C_REG,
        'protection': 'update', 'saturation_threshold': .99, 'stress_starts_stage': 2,
        'primary_outcome': 'mean current-task macro-F1 at stages 2–6',
        'warning': 'Imposed shared base-weight locks, not natural saturation; task masks remain trainable.'
    }
    (out/'study_configuration.json').write_text(json.dumps(config, indent=2))
    publication_style()
    graph_parameter_count_vs_mask_positions(out, show)
    all_rows, all_masks, all_summary = [], [], []
    for seed in seeds:
        ref_initial = ref_first = None
        for budget, mode, locks in configs:
            started = time.perf_counter()
            summary, rows, masks, mat, initial = run_quantum_capacity_study(
                tasks, seed, order, epochs, budget, mode, locks)
            if summary['Registered parameters'] != 488:
                raise RuntimeError('Unexpected registered parameter count')
            if budget == 28:
                if locks == 0:
                    ref_initial, ref_first = initial.copy(), mat[0].copy()
                elif (ref_initial is None or not np.array_equal(initial, ref_initial)
                      or not np.array_equal(mat[0], ref_first)):
                    raise RuntimeError('Initial or stage-1 evaluation differs before intervention')
            if not np.isfinite(mat).all() or not np.isfinite(initial).all():
                raise RuntimeError('Nonfinite evaluation matrix')
            summary['Run seconds'] = time.perf_counter()-started
            all_summary.append(summary); all_rows.extend(rows); all_masks.extend(masks)
            stem = f'budget{budget}_{mode}_locks{locks}_seed{seed}'
            for i, name in enumerate(('accuracy','macro_precision','macro_recall','macro_f1')):
                arr = np.vstack([initial,mat[:,:,i]]) if i==0 else mat[:,:,i]
                pd.DataFrame(arr, columns=[f'Task {j+1}' for j in range(NUM_TASKS_EXPECTED)],
                             index=range(0 if i==0 else 1,NUM_TASKS_EXPECTED+1)).to_csv(
                                 out/f'{stem}_{name}_matrix.csv', index_label='Stage')
            # Persist real completed measurements, even if later training is interrupted.
            pd.DataFrame(all_summary).to_csv(out/'study_run_metrics.csv', index=False)
            pd.DataFrame(all_rows).to_csv(out/'study_stage_diagnostics.csv', index=False)
            pd.DataFrame(all_masks).to_csv(out/'study_quantum_masks.csv', index=False)
            print(f'[{len(all_summary)}/{config["expected_runs"]}] {stem}: '
                  f'ACC={summary["Avg ACC"]:.4f} F1={summary["F1-Score"]:.4f}', flush=True)
    df, summary = pd.DataFrame(all_rows), pd.DataFrame(all_summary)
    expected = {(seed,b,m,k,stage) for seed in seeds for b,m,k in configs
                for stage in range(1,NUM_TASKS_EXPECTED+1)}
    keys = ['Seed','Quantum budget','Protection','Imposed locks','Stage']
    if df.duplicated(keys).any() or set(df[keys].itertuples(index=False,name=None)) != expected:
        raise RuntimeError('Incomplete or duplicate three-graph experiment')
    summary.groupby(['Quantum budget','Protection','Imposed locks'])[
        METRICS+['Mean new-task F1 (stages 2+)','Forgetting']].agg(['mean','std','count']).to_csv(
            out/'study_summary.csv')
    graph_natural_mask_capacity(df, out, show)
    graph_controlled_restriction(df, out, show)
    print(f'Three research graph outputs: {out.resolve()}', flush=True)
    return df, summary


def three_graphs_main(argv):
    """Generate all three requested graphs without rerunning baseline tables."""
    p = argparse.ArgumentParser(description='MalayaNetwork_GT QHAT: three research graphs')
    p.add_argument('--data', type=Path, default=Path('Data/malaya_qhat_tasks.npz'))
    p.add_argument('--output', type=Path, default=Path('qhat_three_research_graphs'))
    p.add_argument('--eval-split', choices=['validation','test'], default='validation')
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    p.add_argument('--order', choices=['123456','234561','321456','436251','246351'], default='123456')
    p.add_argument('--show', action='store_true')
    args = p.parse_args(argv)
    if min(args.epochs,args.threads)<1 or len(set(args.seeds))!=len(args.seeds):
        p.error('Invalid epochs, threads or repeated seeds')
    torch.set_num_threads(args.threads)
    tasks = strict_load(args.data,args.eval_split)
    run_three_graphs(tasks,args.seeds,args.epochs,args.output/args.eval_split/args.order,args.show,
                     data_path=args.data,eval_split=args.eval_split,
                     order=[int(c)-1 for c in args.order],threads=args.threads)


if __name__=='__main__':
    if '--three-graphs-only' in sys.argv:
        three_graphs_main([a for a in sys.argv[1:] if a!='--three-graphs-only'])
        sys.exit(0)
    if '--restriction-study-only' in sys.argv:
        restriction_study_main([a for a in sys.argv[1:] if a!='--restriction-study-only'])
        sys.exit(0)
    if '--graph-only' in sys.argv:
        architecture_graph_main([a for a in sys.argv[1:] if a!='--graph-only'])
    elif '--capacity-study-only' in sys.argv:
        capacity_study_main([a for a in sys.argv[1:] if a!='--capacity-study-only'])
    else:
        main()
