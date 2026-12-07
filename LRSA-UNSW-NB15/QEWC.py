import os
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
torch.set_num_threads(os.cpu_count() or 1)

# ==========================================
# 1. HYPERPARAMETERS & SETUP (UNSW-NB15)
# ==========================================
NUM_QUBITS = 6
HIDDEN_DIM = NUM_QUBITS
FEATURE_DIM = 2 ** NUM_QUBITS
NUM_TASKS_EXPECTED = 10
NUM_CLASSES = 2
EPOCHS = 4

BATCH_SIZE = 4
EVAL_BATCH_SIZE = 256
LR = 0.01

# --- QEWC HYPERPARAMETER ---
EWC_LAMBDA = 100.0  # Strength of the Fisher-weighted quadratic penalty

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
# 5. QEWC MODEL IMPLEMENTATION
# ==========================================
class QEWCQuantumClassifier(nn.Module):
    def __init__(self, num_tasks):
        super().__init__()
        self.num_tasks = num_tasks

        # Shared Quantum Parameters
        self.q_weights = nn.Parameter(torch.randn(NUM_QUBITS, 4))

        # Shared classical post-processing layers (matching QHAT backbone without masks)
        self.fc1 = nn.Linear(NUM_QUBITS, HIDDEN_DIM)
        self.fc_hidden2 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.relu = nn.ReLU()

        # Task-specific classification heads
        self.fc2 = nn.ModuleList([
            nn.Linear(HIDDEN_DIM, NUM_CLASSES)
            for _ in range(num_tasks)
        ])

    def shared_named_parameters(self):
        """Yield shared quantum and classical parameters protected by EWC."""
        for name, param in self.named_parameters():
            if not name.startswith("fc2."):
                yield name, param

    def forward(self, x, dataset_idx):
        if x.ndim == 1:
            x = x.unsqueeze(0)

        x_cpu = x.to(dtype=torch.float32, device="cpu")
        circuit_out = quantum_circuit(x_cpu, self.q_weights)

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

        hidden1 = self.relu(self.fc1(q_out))
        hidden2 = self.relu(self.fc_hidden2(hidden1))
        out = self.fc2[dataset_idx](hidden2)
        return out


# ==========================================
# 6. QEWC SPECIFIC HELPERS (FISHER & PENALTY)
# ==========================================
def compute_fisher_matrix(model, X_train, y_train, dataset_idx, criterion):
    """Estimate diagonal Fisher Information Matrix for shared parameters on a completed task."""
    fisher = {
        name: torch.zeros_like(param, device=device)
        for name, param in model.shared_named_parameters()
    }

    if len(X_train) == 0:
        return fisher

    model.eval()
    num_samples = len(X_train)

    for i in range(num_samples):
        model.zero_grad()
        x_i = X_train[i:i + 1].to(device)
        y_i = y_train[i:i + 1].to(device)

        outputs = model(x_i, dataset_idx)
        loss = criterion(outputs, y_i)
        loss.backward()

        for name, param in model.shared_named_parameters():
            if param.grad is not None:
                fisher[name] += param.grad.detach() ** 2

    for name in fisher:
        fisher[name] /= float(num_samples)

    model.zero_grad()
    return fisher


def compute_ewc_penalty(model, ewc_memory):
    """Compute quadratic EWC regularization loss across all previously learned tasks."""
    if not ewc_memory:
        return torch.tensor(0.0, device=device)

    penalty = torch.tensor(0.0, device=device)
    shared_params = dict(model.shared_named_parameters())

    for opt_params, fisher in ewc_memory:
        for name, param in shared_params.items():
            penalty = penalty + (fisher[name] * (param - opt_params[name]) ** 2).sum()

    return 0.5 * penalty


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

        prec = precision_score(y_eval_np, preds_np, average="macro", zero_division=0)
        rec = recall_score(y_eval_np, preds_np, average="macro", zero_division=0)
        f1 = f1_score(y_eval_np, preds_np, average="macro", zero_division=0)

    return acc, prec, rec, f1


# ==========================================
# 8. CORE TRAINING FUNCTION (QEWC)
# ==========================================
def run_qewc_experiment(
    seed,
    task_sequence,
    tasks_data,
    num_tasks,
    ewc_lambda=EWC_LAMBDA,
    verbose=True,
    epochs=EPOCHS
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    task_sequence = validate_task_sequence(task_sequence, num_tasks)

    model = QEWCQuantumClassifier(num_tasks).to(device)
    criterion = nn.CrossEntropyLoss()

    # Stores (optimal_shared_params, fisher_dict) for each completed task
    ewc_memory = []

    R_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    F1_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    Prec_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    Rec_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)

    epoch_learning_curve = []

    if verbose:
        print(
            f"\n>>> Starting QEWC Run | Seed: {seed} "
            f"| Sequence: {task_sequence} | Epochs: {epochs} | Lambda: {ewc_lambda} <<<"
        )

    # Initial accuracy before learning any task (Stage 0)
    R_initial = np.full(num_tasks, np.nan, dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for dataset_idx in range(num_tasks):
            acc, _, _, _ = evaluate_model_on_task(model, dataset_idx, tasks_data)
            R_initial[dataset_idx] = acc

    last_avg_acc = float("nan")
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

        (X_train, y_train), _ = tasks_data[dataset_idx]
        if len(X_train) == 0:
            continue

        # Isolate classifier-head updates to ONLY the active task
        for i in range(num_tasks):
            model.fc2[i].weight.requires_grad = (i == dataset_idx)
            model.fc2[i].bias.requires_grad = (i == dataset_idx)

        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR
        )

        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(len(X_train))
            X_train_shuffled = X_train[perm]
            y_train_shuffled = y_train[perm]

            for start in range(0, len(X_train_shuffled), BATCH_SIZE):
                end = min(start + BATCH_SIZE, len(X_train_shuffled))
                batch_X = X_train_shuffled[start:end].to(device)
                batch_y = y_train_shuffled[start:end].to(device)

                optimizer.zero_grad()
                outputs = model(batch_X, dataset_idx)
                loss = criterion(outputs, batch_y)

                if ewc_memory:
                    loss = loss + ewc_lambda * compute_ewc_penalty(model, ewc_memory)

                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                acc, _, _, _ = evaluate_model_on_task(model, dataset_idx, tasks_data)
                epoch_learning_curve.append((current_task_step + 1, epoch + 1, acc))

        # Consolidate knowledge: compute Fisher & snapshot optimal shared parameters
        fisher = compute_fisher_matrix(model, X_train, y_train, dataset_idx, criterion)
        opt_params = {
            name: param.detach().clone()
            for name, param in model.shared_named_parameters()
        }
        ewc_memory.append((opt_params, fisher))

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
        last_avg_acc = safe_nanmean([R_matrix[current_task_step, d] for d in seen_datasets])
        last_avg_f1 = safe_nanmean([F1_matrix[current_task_step, d] for d in seen_datasets])
        last_avg_prec = safe_nanmean([Prec_matrix[current_task_step, d] for d in seen_datasets])
        last_avg_rec = safe_nanmean([Rec_matrix[current_task_step, d] for d in seen_datasets])

        if current_task_step > 0:
            bwt_terms = [
                R_matrix[current_task_step, task_sequence[k]] - R_matrix[k, task_sequence[k]]
                for k in range(current_task_step)
                if np.isfinite(R_matrix[current_task_step, task_sequence[k]])
                and np.isfinite(R_matrix[k, task_sequence[k]])
            ]
            step_bwt = safe_nanmean(bwt_terms) if bwt_terms else 0.0

            fwt_terms = [
                R_matrix[k - 1, task_sequence[k]] - R_initial[task_sequence[k]]
                for k in range(1, current_task_step + 1)
                if np.isfinite(R_matrix[k - 1, task_sequence[k]])
                and np.isfinite(R_initial[task_sequence[k]])
            ]
            step_fwt = safe_nanmean(fwt_terms) if fwt_terms else 0.0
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
        R_matrix,
        R_initial,
        epoch_learning_curve
    )


# ==========================================
# 9. MAIN EXECUTION: LEARNING CURVE & 2 TABLES
# ==========================================
if __name__ == "__main__":
    print("\n--- Initializing UNSW-NB15 Data ---")
    tasks_data = load_preprocessed_quantum_tasks()
    num_tasks = len(tasks_data)

    # ------------------------------------------
    # OUTPUT 1: LEARNING CURVE GRAPH
    # ------------------------------------------
    baseline_seed = 24
    baseline_sequence = list(range(num_tasks))

    print("\n========================================================")
    print(" EXECUTING UNSW-NB15 QEWC RUN (For Learning Curve) ")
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
    ) = run_qewc_experiment(
        seed=baseline_seed,
        task_sequence=baseline_sequence,
        tasks_data=tasks_data,
        num_tasks=num_tasks,
        verbose=True
    )

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["m", "y", "g", "c", "b", "r", "orange", "brown", "pink", "gray"]

    for d in range(num_tasks):
        x_axis = list(range(num_tasks + 1))
        y_axis = [R_initial[d]] + list(R_matrix[:, d])
        y_axis = [value * 100 if np.isfinite(value) else np.nan for value in y_axis]

        ax.plot(
            x_axis,
            y_axis,
            marker="o",
            markersize=8,
            linewidth=1.5,
            label=f"Task {d + 1}",
            color=colors[d % len(colors)]
        )

    ax.set_title("UNSW-NB15 QEWC Task-Wise Accuracy Across Sequential Learning Stages", fontsize=14)
    ax.set_xlabel("Number of Tasks Learned", fontsize=14)
    ax.set_ylabel("Task Accuracy (%)", fontsize=14)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(num_tasks + 1))
    ax.tick_params(axis="both", which="major", labelsize=12)

    for spine in ax.spines.values():
        spine.set_edgecolor("#B0B0B0")
        spine.set_linewidth(1.0)

    ax.legend(loc="upper left", fontsize=10, ncol=2, framealpha=0.8, edgecolor="#E0E0E0")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------
    # OUTPUT 2: TABLE 1 (SEEDS ROBUSTNESS)
    # ------------------------------------------
    print("\n========================================================")
    print(" EXECUTING ROBUSTNESS EXPERIMENTS (Generating Tables) ")
    print("========================================================\n")

    seed_list = [11, 123, 66, 24, 0]
    table_1_sequence = list(range(num_tasks))

    seed_results = []
    seed_accs, seed_f1s, seed_precs, seed_recs, seed_bwts, seed_fwts = [], [], [], [], [], []

    print("--> Generating Table 1: Testing UNSW-NB15 QEWC Method Seeds...")

    for s in seed_list:
        acc, bwt, fwt, f1, prec, rec, _, _, _ = run_qewc_experiment(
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
            "Seed": str(s),
            "Avg ACC": f"{acc:.4f}",
            "F1-Score": f"{f1:.4f}",
            "Precision": f"{prec:.4f}",
            "Recall": f"{rec:.4f}",
            "BWT": f"{bwt:.4f}",
            "FWT": f"{fwt:.4f}"
        })

    seed_results.append({
        "Seed": "average",
        "Avg ACC": f"{np.nanmean(seed_accs):.4f}",
        "F1-Score": f"{np.nanmean(seed_f1s):.4f}",
        "Precision": f"{np.nanmean(seed_precs):.4f}",
        "Recall": f"{np.nanmean(seed_recs):.4f}",
        "BWT": f"{np.nanmean(seed_bwts):.4f}",
        "FWT": f"{np.nanmean(seed_fwts):.4f}"
    })

    df_seeds = pd.DataFrame(seed_results)

    print("\n" + "=" * 85)
    print(" TABLE 1: Full Evaluation Metrics for Different Seeds (UNSW-NB15 QEWC Setup)")
    print("=" * 85)
    print(df_seeds.to_string(index=False))
    print("=" * 85 + "\n")

    # ------------------------------------------
    # OUTPUT 3: TABLE 2 (TASK SEQUENCES ROBUSTNESS)
    # ------------------------------------------
    sequence_list = build_sequence_list(num_tasks)
    seq_results = []
    seq_metric_values = []

    print("--> Generating Table 2: Testing Distinct UNSW-NB15 Task Sequences (Fixed Seed 24)...")

    for seq, seq_name in sequence_list:
        acc, bwt, fwt, f1, prec, rec, _, _, _ = run_qewc_experiment(
            seed=24,
            task_sequence=seq,
            tasks_data=tasks_data,
            num_tasks=num_tasks,
            verbose=False,
            epochs=2
        )

        seq_metric_values.append([acc, f1, prec, rec, bwt, fwt])
        seq_results.append({
            "Task Sequence": seq_name,
            "Avg ACC": f"{acc:.4f}",
            "F1-Score": f"{f1:.4f}",
            "Precision": f"{prec:.4f}",
            "Recall": f"{rec:.4f}",
            "BWT": f"{bwt:.4f}",
            "FWT": f"{fwt:.4f}"
        })

    seq_averages = np.nanmean(np.asarray(seq_metric_values, dtype=np.float64), axis=0)
    seq_results.append({
        "Task Sequence": "average",
        "Avg ACC": f"{seq_averages[0]:.4f}",
        "F1-Score": f"{seq_averages[1]:.4f}",
        "Precision": f"{seq_averages[2]:.4f}",
        "Recall": f"{seq_averages[3]:.4f}",
        "BWT": f"{seq_averages[4]:.4f}",
        "FWT": f"{seq_averages[5]:.4f}"
    })

    df_seqs = pd.DataFrame(seq_results)

    print("\n" + "=" * 105)
    print(" TABLE 2: Full Evaluation Metrics for Distinct Task Sequences (UNSW-NB15 QEWC)")
    print("=" * 105)
    print(df_seqs.to_string(index=False))
    print("=" * 105 + "\n")