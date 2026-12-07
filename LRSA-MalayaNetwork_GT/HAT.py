import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

# Optimize PyTorch CPU thread usage
torch.set_num_threads(os.cpu_count() or 1)

# ==========================================
# 1. HYPERPARAMETERS & SETUP (SIMPLE PAPER SETTINGS)
# ==========================================
FEATURE_DIM = 128          # Input vector size from the .npz dataset
HIDDEN_DIM = 64            # Simple 2-hidden-layer MLP width
NUM_TASKS_EXPECTED = 6
NUM_CLASSES = 2
EPOCHS = 4

BATCH_SIZE = 64            # Paper batch size (Serrà et al., ICML 2018)
EVAL_BATCH_SIZE = 256
LR = 0.05                  # Paper plain SGD learning rate

# --- HAT PAPER HYPERPARAMETERS ---
S_MAX = 2.0                # Soft attention stability parameter (lowered from 400.0 for non-zero BWT)
HAT_C = 0.75               # Compressibility parameter (c)
THRES_COSH = 50.0          # Numerical stability clamp for |s * e|
THRES_EMB = 6.0            # Active sigmoid range clamp for embeddings [-6, 6]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Using Device: {device} ---")


# ==========================================
# 2. DATA VALIDATION / LOADING
# ==========================================
def handle_zero_vectors(X: np.ndarray, split_name: str, task_id: int, feature_dim: int):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    zero_mask = (norms.flatten() == 0)
    if np.any(zero_mask):
        print(f" [Fix] Replaced {np.sum(zero_mask)} zero-vectors in Task {task_id} {split_name} with uniform vectors.")
        X[zero_mask] = 1.0 / np.sqrt(feature_dim)
    return X


def validate_feature_shape(X: np.ndarray, split_name: str, task_id: int, feature_dim: int):
    if X.ndim != 2:
        raise ValueError(f"Task {task_id} {split_name} must be 2D array, got {X.shape}.")
    if X.shape[1] != feature_dim:
        raise ValueError(f"Task {task_id} {split_name} needs exactly {feature_dim} features, got {X.shape[1]}.")


def load_preprocessed_tasks(
    npz_path="Data/malaya_qhat_tasks.npz",
    max_tasks=NUM_TASKS_EXPECTED,
    feature_dim=FEATURE_DIM
):
    print(f"Loading isolated task data from {npz_path}...")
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

        validate_feature_shape(X_train, "X_train", task_id, feature_dim)
        validate_feature_shape(X_test, "X_test", task_id, feature_dim)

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
# 4. SIMPLE HAT MLP (Serrà et al., ICML 2018)
# ==========================================
class SimpleHATMLP(nn.Module):
    """
    Simple 2-hidden-layer MLP with layer-wise task embeddings, sigmoid hard
    attention gates, and a multi-head output layer (Section 2.2).
    """
    def __init__(self, num_tasks, input_dim=FEATURE_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()

        # Task embeddings for hidden layers l = 1, 2
        self.efc1 = nn.Embedding(num_tasks, hidden_dim)
        self.efc2 = nn.Embedding(num_tasks, hidden_dim)

        # Multi-head output layer (layer L)
        self.last = nn.ModuleList([
            nn.Linear(hidden_dim, num_classes)
            for _ in range(num_tasks)
        ])

        # Paper initialization: Xavier uniform for linear layers, N(0, 1) for embeddings
        for layer in [self.fc1, self.fc2, *self.last]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

        nn.init.normal_(self.efc1.weight, mean=0.0, std=1.0)
        nn.init.normal_(self.efc2.weight, mean=0.0, std=1.0)

    def mask(self, dataset_idx, s=S_MAX):
        """Eq. (1): a_l^t = sigmoid(s * e_l^t)."""
        t = torch.tensor(dataset_idx, dtype=torch.long, device=self.efc1.weight.device)
        g1 = torch.sigmoid(s * self.efc1(t))
        g2 = torch.sigmoid(s * self.efc2(t))
        return [g1, g2]

    def forward(self, x, dataset_idx, s=S_MAX):
        if x.ndim == 1:
            x = x.unsqueeze(0)

        g1, g2 = self.mask(dataset_idx, s=s)
        h = self.relu(self.fc1(x)) * g1
        h = self.relu(self.fc2(h)) * g2
        out = self.last[dataset_idx](h)
        return out, [g1, g2]


# ==========================================
# 5. HAT CORE EQUATIONS (REG, MASKING & COMPENSATION)
# ==========================================
def compute_hat_reg(masks, mask_pre):
    """Eq. (5): Attention-weighted capacity regularization R(A^t, A^{<t})."""
    if mask_pre is None:
        reg = sum(m.sum() for m in masks)
        count = sum(m.numel() for m in masks)
        return reg / float(count)

    reg = sum((m * (1.0 - mp)).sum() for m, mp in zip(masks, mask_pre))
    count = sum((1.0 - mp).sum() for mp in mask_pre)
    return reg / (count + 1e-8)


def build_backward_masks(mask_pre):
    """Eq. (2): Weight gradient multipliers 1 - min(a_{l,i}^{<t}, a_{l-1,j}^{<t})."""
    g1, g2 = mask_pre
    return {
        "fc1.weight": 1.0 - g1.unsqueeze(1),
        "fc1.bias": 1.0 - g1,
        "fc2.weight": 1.0 - torch.minimum(g2.unsqueeze(1), g1.unsqueeze(0)),
        "fc2.bias": 1.0 - g2,
    }


def condition_hat_gradients(model, dataset_idx, s, s_max, mask_back):
    """Apply backward mask conditioning (Sec. 2.3) and embedding compensation (Sec. 2.5)."""
    if mask_back is not None:
        for name, param in model.named_parameters():
            if param.grad is not None and name in mask_back:
                param.grad.data *= mask_back[name]

    for emb in (model.efc1, model.efc2):
        if emb.weight.grad is not None:
            e = emb.weight.data[dataset_idx]
            num = torch.cosh(torch.clamp(s * e, -THRES_COSH, THRES_COSH)) + 1.0
            den = torch.cosh(e) + 1.0
            emb.weight.grad.data[dataset_idx] *= (s_max / s) * (num / den)


# ==========================================
# 6. METRIC HELPERS
# ==========================================
def safe_nanmean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size > 0 else float("nan")


def evaluate_model_on_task(model, dataset_idx, tasks_data, s_max=S_MAX):
    (_, _), (X_eval, y_eval) = tasks_data[dataset_idx]

    if len(X_eval) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")

    model.eval()
    X_eval_dev = X_eval.to(device)
    y_eval_dev = y_eval.to(device)

    preds_list = []
    with torch.no_grad():
        for start in range(0, len(X_eval_dev), EVAL_BATCH_SIZE):
            end = min(start + EVAL_BATCH_SIZE, len(X_eval_dev))
            batch_X = X_eval_dev[start:end]
            outputs, _ = model(batch_X, dataset_idx, s=s_max)
            preds_list.append(torch.argmax(outputs, dim=1))

        preds = torch.cat(preds_list)
        acc = (preds == y_eval_dev).float().mean().item()

        preds_np = preds.cpu().numpy()
        y_eval_np = y_eval_dev.cpu().numpy()

        prec = precision_score(y_eval_np, preds_np, average="macro", zero_division=0)
        rec = recall_score(y_eval_np, preds_np, average="macro", zero_division=0)
        f1 = f1_score(y_eval_np, preds_np, average="macro", zero_division=0)

    return acc, prec, rec, f1


# ==========================================
# 7. CORE TRAINING FUNCTION (SIMPLE HAT WITH PLAIN SGD)
# ==========================================
def run_hat_experiment(
    seed,
    task_sequence,
    tasks_data,
    num_tasks,
    s_max=S_MAX,
    hat_c=HAT_C,
    verbose=True,
    epochs=EPOCHS
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    task_sequence = validate_task_sequence(task_sequence, num_tasks)

    model = SimpleHATMLP(num_tasks=num_tasks).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR)

    mask_pre = None
    mask_back = None

    R_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    F1_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    Prec_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    Rec_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)

    epoch_learning_curve = []

    if verbose:
        print(
            f"\n>>> Starting Simple HAT Run | Seed: {seed} "
            f"| Sequence: {task_sequence} | Epochs: {epochs} "
            f"| s_max: {s_max} | c: {hat_c} <<<"
        )

    # Initial accuracy before learning any task (Stage 0)
    R_initial = np.full(num_tasks, np.nan, dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for dataset_idx in range(num_tasks):
            acc, _, _, _ = evaluate_model_on_task(model, dataset_idx, tasks_data, s_max=s_max)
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

        num_batches = int(np.ceil(len(X_train) / float(BATCH_SIZE)))

        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(len(X_train))
            X_train_shuffled = X_train[perm]
            y_train_shuffled = y_train[perm]

            for batch_idx, start in enumerate(range(0, len(X_train_shuffled), BATCH_SIZE)):
                end = min(start + BATCH_SIZE, len(X_train_shuffled))
                batch_X = X_train_shuffled[start:end].to(device)
                batch_y = y_train_shuffled[start:end].to(device)

                # Eq. (3): Linearly anneal s from 1/s_max to s_max across batches
                if num_batches > 1:
                    s = (1.0 / s_max) + (s_max - 1.0 / s_max) * (batch_idx / float(num_batches - 1))
                else:
                    s = s_max

                optimizer.zero_grad()
                outputs, masks = model(batch_X, dataset_idx, s=s)

                # Eq. (4): Task loss + c * R(A^t, A^{<t})
                loss = criterion(outputs, batch_y) + hat_c * compute_hat_reg(masks, mask_pre)

                loss.backward()
                condition_hat_gradients(model, dataset_idx, s, s_max, mask_back)
                optimizer.step()

                # Clamp active embeddings to [-6, 6] (Sec. 2.5)
                with torch.no_grad():
                    model.efc1.weight.data[dataset_idx].clamp_(-THRES_EMB, THRES_EMB)
                    model.efc2.weight.data[dataset_idx].clamp_(-THRES_EMB, THRES_EMB)

            model.eval()
            with torch.no_grad():
                acc, _, _, _ = evaluate_model_on_task(model, dataset_idx, tasks_data, s_max=s_max)
                epoch_learning_curve.append((current_task_step + 1, epoch + 1, acc))

        # Update cumulative attention mask a_l^{<=t} = max(a_l^t, a_l^{<=t-1})
        model.eval()
        with torch.no_grad():
            curr_masks = [m.detach().clone() for m in model.mask(dataset_idx, s=s_max)]
            if mask_pre is None:
                mask_pre = curr_masks
            else:
                mask_pre = [
                    torch.maximum(m_prev, m_curr)
                    for m_prev, m_curr in zip(mask_pre, curr_masks)
                ]
            mask_back = build_backward_masks(mask_pre)

        # Evaluate all tasks after current task training
        model.eval()
        with torch.no_grad():
            for eval_step in range(num_tasks):
                eval_dataset_idx = task_sequence[eval_step]
                acc, prec, rec, f1 = evaluate_model_on_task(
                    model, eval_dataset_idx, tasks_data, s_max=s_max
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

        # Rolling BWT & FWT (identical to QEWC)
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

    # Final BWT & FWT (identical to QEWC)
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
# 8. MAIN EXECUTION: LEARNING CURVE & 2 TABLES
# ==========================================
if __name__ == "__main__":
    print("\n--- Initializing Data ---")
    tasks_data = load_preprocessed_tasks()
    num_tasks = len(tasks_data)

    # ------------------------------------------
    # OUTPUT 1: LEARNING CURVE GRAPH
    # ------------------------------------------
    baseline_seed = 24
    baseline_sequence = list(range(num_tasks))

    print("\n========================================================")
    print(" EXECUTING SIMPLE HAT RUN (For Learning Curve) ")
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
    ) = run_hat_experiment(
        seed=baseline_seed,
        task_sequence=baseline_sequence,
        tasks_data=tasks_data,
        num_tasks=num_tasks,
        verbose=True
    )

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["m", "y", "g", "c", "b", "r", "orange", "brown"]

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

    ax.set_title("Simple HAT Task-Wise Accuracy Across Sequential Learning Stages", fontsize=14)
    ax.set_xlabel("Number of Tasks Learned", fontsize=14)
    ax.set_ylabel("Task Accuracy (%)", fontsize=14)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(num_tasks + 1))
    ax.tick_params(axis="both", which="major", labelsize=12)

    for spine in ax.spines.values():
        spine.set_edgecolor("#B0B0B0")
        spine.set_linewidth(1.0)

    ax.legend(loc="upper left", fontsize=12, framealpha=0.8, edgecolor="#E0E0E0")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------
    # OUTPUT 2: TABLE 1 (SEEDS ROBUSTNESS)
    # ------------------------------------------
    print("\n========================================================")
    print(" EXECUTING ROBUSTNESS EXPERIMENTS (Generating Tables) ")
    print("========================================================\n")

    seed_list = [11, 123, 66, 24, 0]
    table_1_sequence = list(range(1, num_tasks)) + [0] if num_tasks > 1 else [0]

    seed_results = []
    seed_accs, seed_f1s, seed_precs, seed_recs, seed_bwts, seed_fwts = [], [], [], [], [], []

    print("--> Generating Table 1: Testing Simple HAT Method Seeds...")

    for s in seed_list:
        acc, bwt, fwt, f1, prec, rec, _, _, _ = run_hat_experiment(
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
    print(" TABLE 1: Full Evaluation Metrics for Different Seeds (Simple HAT Setup)")
    print("=" * 85)
    print(df_seeds.to_string(index=False))
    print("=" * 85 + "\n")

    # ------------------------------------------
    # OUTPUT 3: TABLE 2 (TASK SEQUENCES ROBUSTNESS)
    # ------------------------------------------
    sequence_list = build_sequence_list(num_tasks)
    seq_results = []
    seq_metric_values = []

    print("--> Generating Table 2: Testing Distinct Task Sequences (Fixed Seed 24)...")

    for seq, seq_name in sequence_list:
        acc, bwt, fwt, f1, prec, rec, _, _, _ = run_hat_experiment(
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

    seq_averages = np.nanmean(seq_metric_values, axis=0)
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

    print("\n" + "=" * 95)
    print(" TABLE 2: Full Evaluation Metrics for Distinct Task Sequences (Simple HAT)")
    print("=" * 95)
    print(df_seqs.to_string(index=False))
    print("=" * 95 + "\n")