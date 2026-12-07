import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.metrics import precision_score, recall_score, f1_score

torch.set_num_threads(os.cpu_count() or 1)


NUM_QUBITS = 6              
FEATURE_DIM = 2 ** NUM_QUBITS
NUM_TASKS_EXPECTED = 10
NUM_CLASSES = 2

EPOCHS_SEED = 4             
EPOCHS_SEQ = 2             
BATCH_SIZE = 4             
LR = 0.01                  
MOMENTUM = 0.45            
MEMORY_SIZE = 15           
WEIGHT_DECAY = 0.012      
QP_REG = 0.1                
EVAL_BATCH_SIZE = 256

device = torch.device("cpu")
print(f"--- Using Device: {device} ---")


# ==========================================
# 2. DATA LOADING (UNSW-NB15)
# ==========================================
def load_preprocessed_quantum_tasks(
    npz_path="unsw_qcl_v2/unsw_qhat_tasks.npz",
    max_tasks=NUM_TASKS_EXPECTED,
    feature_dim=FEATURE_DIM
):
    print(f"Loading quantum data from {npz_path}...")
    if not os.path.exists(npz_path):
        raise RuntimeError(f"Could not find {npz_path}.")

    data = np.load(npz_path, allow_pickle=False)
    tasks_data = []

    for task_id in range(1, max_tasks + 1):
        prefix = next(
            (k.replace("_X_train", "") for k in data.files if f"task_{task_id}_" in k and k.endswith("_X_train")),
            None
        )
        if prefix is None:
            continue

        X_train = np.asarray(data[f"{prefix}_X_train"], dtype=np.float32)
        y_train = np.asarray(data[f"{prefix}_y_train"], dtype=np.int64)
        X_test = np.asarray(data[f"{prefix}_X_test"], dtype=np.float32)
        y_test = np.asarray(data[f"{prefix}_y_test"], dtype=np.int64)

        for X in (X_train, X_test):
            zero_mask = (np.linalg.norm(X, axis=1) == 0)
            if np.any(zero_mask):
                X[zero_mask] = 1.0 / np.sqrt(feature_dim)

        tasks_data.append((
            (torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
            (torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
        ))

    print(f"Successfully loaded {len(tasks_data)} binary tasks.")
    return tasks_data


def build_sequence_list(num_tasks):
    sequences = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [1, 5, 3, 7, 2, 8, 4, 9, 6, 10],
        [1, 9, 8, 7, 6, 5, 4, 3, 2, 10],
        [1, 3, 6, 9, 2, 5, 8, 4, 7, 10],
        [1, 7, 4, 9, 5, 2, 6, 3, 8, 10],
    ]
    return [([t - 1 for t in seq], "-".join(map(str, seq))) for seq in sequences]


# ==========================================
# 3. QUANTUM CIRCUIT & MODEL (ReLU Head)
# ==========================================
dev = qml.device("default.qubit", wires=NUM_QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    qml.AmplitudeEmbedding(features=inputs, wires=range(NUM_QUBITS), normalize=True)

    # Layer U_1 (N_l = 1): Rx -> Rz -> 2x staggered CNOT -> Rz
    for i in range(NUM_QUBITS):
        qml.RX(weights[i, 0], wires=i)
    for i in range(NUM_QUBITS):
        qml.RZ(weights[i, 1], wires=i)

    for _ in range(2):
        for i in range((NUM_QUBITS - 1) // 2):
            qml.CNOT(wires=[2 * i + 1, 2 * i + 2])
        for i in range(NUM_QUBITS // 2):
            qml.CNOT(wires=[2 * i, 2 * i + 1])

    for i in range(NUM_QUBITS):
        qml.RZ(weights[i, 2], wires=i)

    # Final Rx before measurement
    for i in range(NUM_QUBITS):
        qml.RX(weights[i, 3], wires=i)

    return [qml.expval(qml.PauliZ(i)) for i in range(NUM_QUBITS)]


class SimpleQGEM(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_weights = nn.Parameter(torch.randn(NUM_QUBITS, 4))
        self.fc1 = nn.Linear(NUM_QUBITS, NUM_QUBITS)
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(NUM_QUBITS, NUM_CLASSES)

    def forward(self, x):
        if x.ndim == 1:
            x = x.unsqueeze(0)
        q_out = quantum_circuit(x.float(), self.q_weights)
        q_out = torch.stack(q_out, dim=1).float() if isinstance(q_out, (list, tuple)) else q_out.float()
        return self.fc2(self.activation(self.fc1(q_out)))


# ==========================================
# 4. GEM PROJECTION
# ==========================================
def get_grads_vector(model):
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])


def set_grads_vector(model, flat_grad):
    idx = 0
    for p in model.parameters():
        n = p.numel()
        p.grad = flat_grad[idx:idx + n].view_as(p).clone()
        idx += n


def get_memory_grads(model, memory, criterion):
    params = list(model.parameters())
    mem_grads = []
    for mem_X, mem_y in memory:
        loss = criterion(model(mem_X), mem_y)
        grads = torch.autograd.grad(loss, params)
        mem_grads.append(torch.cat([g.detach().reshape(-1) for g in grads]))
    return torch.stack(mem_grads, dim=1)


def project_gradient(g, mem_grads):
    if torch.all(mem_grads.t() @ g >= 0):
        return g

    M = mem_grads.detach().numpy().astype(np.float64)
    g_np = g.detach().numpy().astype(np.float64)
    P = M.T @ M + QP_REG * np.eye(M.shape[1])
    q = M.T @ g_np

    res = minimize(
        lambda v: 0.5 * (v @ P @ v) + (q @ v),
        np.zeros(M.shape[1]),
        jac=lambda v: P @ v + q,
        bounds=[(0.0, None)] * M.shape[1],
        method="L-BFGS-B",
    )
    v = np.maximum(res.x, 0.0)
    return torch.tensor(M @ v + g_np, dtype=g.dtype)


# ==========================================
# 5. EVALUATION & TRAINING
# ==========================================
def evaluate_task(model, dataset_idx, tasks_data):
    _, (X_test, y_test) = tasks_data[dataset_idx]
    model.eval()
    preds = []

    with torch.no_grad():
        for i in range(0, len(X_test), EVAL_BATCH_SIZE):
            out = model(X_test[i:i + EVAL_BATCH_SIZE])
            preds.append(torch.argmax(out, dim=1))

    preds = torch.cat(preds).numpy()
    y_true = y_test.numpy()

    acc = float(np.mean(preds == y_true))
    prec = precision_score(y_true, preds, average="macro", zero_division=0)
    rec = recall_score(y_true, preds, average="macro", zero_division=0)
    f1 = f1_score(y_true, preds, average="macro", zero_division=0)
    return acc, prec, rec, f1


def run_qgem_experiment(seed, task_sequence, tasks_data, num_tasks, epochs=EPOCHS_SEED, verbose=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    model = SimpleQGEM().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )

    memory = []
    R_matrix = np.full((num_tasks, num_tasks), np.nan)
    F1_matrix = np.full((num_tasks, num_tasks), np.nan)
    Prec_matrix = np.full((num_tasks, num_tasks), np.nan)
    Rec_matrix = np.full((num_tasks, num_tasks), np.nan)

    # Stage 0 accuracy before training any task
    R_initial = np.array([evaluate_task(model, d, tasks_data)[0] for d in range(num_tasks)])

    if verbose:
        print(
            f"\n>>> Starting Q-GEM Run | Seed: {seed} | Sequence: {task_sequence} "
            f"| Epochs: {epochs} | Batch: {BATCH_SIZE} | LR: {LR} | Momentum: {MOMENTUM} | Mem: {MEMORY_SIZE} <<<"
        )

    for step, dataset_idx in enumerate(task_sequence):
        (X_train, y_train), _ = tasks_data[dataset_idx]

        for _ in range(epochs):
            model.train()
            perm = torch.randperm(len(X_train))
            X_shuf, y_shuf = X_train[perm], y_train[perm]

            for i in range(0, len(X_shuf), BATCH_SIZE):
                batch_X = X_shuf[i:i + BATCH_SIZE]
                batch_y = y_shuf[i:i + BATCH_SIZE]

                optimizer.zero_grad()
                loss = criterion(model(batch_X), batch_y)
                loss.backward()

                if memory:
                    mem_grads = get_memory_grads(model, memory, criterion)
                    g_proj = project_gradient(get_grads_vector(model), mem_grads)
                    set_grads_vector(model, g_proj)

                optimizer.step()

        # Save samples to episodic memory
        idx = torch.randperm(len(X_train))[:min(MEMORY_SIZE, len(X_train))]
        memory.append((X_train[idx].clone(), y_train[idx].clone()))

        # Evaluate on all tasks
        for d in task_sequence:
            acc, prec, rec, f1 = evaluate_task(model, d, tasks_data)
            R_matrix[step, d] = acc
            Prec_matrix[step, d] = prec
            Rec_matrix[step, d] = rec
            F1_matrix[step, d] = f1

        seen = task_sequence[:step + 1]
        avg_acc = float(np.nanmean([R_matrix[step, d] for d in seen]))
        avg_f1 = float(np.nanmean([F1_matrix[step, d] for d in seen]))
        avg_prec = float(np.nanmean([Prec_matrix[step, d] for d in seen]))
        avg_rec = float(np.nanmean([Rec_matrix[step, d] for d in seen]))

        if step > 0:
            step_bwt = float(np.nanmean([R_matrix[step, task_sequence[k]] - R_matrix[k, task_sequence[k]] for k in range(step)]))
            step_fwt = float(np.nanmean([R_matrix[k - 1, task_sequence[k]] - R_initial[task_sequence[k]] for k in range(1, step + 1)]))
        else:
            step_bwt, step_fwt = 0.0, 0.0

        if verbose:
            print(
                f"End Step {step + 1} | Acc: {avg_acc:.4f} | F1: {avg_f1:.4f} "
                f"| Prec: {avg_prec:.4f} | Rec: {avg_rec:.4f} "
                f"| BWT (rolling): {step_bwt:.4f} | FWT (rolling): {step_fwt:.4f}"
            )

    final_acc = float(np.nanmean([R_matrix[-1, d] for d in task_sequence]))
    final_f1 = float(np.nanmean([F1_matrix[-1, d] for d in task_sequence]))
    final_prec = float(np.nanmean([Prec_matrix[-1, d] for d in task_sequence]))
    final_rec = float(np.nanmean([Rec_matrix[-1, d] for d in task_sequence]))
    final_bwt = float(np.nanmean([R_matrix[-1, task_sequence[k]] - R_matrix[k, task_sequence[k]] for k in range(num_tasks - 1)]))
    final_fwt = float(np.nanmean([R_matrix[k - 1, task_sequence[k]] - R_initial[task_sequence[k]] for k in range(1, num_tasks)]))

    return final_acc, final_bwt, final_fwt, final_f1, final_prec, final_rec, R_matrix, R_initial


# ==========================================
# 6. MAIN: LEARNING CURVE & 2 TABLES
# ==========================================
if __name__ == "__main__":
    print("\n--- Initializing UNSW-NB15 Data ---")
    tasks_data = load_preprocessed_quantum_tasks()
    num_tasks = len(tasks_data)

    # ------------------------------------------
    # OUTPUT 1: LEARNING CURVE GRAPH
    # ------------------------------------------
    print("\n========================================================")
    print(" EXECUTING UNSW-NB15 Q-GEM RUN (For Learning Curve) ")
    print("========================================================")

    _, _, _, _, _, _, R_matrix, R_initial = run_qgem_experiment(
        seed=24,
        task_sequence=list(range(num_tasks)),
        tasks_data=tasks_data,
        num_tasks=num_tasks,
        epochs=EPOCHS_SEED,
        verbose=True
    )

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["m", "y", "g", "c", "b", "r", "orange", "brown", "pink", "gray"]

    for d in range(num_tasks):
        x_axis = list(range(num_tasks + 1))
        y_axis = [R_initial[d] * 100] + [v * 100 for v in R_matrix[:, d]]
        ax.plot(x_axis, y_axis, marker="o", markersize=8, linewidth=1.5, label=f"Task {d + 1}", color=colors[d % len(colors)])

    ax.set_title("UNSW-NB15 Q-GEM Task-Wise Accuracy Across Sequential Learning Stages", fontsize=14)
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
    # OUTPUT 2: TABLE 1 (SEEDS ROBUSTNESS - 4 EPOCHS)
    # ------------------------------------------
    print("\n========================================================")
    print(" EXECUTING ROBUSTNESS EXPERIMENTS (Generating Tables) ")
    print("========================================================\n")

    seed_list = [11, 123, 66, 24, 0]
    seed_results, seed_vals = [], []

    print(f"--> Generating Table 1: Testing UNSW-NB15 Q-GEM Seeds (Epochs={EPOCHS_SEED})...")
    for s in seed_list:
        acc, bwt, fwt, f1, prec, rec, _, _ = run_qgem_experiment(
            seed=s,
            task_sequence=list(range(num_tasks)),
            tasks_data=tasks_data,
            num_tasks=num_tasks,
            epochs=EPOCHS_SEED,
            verbose=False
        )
        seed_vals.append([acc, f1, prec, rec, bwt, fwt])
        seed_results.append({
            "Seed": str(s),
            "Avg ACC": f"{acc:.4f}",
            "F1-Score": f"{f1:.4f}",
            "Precision": f"{prec:.4f}",
            "Recall": f"{rec:.4f}",
            "BWT": f"{bwt:.4f}",
            "FWT": f"{fwt:.4f}"
        })

    avg_s = np.nanmean(seed_vals, axis=0)
    seed_results.append({
        "Seed": "average",
        "Avg ACC": f"{avg_s[0]:.4f}",
        "F1-Score": f"{avg_s[1]:.4f}",
        "Precision": f"{avg_s[2]:.4f}",
        "Recall": f"{avg_s[3]:.4f}",
        "BWT": f"{avg_s[4]:.4f}",
        "FWT": f"{avg_s[5]:.4f}"
    })

    print("\n" + "=" * 85)
    print(" TABLE 1: Full Evaluation Metrics for Different Seeds (UNSW-NB15 Q-GEM Setup)")
    print("=" * 85)
    print(pd.DataFrame(seed_results).to_string(index=False))
    print("=" * 85 + "\n")

    # ------------------------------------------
    # OUTPUT 3: TABLE 2 (TASK SEQUENCES ROBUSTNESS - 2 EPOCHS)
    # ------------------------------------------
    seq_results, seq_vals = [], []

    print(f"--> Generating Table 2: Testing Distinct UNSW-NB15 Task Sequences (Fixed Seed 24, Epochs={EPOCHS_SEQ})...")
    for seq, seq_name in build_sequence_list(num_tasks):
        acc, bwt, fwt, f1, prec, rec, _, _ = run_qgem_experiment(
            seed=24,
            task_sequence=seq,
            tasks_data=tasks_data,
            num_tasks=num_tasks,
            epochs=EPOCHS_SEQ,
            verbose=False
        )
        seq_vals.append([acc, f1, prec, rec, bwt, fwt])
        seq_results.append({
            "Task Sequence": seq_name,
            "Avg ACC": f"{acc:.4f}",
            "F1-Score": f"{f1:.4f}",
            "Precision": f"{prec:.4f}",
            "Recall": f"{rec:.4f}",
            "BWT": f"{bwt:.4f}",
            "FWT": f"{fwt:.4f}"
        })

    avg_q = np.nanmean(seq_vals, axis=0)
    seq_results.append({
        "Task Sequence": "average",
        "Avg ACC": f"{avg_q[0]:.4f}",
        "F1-Score": f"{avg_q[1]:.4f}",
        "Precision": f"{avg_q[2]:.4f}",
        "Recall": f"{avg_q[3]:.4f}",
        "BWT": f"{avg_q[4]:.4f}",
        "FWT": f"{avg_q[5]:.4f}"
    })

    print("\n" + "=" * 105)
    print(" TABLE 2: Full Evaluation Metrics for Distinct Task Sequences (UNSW-NB15 Q-GEM)")
    print("=" * 105)
    print(pd.DataFrame(seq_results).to_string(index=False))
    print("=" * 105 + "\n")