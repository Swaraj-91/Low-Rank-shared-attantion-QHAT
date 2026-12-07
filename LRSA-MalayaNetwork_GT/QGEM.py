import os
import math
import random
import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize
from sklearn.metrics import precision_score, recall_score, f1_score

# Optimize PyTorch CPU core usage for Quantum Simulations
torch.set_num_threads(os.cpu_count() or 1)

# ==========================================
# 1. HYPERPARAMETERS & SETUP
# ==========================================
NUM_QUBITS = 7 
FEATURE_DIM = 2 ** NUM_QUBITS 
NUM_TASKS_EXPECTED = 6 
NUM_CLASSES = 2 
EPOCHS = 4

# Batch size matched to paper specifications
BATCH_SIZE = 4 
EVAL_BATCH_SIZE = 256
LR = 0.01

# --- GEM HYPERPARAMETERS ---
GEM_MEMORY_SIZE = 64  # Number of samples to retain in episodic memory per task
GEM_MARGIN = 0.0      # Minimum margin for the dot product (usually 0.0)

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

def load_preprocessed_quantum_tasks(npz_path="Data/malaya_qhat_tasks.npz", max_tasks=NUM_TASKS_EXPECTED, feature_dim=FEATURE_DIM):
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
            (torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
            (torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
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
    qml.AmplitudeEmbedding(features=inputs, wires=range(NUM_QUBITS), normalize=True)
    
    # Layer 1: Rx(\theta_{i, 1})
    for i in range(NUM_QUBITS):
        qml.RX(weights[i, 0], wires=i)
        
    # Layer 2: Rz(\theta_{i, 2})
    for i in range(NUM_QUBITS):
        qml.RZ(weights[i, 1], wires=i)
        
    # Entanglement block repeated twice (k=1 to 2)
    for k in range(2):
        for i in range(NUM_QUBITS // 2):
            qml.CNOT(wires=[2*i, 2*i+1])
        for i in range((NUM_QUBITS - 1) // 2):
            qml.CNOT(wires=[2*i+1, 2*i+2])
            
    # Layer 3: Rz(\theta_{i, 3})
    for i in range(NUM_QUBITS):
        qml.RZ(weights[i, 2], wires=i)
        
    # Layer 4: Rx(\theta_{i, 4})
    for i in range(NUM_QUBITS):
        qml.RX(weights[i, 3], wires=i)
        
    return [qml.expval(qml.PauliZ(i)) for i in range(NUM_QUBITS)]

# ==========================================
# 5. GEM HYBRID MODEL (Unified Architecture)
# ==========================================
class GEMQuantumClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.q_weights = nn.Parameter(torch.randn(NUM_QUBITS, 4))
        
        # Note: hidden size 8 is a design choice, as the paper does not specify the exact width
        self.fc1 = nn.Linear(NUM_QUBITS, 8)
        self.relu = nn.ReLU()
        
        # STRICT BASELINE: A single, shared output head for all tasks. No skip connections.
        self.fc2 = nn.Linear(8, NUM_CLASSES)

    def forward(self, x, dataset_idx):
        if x.ndim == 1:
            x = x.unsqueeze(0)
            
        x_cpu = x.to(dtype=torch.float32, device="cpu")
        
        # Native Pennylane Batching
        circuit_out = quantum_circuit(x_cpu, self.q_weights)
        if isinstance(circuit_out, (list, tuple)):
            q_out = torch.stack(circuit_out, dim=1).float() if circuit_out[0].ndim == 1 else torch.stack(circuit_out, dim=0).unsqueeze(0).float()
        else:
            q_out = circuit_out.float() if circuit_out.ndim == 2 else circuit_out.unsqueeze(0).float()
            
        q_out = q_out.to(x.device)
        
        # Classical post-processing network applied to quantum measurement vector z
        hidden = self.relu(self.fc1(q_out))
        # Note: dataset_idx is ignored since there is only one shared head
        return self.fc2(hidden)

# ==========================================
# 6. GEM PROJECTOR HELPER
# ==========================================
def project_gradient(g, past_grads):
    """
    Solves the GEM QP Dual problem using Non-Negative Least Squares (NNLS).
    Minimizes || G^T v - (-g) ||^2 subject to v >= 0.
    """
    G = past_grads.cpu().numpy()  # Shape: (num_past_tasks, num_params)
    g_np = g.cpu().numpy()        # Shape: (num_params,)
    
    # scipy nnls solves min || A v - b ||^2 subject to v >= 0
    # We map A = G^T and b = -g
    v, _ = scipy.optimize.nnls(G.T, -g_np)
    
    v_torch = torch.tensor(v, dtype=torch.float32, device=g.device)
    # Recover primal projection: z = g + G^T v
    tilde_g = g + torch.mv(past_grads.t(), v_torch)
    return tilde_g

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
# 8. CORE TRAINING FUNCTION
# ==========================================
def run_cl_experiment(seed, task_sequence, tasks_data, num_tasks, verbose=True, epochs=EPOCHS):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    
    task_sequence = validate_task_sequence(task_sequence, num_tasks)
    model = GEMQuantumClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    
    R_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    F1_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    Prec_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    Rec_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    epoch_learning_curve = []
    
    # GEM Memory Bank to store past task samples
    episodic_memory = []
    
    if verbose:
        print(f"\n>>> Starting GEM Run | Seed: {seed} | Sequence: {task_sequence} | Epochs: {epochs} <<<")
        
    R_initial = np.full(num_tasks, np.nan, dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for dataset_idx in range(num_tasks):
            acc, _, _, _ = evaluate_model_on_task(model, dataset_idx, tasks_data)
            R_initial[dataset_idx] = acc
            
    last_avg_acc, last_bwt, last_fwt = float("nan"), float("nan"), float("nan")
    last_avg_f1, last_avg_prec, last_avg_rec = float("nan"), float("nan"), float("nan")
    
    for current_task_step, dataset_idx in enumerate(task_sequence):
        if verbose: print(f"\n--- Training Task Step {current_task_step + 1}/{num_tasks} (Dataset {dataset_idx}) ---")
        
        (X_train, y_train), (X_test, y_test) = tasks_data[dataset_idx]
        if len(X_train) == 0:
            continue
            
        optimizer = optim.Adam(model.parameters(), lr=LR)
            
        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(len(X_train))
            X_train_shuffled = X_train[perm]
            y_train_shuffled = y_train[perm]
            
            for start in range(0, len(X_train_shuffled), BATCH_SIZE):
                end = min(start + BATCH_SIZE, len(X_train_shuffled))
                batch_X = X_train_shuffled[start:end].to(device)
                batch_y = y_train_shuffled[start:end].to(device)
                
                # Forward & backward pass for current task
                model.zero_grad()
                outputs = model(batch_X, dataset_idx)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # --- GEM GRADIENT PROJECTION ---
                if current_task_step > 0:
                    # Flatten current gradients
                    g = torch.cat([p.grad.data.clone().view(-1) for p in model.parameters() if p.grad is not None])
                    past_grads = []
                    
                    # Compute gradients for each past task using memory buffer
                    for t_idx, memory in enumerate(episodic_memory):
                        model.zero_grad()
                        mem_outputs = model(memory['X'], t_idx)
                        mem_loss = criterion(mem_outputs, memory['y'])
                        mem_loss.backward()
                        
                        gk = torch.cat([p.grad.data.clone().view(-1) for p in model.parameters() if p.grad is not None])
                        past_grads.append(gk)
                        
                    past_grads = torch.stack(past_grads)
                    dot_products = torch.mv(past_grads, g)
                    
                    # If interference detected (dot product < margin)
                    if (dot_products < GEM_MARGIN).any():
                        tilde_g = project_gradient(g, past_grads)
                        # Overwrite model parameters with projected gradients
                        idx = 0
                        for p in model.parameters():
                            if p.grad is not None:
                                numel = p.numel()
                                p.grad.data.copy_(tilde_g[idx:idx+numel].view_as(p))
                                idx += numel
                    else:
                        # Restore original task gradient since it was overwritten by past task computations
                        idx = 0
                        for p in model.parameters():
                            if p.grad is not None:
                                numel = p.numel()
                                p.grad.data.copy_(g[idx:idx+numel].view_as(p))
                                idx += numel
                
                optimizer.step()
                
            model.eval()
            with torch.no_grad():
                acc, _, _, _ = evaluate_model_on_task(model, dataset_idx, tasks_data)
                epoch_learning_curve.append((current_task_step + 1, epoch + 1, acc))
                
        # --- GEM MEMORY POPULATION ---
        if verbose: print(f"  > Saving Task {dataset_idx} to Episodic Memory...")
        mem_size = min(GEM_MEMORY_SIZE, len(X_train))
        mem_indices = torch.randperm(len(X_train))[:mem_size]
        episodic_memory.append({
            'X': X_train[mem_indices].to(device),
            'y': y_train[mem_indices].to(device)
        })
                
        model.eval()
        with torch.no_grad():
            for eval_step in range(num_tasks):
                eval_dataset_idx = task_sequence[eval_step]
                acc, prec, rec, f1 = evaluate_model_on_task(model, eval_dataset_idx, tasks_data)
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
            bwt_terms = [R_matrix[current_task_step, task_sequence[k]] - R_matrix[k, task_sequence[k]] for k in range(current_task_step) if np.isfinite(R_matrix[current_task_step, task_sequence[k]]) and np.isfinite(R_matrix[k, task_sequence[k]])]
            step_bwt = safe_nanmean(bwt_terms) if bwt_terms else 0.0
            fwt_terms = [R_matrix[k - 1, task_sequence[k]] - R_initial[task_sequence[k]] for k in range(1, current_task_step + 1) if np.isfinite(R_matrix[k - 1, task_sequence[k]]) and np.isfinite(R_initial[task_sequence[k]])]
            step_fwt = safe_nanmean(fwt_terms) if fwt_terms else 0.0
        else:
            step_bwt, step_fwt = 0.0, 0.0
            
        if verbose:
            print(f"End Step {current_task_step + 1} | Acc: {last_avg_acc:.4f} | F1: {last_avg_f1:.4f} | Prec: {last_avg_prec:.4f} | Rec: {last_avg_rec:.4f} | BWT (rolling): {step_bwt:.4f} | FWT (rolling): {step_fwt:.4f}")
            
    final_bwt, final_fwt = 0.0, 0.0
    if num_tasks > 1:
        final_bwt_terms = [R_matrix[-1, task_sequence[k]] - R_matrix[k, task_sequence[k]] for k in range(num_tasks - 1) if np.isfinite(R_matrix[-1, task_sequence[k]]) and np.isfinite(R_matrix[k, task_sequence[k]])]
        final_bwt = safe_nanmean(final_bwt_terms) if final_bwt_terms else 0.0
        final_fwt_terms = [R_matrix[k - 1, task_sequence[k]] - R_initial[task_sequence[k]] for k in range(1, num_tasks) if np.isfinite(R_matrix[k - 1, task_sequence[k]]) and np.isfinite(R_initial[task_sequence[k]])]
        final_fwt = safe_nanmean(final_fwt_terms) if final_fwt_terms else 0.0
        
    return last_avg_acc, final_bwt, final_fwt, last_avg_f1, last_avg_prec, last_avg_rec, R_matrix, R_initial, epoch_learning_curve

# ==========================================
# 9. MAIN EXECUTION & EXPERIMENTS
# ==========================================
if __name__ == "__main__":
    print("\n--- Initializing Data ---")
    tasks_data = load_preprocessed_quantum_tasks()
    num_tasks = len(tasks_data)
    
    baseline_seed = 24
    baseline_sequence = list(range(num_tasks))
    
    print("\n========================================================")
    print(" EXECUTING GEM RUN (For Learning Curve) ")
    print("========================================================")
    
    final_acc, final_bwt, final_fwt, final_f1, final_prec, final_rec, R_matrix, R_initial, epoch_learning_curve = run_cl_experiment(
        seed=baseline_seed, 
        task_sequence=baseline_sequence,
        tasks_data=tasks_data,
        num_tasks=num_tasks,
        verbose=True
    )
    
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['m', 'y', 'g', 'c', 'b', 'r', 'orange', 'brown']
    
    for seq_step in range(num_tasks):
        dataset_idx = baseline_sequence[seq_step]
        x_axis = range(seq_step, num_tasks + 1) 
        initial_acc = R_initial[dataset_idx] * 100.0 if np.isfinite(R_initial[dataset_idx]) else np.nan
        y_axis = [initial_acc] + [R_matrix[step, dataset_idx] * 100 if np.isfinite(R_matrix[step, dataset_idx]) else np.nan for step in range(seq_step, num_tasks)]
        
        ax.plot(x_axis, y_axis, marker='.', markersize=8, linewidth=1.5, label=f'Task {seq_step+1}', color=colors[seq_step % len(colors)])
        
    ax.set_xlabel('task', fontsize=14)
    ax.set_ylabel('average accuracy', fontsize=14)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(num_tasks + 1))
    ax.tick_params(axis='both', which='major', labelsize=12)
    
    for spine in ax.spines.values():
        spine.set_edgecolor('#B0B0B0')
        spine.set_linewidth(1.0)
        
    ax.legend(loc='upper left', fontsize=12, framealpha=0.8, edgecolor='#E0E0E0')
    plt.title("GEM Implementation: Average Accuracy per Task")
    plt.tight_layout()
    plt.show()

# ==========================================
# 10. ROBUSTNESS EXPERIMENTS: SEEDS AND SEQUENCES
# ==========================================
    print("\n========================================================")
    print(" EXECUTING ROBUSTNESS EXPERIMENTS (Generating Tables) ")
    print(" Note: Execution is accelerated via batching.")
    print("========================================================\n")
    
    seed_list = [11, 123, 66, 24, 0] 
    table_1_sequence = list(range(1, num_tasks)) + [0] if num_tasks > 1 else [0]
    
    seed_results = []
    seed_accs, seed_f1s, seed_precs, seed_recs, seed_bwts, seed_fwts = [], [], [], [], [], []
    
    print("--> Generating Table 1: Testing GEM Method Seeds...")
    for s in seed_list:
        acc, bwt, fwt, f1, prec, rec, _, _, _ = run_cl_experiment(
            seed=s, task_sequence=table_1_sequence, tasks_data=tasks_data, num_tasks=num_tasks, verbose=False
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
    print("\n" + "="*85)
    print(" TABLE 1: Full Evaluation Metrics for Different Seeds (GEM Setup)")
    print("="*85)
    print(df_seeds.to_string(index=False))
    print("="*85 + "\n")
    
    sequence_list = build_sequence_list(num_tasks)
    seq_results = []
    seq_metric_values = []
    
    print("--> Generating Table 2: Testing Distinct Task Sequences (Fixed Seed 24)...")
    for seq, seq_name in sequence_list:
        acc, bwt, fwt, f1, prec, rec, _, _, _ = run_cl_experiment(
            seed=24, task_sequence=seq, tasks_data=tasks_data, num_tasks=num_tasks, verbose=False, epochs=2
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
    print(" TABLE 2: Full Evaluation Metrics for Distinct Task Sequences (GEM)")
    print("=" * 95)
    print(df_seqs.to_string(index=False))
    print("=" * 95 + "\n")