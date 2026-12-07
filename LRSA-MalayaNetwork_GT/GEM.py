
import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from scipy.optimize import nnls
from sklearn.metrics import precision_score, recall_score, f1_score

# 1. Configuration (standard GEM paper experimental settings)

FEATURE_DIM = 128
NUM_TASKS = 6
NUM_CLASSES = 2
HIDDEN_DIM = 100  # GEM paper MNIST MLP uses 100 ReLU units per hidden layer
EPOCHS = 1  # GEM paper standard single-pass continual learning protocol
SEQUENCE_EPOCHS = EPOCHS  # equal single-pass budget across task sequences
BATCH_SIZE = 10  # GEM paper uses mini-batches of 10 samples
EVAL_BATCH_SIZE = 256
LR = 0.01  # GEM paper tunes LR via grid search
GEM_MEMORY_SIZE = 64  # matches m = M/T = 1280/20 = 64 per task in GEM Table 2
OPTIMIZER = "sgd"  # GEM paper uses plain SGD
TASK_SPECIFIC_HEADS = False  # matches GEM shared-head MNIST protocol
NORMALIZE_INPUT = False  # standard classical GEM without Q-GEM amplitude normalization
SEEDS = [11, 123, 66, 24, 0]
SEQUENCES = ["321456", "234561", "436251", "123456", "246351"]
BASELINE_SEED = 24
DATA_PATH = "Data/malaya_qhat_tasks.npz"
OUT_DIR = "GEM_results"
DEVICE = torch.device("cpu")
# Small MLPs generally benefit from avoiding excessive thread overhead.
torch.set_num_threads(1)


# 2. Load the same preprocessed NPZ used by Q-GEM

def load_tasks(path=DATA_PATH):
    tasks = []
    with np.load(path, allow_pickle=False) as data:
        for task_id in range(1, NUM_TASKS + 1):
            prefixes = [k[:-len('_X_train')] for k in data.files
                        if f'task_{task_id}_' in k and k.endswith('_X_train')]
            if len(prefixes) != 1:
                raise ValueError(f'Task {task_id}: expected one prefix, found {prefixes}')
            prefix = prefixes[0]
            task = {}
            for split in ('train', 'val', 'test'):
                xkey, ykey = f'{prefix}_X_{split}', f'{prefix}_y_{split}'
                if split == 'val' and xkey not in data and ykey not in data:
                    # Also support NPZ files using the full word "validation".
                    xkey, ykey = f'{prefix}_X_validation', f'{prefix}_y_validation'
                    if xkey not in data and ykey not in data:
                        continue
                X = np.array(data[xkey], dtype=np.float32, copy=True)
                y = np.asarray(data[ykey]).reshape(-1)
                if X.ndim != 2 or X.shape[1] != FEATURE_DIM:
                    raise ValueError(f'Task {task_id} {split}: invalid X shape {X.shape}')
                if len(X) == 0 or len(X) != len(y):
                    raise ValueError(f'Task {task_id} {split}: empty or mismatched arrays')
                if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
                    raise ValueError(f'Task {task_id} {split}: nonfinite X or invalid labels')
                if set(np.unique(y)) != {0, 1}:
                    raise ValueError(f'Task {task_id} {split}: both classes are required')
                norms = np.linalg.norm(X.astype(np.float64), axis=1, keepdims=True)
                zero = norms[:, 0] == 0
                if zero.any():
                    X[zero] = 1.0 / np.sqrt(FEATURE_DIM)
                    norms[zero] = 1.0
                if NORMALIZE_INPUT:
                    X = (X / norms).astype(np.float32)
                task[split] = (torch.from_numpy(X).to(DEVICE),
                               torch.from_numpy(y.astype(np.int64)).to(DEVICE))
            tasks.append(task)
            print(f'Task {task_id}: ' + ', '.join(f'{s}={len(v[1])}' for s, v in task.items()))
    return tasks


# 3. Simple classical neural network; no PennyLane or quantum circuit
class GEMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(FEATURE_DIM, HIDDEN_DIM), nn.ReLU())
        if TASK_SPECIFIC_HEADS:
            self.heads = nn.ModuleList([nn.Linear(HIDDEN_DIM, NUM_CLASSES)
                                        for _ in range(NUM_TASKS)])
        else:
            self.head = nn.Linear(HIDDEN_DIM, NUM_CLASSES)

    def forward(self, x, task_id):
        h = self.features(x)
        return self.heads[task_id](h) if TASK_SPECIFIC_HEADS else self.head(h)


# 4. GEM gradient utilities: fixed parameter order, including unused heads

def flat_gradient(model):
    return torch.cat([p.grad.detach().reshape(-1).clone() if p.grad is not None
                      else torch.zeros_like(p).reshape(-1) for p in model.parameters()])


def set_gradient(model, g):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.grad = g[offset:offset+n].view_as(p).clone()
        offset += n


def project_gradient(g, past_grads):
    """Zero-margin GEM: min ||z-g||^2 / 2 subject to G z >= 0.
    NNLS solves its dual (original GEM, equations 8 and 11).
    """
    G = past_grads.detach().cpu().numpy().astype(np.float64)
    g_np = g.detach().cpu().numpy().astype(np.float64)
    if np.all(G @ g_np >= 0):
        return g
    v, _ = nnls(G.T, -g_np)
    z = g_np + G.T @ v
    if np.min(G @ z) < -1e-8 * max(1.0, np.linalg.norm(G) * np.linalg.norm(z)):
        raise RuntimeError('GEM projection failed its feasibility check')
    return torch.as_tensor(z, dtype=g.dtype, device=g.device)


# 5. Evaluation: accuracy, macro precision, recall and F1
@torch.no_grad()
def evaluate(model, task, task_id, split='test'):
    model.eval()
    X, y = task[split]
    preds = torch.cat([model(x, task_id).argmax(1)
                       for x in X.split(EVAL_BATCH_SIZE)])
    y, preds = y.cpu().numpy(), preds.cpu().numpy()
    return np.array([
        np.mean(preds == y),
        precision_score(y, preds, labels=[0, 1], average='macro', zero_division=0),
        recall_score(y, preds, labels=[0, 1], average='macro', zero_division=0),
        f1_score(y, preds, labels=[0, 1], average='macro', zero_division=0),
    ])


def decode_sequence(sequence):
    seq = [int(c)-1 for c in sequence]
    if sorted(seq) != list(range(NUM_TASKS)):
        raise ValueError(f'Invalid task sequence: {sequence}')
    return seq


# 6. GEM continual learning training

def run_cl_experiment(seed, sequence, tasks, epochs=EPOCHS, verbose=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    seq = decode_sequence(sequence)
    model = GEMClassifier().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    memory = []  # each item stores the actual dataset ID and its training examples

    # Rows = completed training steps; columns = original dataset IDs (0..5).
    R = np.full((NUM_TASKS, NUM_TASKS, 4), np.nan)
    initial = np.array([evaluate(model, t, i)[0] for i, t in enumerate(tasks)])
    for step, task_id in enumerate(seq):
        X, y = tasks[task_id]['train']
        if OPTIMIZER == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=LR)
        elif OPTIMIZER == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=LR)
        else:
            raise ValueError(f'Unknown optimizer: {OPTIMIZER}')

        if verbose:
            print(f'\n--- Step {step+1}/{NUM_TASKS}: Task {task_id+1} ---')
        for epoch in range(epochs):
            model.train()
            for idx in torch.randperm(len(y)).split(BATCH_SIZE):
                # Current-task gradient
                model.zero_grad(set_to_none=True)
                loss_fn(model(X[idx], task_id), y[idx]).backward()
                g = flat_gradient(model)

                # One reference gradient for every previous task
                past_grads = []
                for old_id, mem_x, mem_y in memory:
                    model.zero_grad(set_to_none=True)
                    loss_fn(model(mem_x, old_id), mem_y).backward()
                    past_grads.append(flat_gradient(model))

                if past_grads:
                    g = project_gradient(g, torch.stack(past_grads))
                set_gradient(model, g)
                optimizer.step()

            # Validation is diagnostic only; it never changes the training schedule.
            if verbose and 'val' in tasks[task_id]:
                val_acc = evaluate(model, tasks[task_id], task_id, 'val')[0]
                print(f'  Epoch {epoch+1}/{epochs} | Val ACC: {val_acc:.4f}')

        # Store random training examples, as in the supplied Q-GEM code.
        idx = torch.randperm(len(y))[:GEM_MEMORY_SIZE]
        memory.append((task_id, X[idx].clone(), y[idx].clone()))

        # Original GEM evaluation protocol: test all tasks after each completed task.
        for j, task in enumerate(tasks):
            R[step, j] = evaluate(model, task, j)
        if verbose:
            acc, prec, rec, f1 = R[step, seq[:step+1]].mean(axis=0)
            bwt = np.mean([R[step, seq[k], 0] - R[k, seq[k], 0]
                           for k in range(step)]) if step else 0.0
            fwt = np.mean([R[k-1, seq[k], 0] - initial[seq[k]]
                           for k in range(1, step+1)]) if step else 0.0
            print(f'End Step {step+1} | Acc: {acc:.4f} | F1: {f1:.4f} | '
                  f'Prec: {prec:.4f} | Rec: {rec:.4f} | BWT: {bwt:.4f} | FWT: {fwt:.4f}')

    acc, prec, rec, f1 = R[-1].mean(axis=0)
    bwt = np.mean([R[-1, seq[k], 0] - R[k, seq[k], 0] for k in range(NUM_TASKS-1)])
    fwt = np.mean([R[k-1, seq[k], 0] - initial[seq[k]] for k in range(1, NUM_TASKS)])
    return np.array([acc, f1, prec, rec, bwt, fwt]), R[:, :, 0], initial


# 7. Learning curve (same style as Q-GEM, with corrected pre-task point)

def plot_learning_curve(R, initial, sequence):
    seq = decode_sequence(sequence)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['m', 'y', 'g', 'c', 'b', 'r']
    for step, task_id in enumerate(seq):
        # At step > 0 use the actual accuracy after the preceding task,
        # not the random-initialization accuracy at an incorrect x-coordinate.
        before = initial[task_id] if step == 0 else R[step-1, task_id]
        values = np.r_[before, R[step:, task_id]] * 100
        ax.plot(range(step, NUM_TASKS+1), values, marker='.', markersize=8,
                linewidth=1.5, color=colors[step], label=f'Task {task_id+1}')
    ax.set(xlabel='task', ylabel='accuracy (%)', ylim=(0, 105),
           xticks=range(NUM_TASKS+1), title='GEM Implementation: Accuracy per Task')
    ax.legend(loc='upper left', framealpha=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'GEM_learning_curve.png'), dpi=300)
    plt.show()
    plt.close(fig)


# 8. Tables (identical column names and average row to Q-GEM)
METRICS = ['Avg ACC', 'F1-Score', 'Precision', 'Recall', 'BWT', 'FWT']


def report_table(labels, values, label_column, title, filename):
    values = np.asarray(values)
    df = pd.DataFrame(np.vstack([values, values.mean(axis=0)]), columns=METRICS)
    df.insert(0, label_column, [str(x) for x in labels] + ['average'])
    print('\n' + '=' * 95 + '\n' + title)
    print(df.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('=' * 95)
    df.to_csv(os.path.join(OUT_DIR, filename), index=False, float_format='%.8f')
    return df


def main(path=DATA_PATH):
    os.makedirs(OUT_DIR, exist_ok=True)
    tasks = load_tasks(path)
    print(f'\n--- Classical GEM | Device: {DEVICE} | Optimizer: {OPTIMIZER} ---')
    print(f'Trainable parameters: {sum(p.numel() for p in GEMClassifier().parameters())}')
    print(f'Head protocol: {"task-specific" if TASK_SPECIFIC_HEADS else "shared"}')

    print('\nEXECUTING GEM RUN (For Learning Curve)')
    metrics, R, initial = run_cl_experiment(BASELINE_SEED, '123456', tasks)
    pd.DataFrame(R, index=[f'Step {i}' for i in range(1, NUM_TASKS+1)],
                 columns=[f'Task {i}' for i in range(1, NUM_TASKS+1)]).to_csv(
                     os.path.join(OUT_DIR, 'GEM_accuracy_matrix.csv'))
    pd.DataFrame([metrics], columns=METRICS).to_csv(
        os.path.join(OUT_DIR, 'GEM_baseline_metrics.csv'), index=False)
    plot_learning_curve(R, initial, '123456')

    print('\nGenerating Table 1: Testing GEM Method Seeds...')
    seed_values = []
    for seed in SEEDS:
        print(f'  Seed {seed}', flush=True)
        seed_values.append(run_cl_experiment(seed, '234561', tasks, EPOCHS, False)[0])
    report_table(SEEDS, seed_values, 'Seed',
                 'TABLE 1: Full Evaluation Metrics for Different Seeds (GEM Setup)',
                 'GEM_table1_seeds.csv')

    print('\nGenerating Table 2: Testing Distinct Task Sequences (Fixed Seed 24)...')
    seq_values = []
    for sequence in SEQUENCES:
        print(f'  Sequence {sequence}', flush=True)
        seq_values.append(run_cl_experiment(BASELINE_SEED, sequence, tasks,
                                            SEQUENCE_EPOCHS, False)[0])
    report_table(SEQUENCES, seq_values, 'Task Sequence',
                 'TABLE 2: Full Evaluation Metrics for Distinct Task Sequences (GEM)',
                 'GEM_table2_sequences.csv')
    print(f'\nResults saved to {os.path.abspath(OUT_DIR)}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_PATH)