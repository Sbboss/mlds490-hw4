#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> float:
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = (2 * tp + fp + fn)
        if denom == 0:
            continue
        f1s.append((2 * tp) / denom)
    return float(np.mean(f1s)) if f1s else 0.0


def image_hashes(x: np.ndarray):
    flat = np.ascontiguousarray(x).reshape(x.shape[0], -1)
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in flat]


def make_model(activation: str) -> torch.nn.Module:
    if activation == "relu":
        act = torch.nn.ReLU()
    elif activation == "sigmoid":
        act = torch.nn.Sigmoid()
    elif activation == "tanh":
        act = torch.nn.Tanh()
    else:
        raise ValueError(f"unknown activation: {activation}")

    return torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(784, 128),
        act,
        torch.nn.Linear(128, 10),
    )


def fit_eval(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    batch_size: int,
    activation: str,
    device: str,
    seed: int = 0,
    lr: float = 0.03,
    max_epochs: int = 100,
    patience: int = 5,
    min_delta: float = 1e-3,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = make_model(activation).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    x_tr = torch.tensor(train_x, dtype=torch.float32)
    y_tr = torch.tensor(train_y, dtype=torch.long)
    x_va = torch.tensor(val_x, dtype=torch.float32, device=device)

    g = torch.Generator()
    g.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_tr, y_tr),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    converged = False

    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(x_va).argmax(dim=1).cpu().numpy()
        f1 = macro_f1(val_y, pred)

        if f1 >= best_f1 + min_delta:
            best_f1 = f1
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            converged = True
            break

    seconds = time.perf_counter() - start
    epochs_run = epoch

    return {
        "seconds": seconds,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_f1": best_f1,
        "converged": converged,
    }


def infer_image_layout(x: np.ndarray) -> str:
    if x.ndim == 3 and x.shape[1:] == (28, 28):
        return "28x28"
    if x.ndim == 2 and x.shape[1] == 784:
        return "flat-784"
    return f"other({x.shape})"


def sha256_of_int_array(arr: np.ndarray) -> str:
    arr = np.asarray(arr, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--figures-dir", type=Path, default=Path("figures"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timing-lr", type=float, default=0.03)
    args = p.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    train_x = np.load(args.data_dir / "train_X.npy")
    train_y = np.load(args.data_dir / "train_y.npy")
    test_x = np.load(args.data_dir / "test_X.npy")
    test_y = np.load(args.data_dir / "test_y.npy")

    train_counts = np.bincount(train_y.astype(int), minlength=10)
    test_counts = np.bincount(test_y.astype(int), minlength=10)

    xs = np.arange(10)
    width = 0.42
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(xs - width / 2, train_counts, width=width, label="train")
    ax.bar(xs + width / 2, test_counts, width=width, label="test")
    ax.set_xlabel("class")
    ax.set_ylabel("count")
    ax.set_title("Class Counts")
    ax.set_xticks(xs)
    ax.legend()
    fig.tight_layout()
    class_plot_path = args.figures_dir / "class_counts.png"
    fig.savefig(class_plot_path, dpi=200)
    plt.close(fig)

    tr_hashes = image_hashes(train_x)
    te_hashes = image_hashes(test_x)
    tr_ctr = Counter(tr_hashes)
    te_ctr = Counter(te_hashes)

    train_unique = len(tr_ctr)
    train_dup_extra = int(len(tr_hashes) - train_unique)
    train_dup_groups = int(sum(1 for v in tr_ctr.values() if v > 1))
    train_dup_pairs = int(sum(v * (v - 1) // 2 for v in tr_ctr.values() if v > 1))

    overlap_keys = set(tr_ctr).intersection(te_ctr)
    overlap_unique = len(overlap_keys)
    overlap_pairs = int(sum(tr_ctr[k] * te_ctr[k] for k in overlap_keys))
    overlap_train_samples = int(sum(tr_ctr[k] for k in overlap_keys))
    overlap_test_samples = int(sum(te_ctr[k] for k in overlap_keys))

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    split_train_idx, split_val_idx = next(sss.split(train_x, train_y))

    split_json_path = args.results_dir / "split_indices.json"
    with split_json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "train_indices": split_train_idx.tolist(),
                "val_indices": split_val_idx.tolist(),
            },
            f,
        )

    split_train_hash = sha256_of_int_array(split_train_idx)
    split_val_hash = sha256_of_int_array(split_val_idx)
    split_disjoint = len(set(split_train_idx).intersection(set(split_val_idx))) == 0

    cpu_cores = os.cpu_count()
    gpu_exists = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_exists else "N/A"

    x_tr = train_x[split_train_idx]
    y_tr = train_y[split_train_idx]
    x_va = train_x[split_val_idx]
    y_va = train_y[split_val_idx]

    cpu_probe = fit_eval(x_tr, y_tr, x_va, y_va, 128, "relu", "cpu", seed=args.seed, lr=args.timing_lr)
    selected_device = "cpu"
    gpu_probe = None
    if gpu_exists:
        gpu_probe = fit_eval(x_tr, y_tr, x_va, y_va, 128, "relu", "cuda", seed=args.seed, lr=args.timing_lr)
        if gpu_probe["seconds"] <= 0.8 * cpu_probe["seconds"]:
            selected_device = "cuda"

    timing_rows = []
    for activation in ["relu", "sigmoid", "tanh"]:
        for batch_size in [16, 1024]:
            result = fit_eval(
                x_tr,
                y_tr,
                x_va,
                y_va,
                batch_size,
                activation,
                selected_device,
                seed=args.seed,
                lr=args.timing_lr,
            )
            timing_rows.append(
                {
                    "activation": activation,
                    "B": batch_size,
                    "seconds": result["seconds"],
                    "epochs_run": result["epochs_run"],
                    "best_epoch": result["best_epoch"],
                    "best_f1": result["best_f1"],
                    "converged": result["converged"],
                }
            )

    timing_csv = args.results_dir / "timing_probe_cp0.csv"
    with timing_csv.open("w", encoding="utf-8") as f:
        f.write("activation,B,seconds,epochs_run,best_epoch,best_f1,converged\n")
        for r in timing_rows:
            f.write(
                f"{r['activation']},{r['B']},{r['seconds']:.6f},{r['epochs_run']},{r['best_epoch']},{r['best_f1']:.6f},{int(r['converged'])}\n"
            )

    bg0 = float(np.mean(train_x == 0.0))
    bg1 = float(np.mean(train_x == 1.0))
    bg_value = 0.0 if bg0 >= bg1 else 1.0

    b1024_gt_ntrain = 1024 > len(split_train_idx)

    lines = []
    lines.append("# CP0 Data Report")
    lines.append("")
    lines.append("## Array shapes, dtypes, ranges")
    lines.append("")
    lines.append("| array | shape | dtype | min | max |")
    lines.append("|---|---:|---|---:|---:|")
    for name, arr in [("train_X", train_x), ("train_y", train_y), ("test_X", test_x), ("test_y", test_y)]:
        lines.append(f"| {name} | {tuple(arr.shape)} | {arr.dtype} | {np.min(arr):.6g} | {np.max(arr):.6g} |")
    lines.append("")
    lines.append(f"- Image layout: `{infer_image_layout(train_x)}`")
    lines.append(f"- Mean pixel value (train_X): `{np.mean(train_x):.6f}`")
    lines.append(f"- Background estimate by exact-match frequency: value `0.0` fraction `{bg0:.6f}`, value `1.0` fraction `{bg1:.6f}` -> dominant background `{bg_value}`")
    lines.append("")

    lines.append("## Dataset sizes and class counts")
    lines.append("")
    lines.append(f"- n_train: `{len(train_y)}`")
    lines.append(f"- n_test: `{len(test_y)}`")
    lines.append(f"- Majority-class rate in test: `{np.max(test_counts) / np.sum(test_counts):.6f}`")
    lines.append(f"- Class count plot: `{class_plot_path.as_posix()}`")
    lines.append("")
    lines.append("| class | train_count | test_count |")
    lines.append("|---:|---:|---:|")
    for c in range(10):
        lines.append(f"| {c} | {int(train_counts[c])} | {int(test_counts[c])} |")
    lines.append("")

    lines.append("## Duplicate and overlap analysis")
    lines.append("")
    lines.append(f"- Train unique images: `{train_unique}`")
    lines.append(f"- Train duplicate groups (hash count > 1): `{train_dup_groups}`")
    lines.append(f"- Train duplicate extra samples (n - unique): `{train_dup_extra}`")
    lines.append(f"- Train duplicate pairs: `{train_dup_pairs}`")
    lines.append(f"- Train/Test unique-overlap image hashes: `{overlap_unique}`")
    lines.append(f"- Train/Test overlap pairs: `{overlap_pairs}`")
    lines.append(f"- Train samples with image present in test: `{overlap_train_samples}`")
    lines.append(f"- Test samples with image present in train: `{overlap_test_samples}`")
    lines.append("")

    lines.append("## Stratified 80/20 split (seed=0)")
    lines.append("")
    lines.append(f"- train split size: `{len(split_train_idx)}`")
    lines.append(f"- val split size: `{len(split_val_idx)}`")
    lines.append(f"- disjoint train/val: `{split_disjoint}`")
    lines.append(f"- split indices file: `{split_json_path.as_posix()}`")
    lines.append(f"- SHA-256(train_indices int64 bytes): `{split_train_hash}`")
    lines.append(f"- SHA-256(val_indices int64 bytes): `{split_val_hash}`")
    lines.append("")

    lines.append("## Hardware and device policy")
    lines.append("")
    lines.append(f"- CPU cores: `{cpu_cores}`")
    lines.append(f"- GPU available: `{gpu_exists}`")
    lines.append(f"- GPU name: `{gpu_name}`")
    lines.append(f"- Device probe lr (temporary for CP0 timing only): `{args.timing_lr}`")
    lines.append(f"- Device probe (B=128, relu, seed=0): CPU `{cpu_probe['seconds']:.3f}s` / `{cpu_probe['epochs_run']}` epochs")
    if gpu_probe is not None:
        lines.append(f"- Device probe (B=128, relu, seed=0): GPU `{gpu_probe['seconds']:.3f}s` / `{gpu_probe['epochs_run']}` epochs")
    lines.append(f"- Selected device for CP0 timing: `{selected_device}`")
    lines.append("")

    lines.append("## Timing probe (full fitness eval to convergence rule)")
    lines.append("")
    lines.append("| activation | B | seconds | epochs_run | best_epoch | best_f1 | converged |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in timing_rows:
        lines.append(f"| {r['activation']} | {r['B']} | {r['seconds']:.3f} | {r['epochs_run']} | {r['best_epoch']} | {r['best_f1']:.6f} | {str(r['converged'])} |")
    lines.append("")
    lines.append(f"- Timing CSV: `{timing_csv.as_posix()}`")
    lines.append(f"- B=1024 > n_train_split ({len(split_train_idx)}): `{b1024_gt_ntrain}`")

    report_path = args.results_dir / "data_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
