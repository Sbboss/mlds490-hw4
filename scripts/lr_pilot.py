#!/usr/bin/env python3
"""Run preprocessing x learning-rate pilot (A3)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from core.config import MAX_EPOCHS, MIN_DELTA, MIN_EPOCHS, PATIENCE
from core.data import load_arrays, load_or_create_split_indices, preprocess_images
from core.determinism import configure_determinism
from core.train import train_with_early_stopping


def write_env(results_dir: Path, device: str) -> None:
    env = {
        "python": os.popen("python --version").read().strip(),
        "pip_freeze": os.popen("pip freeze").read().splitlines(),
        "cpu_count": os.cpu_count(),
        "device": device,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    if torch.cuda.is_available():
        env["gpu_name"] = torch.cuda.get_device_name(0)
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            ).splitlines()[0]
            env["nvidia_driver"] = driver.strip()
        except Exception:
            env["nvidia_driver"] = "unknown"
    (results_dir / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")


def choose_best(summary_rows: list[dict]) -> dict:
    # Highest mean first. Ties within 0.005 -> smaller lr, then raw over inverted.
    best_mean = max(r["mean_best_f1"] for r in summary_rows)
    tie_rows = [r for r in summary_rows if best_mean - r["mean_best_f1"] <= 0.005]
    tie_rows.sort(key=lambda r: (r["lr"], 0 if r["preprocessing"] == "raw" else 1))
    return tie_rows[0]


def plot_curves_for_choice(
    detail_rows: list[dict],
    chosen_preproc: str,
    chosen_lr: float,
    out_path: Path,
) -> None:
    acts = ["relu", "sigmoid", "tanh"]
    batches = [16, 128, 1024]
    fig, axes = plt.subplots(len(acts), len(batches), figsize=(10, 8), sharex=False, sharey=True)
    for i, act in enumerate(acts):
        for j, batch_size in enumerate(batches):
            ax = axes[i, j]
            row = next(
                r
                for r in detail_rows
                if r["preprocessing"] == chosen_preproc
                and abs(r["lr"] - chosen_lr) < 1e-12
                and r["activation"] == act
                and r["B"] == batch_size
                and r["seed"] == 0
            )
            curve = row["val_curve"]
            ax.plot(np.arange(1, len(curve) + 1), curve, lw=1.5)
            ax.set_title(f"{act}, B={batch_size}")
            if i == len(acts) - 1:
                ax.set_xlabel("epoch")
            if j == 0:
                ax.set_ylabel("val macro-F1")
            ax.grid(alpha=0.25)
    fig.suptitle(
        f"Validation F1 Curves (seed=0) | preprocessing={chosen_preproc}, lr={chosen_lr}",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed-list", type=str, default="0,1")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    seeds = [int(s) for s in args.seed_list.split(",") if s.strip()]
    activations = ["relu", "sigmoid", "tanh"]
    batches = [16, 128, 1024]
    lrs = [0.01, 0.03, 0.1, 0.3]
    preprocessings = ["raw", "inverted"]

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but no CUDA device is available.")
    device = args.device

    full_train_x, full_train_y, _test_x, _test_y = load_arrays(args.data_dir)
    train_idx, val_idx, _, _ = load_or_create_split_indices(full_train_y, args.results_dir, seed=0)
    train_x = full_train_x[train_idx]
    train_y = full_train_y[train_idx]
    val_x = full_train_x[val_idx]
    val_y = full_train_y[val_idx]

    detail_rows: list[dict] = []
    for preprocessing in preprocessings:
        tr_x = preprocess_images(train_x, preprocessing)
        va_x = preprocess_images(val_x, preprocessing)
        for lr in lrs:
            for activation in activations:
                for batch_size in batches:
                    for seed in seeds:
                        configure_determinism(seed=seed, num_threads=1)
                        result = train_with_early_stopping(
                            tr_x,
                            train_y,
                            va_x,
                            val_y,
                            activation=activation,
                            batch_size=batch_size,
                            lr=lr,
                            seed=seed,
                            device=device,
                            min_epochs=MIN_EPOCHS,
                            patience=PATIENCE,
                            min_delta=MIN_DELTA,
                            max_epochs=MAX_EPOCHS,
                        )
                        detail_rows.append(
                            {
                                "preprocessing": preprocessing,
                                "lr": lr,
                                "activation": activation,
                                "B": batch_size,
                                "seed": seed,
                                "fitness": result.best_f1,
                                "best_epoch": result.best_epoch,
                                "epochs_run": result.epochs_run,
                                "converged": result.converged,
                                "suspicious_plateau": result.suspicious_plateau,
                                "seconds": result.seconds,
                                "val_curve": result.val_curve,
                            }
                        )

    # Detailed rows
    detail_path = args.results_dir / "lr_preproc_pilot.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "preprocessing",
                "lr",
                "activation",
                "B",
                "seed",
                "fitness",
                "best_epoch",
                "epochs_run",
                "converged",
                "suspicious_plateau",
                "seconds",
            ]
        )
        for r in detail_rows:
            w.writerow(
                [
                    r["preprocessing"],
                    r["lr"],
                    r["activation"],
                    r["B"],
                    r["seed"],
                    f"{r['fitness']:.8f}",
                    r["best_epoch"],
                    r["epochs_run"],
                    int(r["converged"]),
                    int(r["suspicious_plateau"]),
                    f"{r['seconds']:.6f}",
                ]
            )

    # 8-row summary by (preprocessing, lr)
    summary_rows: list[dict] = []
    for preprocessing in preprocessings:
        for lr in lrs:
            vals = [
                r["fitness"]
                for r in detail_rows
                if r["preprocessing"] == preprocessing and abs(r["lr"] - lr) < 1e-12
            ]
            sec = [
                r["seconds"]
                for r in detail_rows
                if r["preprocessing"] == preprocessing and abs(r["lr"] - lr) < 1e-12
            ]
            summary_rows.append(
                {
                    "preprocessing": preprocessing,
                    "lr": lr,
                    "mean_best_f1": float(np.mean(vals)),
                    "std_best_f1": float(np.std(vals)),
                    "mean_seconds": float(np.mean(sec)),
                }
            )
    summary_rows.sort(key=lambda r: (-r["mean_best_f1"], r["lr"], 0 if r["preprocessing"] == "raw" else 1))

    summary_path = args.results_dir / "lr_preproc_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["preprocessing", "lr", "mean_best_f1", "std_best_f1", "mean_seconds"])
        for r in summary_rows:
            w.writerow(
                [
                    r["preprocessing"],
                    r["lr"],
                    f"{r['mean_best_f1']:.8f}",
                    f"{r['std_best_f1']:.8f}",
                    f"{r['mean_seconds']:.6f}",
                ]
            )

    chosen = choose_best(summary_rows)
    choice_payload = {
        "preprocessing": chosen["preprocessing"],
        "lr": chosen["lr"],
        "mean_best_f1": chosen["mean_best_f1"],
        "tie_rule": "within_0.005_choose_smaller_lr_then_raw",
    }
    (args.results_dir / "lr_preproc_choice.json").write_text(
        json.dumps(choice_payload, indent=2),
        encoding="utf-8",
    )

    plot_curves_for_choice(
        detail_rows=detail_rows,
        chosen_preproc=chosen["preprocessing"],
        chosen_lr=chosen["lr"],
        out_path=args.figures_dir / "learning_curves_B_act.png",
    )

    timing = [r["seconds"] for r in detail_rows]
    timing_payload = {
        "min_seconds": float(np.min(timing)),
        "max_seconds": float(np.max(timing)),
        "median_seconds": float(np.median(timing)),
    }
    (args.results_dir / "cp1_timing_range.json").write_text(
        json.dumps(timing_payload, indent=2),
        encoding="utf-8",
    )

    write_env(args.results_dir, device=device)

    print("Pilot complete.")
    print(json.dumps(choice_payload, indent=2))
    print(json.dumps(timing_payload, indent=2))


if __name__ == "__main__":
    main()

