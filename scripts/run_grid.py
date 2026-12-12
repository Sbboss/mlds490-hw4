#!/usr/bin/env python3
"""Run grid ground truth for frozen preprocessing/lr setting."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from core.objective import SharedObjective


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed-list", type=str, default="0,1,2,3,4")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    preprocessing = choice["preprocessing"]
    lr = float(choice["lr"])
    seeds = [int(s.strip()) for s in args.seed_list.split(",") if s.strip()]

    b_values = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    activations = ["relu", "sigmoid", "tanh"]

    obj = SharedObjective(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        preprocessing=preprocessing,
        lr=lr,
        device=args.device,
        include_seed_in_cache=True,
    )

    run_rows = []
    start = time.time()
    for act in activations:
        for b in b_values:
            for seed in seeds:
                rec = obj.evaluate(batch_size=b, activation=act, seed=seed, tag="grid", use_cache=False)
                run_rows.append(
                    {
                        "B": b,
                        "activation": act,
                        "seed": seed,
                        "fitness": rec.fitness,
                        "best_epoch": rec.best_epoch,
                        "epochs_run": rec.epochs_run,
                        "converged": rec.converged,
                        "suspicious_plateau": rec.suspicious_plateau,
                        "diverged": rec.diverged,
                        "seconds": rec.seconds,
                    }
                )

    elapsed = time.time() - start

    per_run_csv = args.results_dir / "grid_truth_runs.csv"
    with per_run_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "B",
                "activation",
                "seed",
                "fitness",
                "best_epoch",
                "epochs_run",
                "converged",
                "suspicious_plateau",
                "diverged",
                "seconds",
            ]
        )
        for r in run_rows:
            w.writerow(
                [
                    r["B"],
                    r["activation"],
                    r["seed"],
                    f"{r['fitness']:.8f}",
                    r["best_epoch"],
                    r["epochs_run"],
                    int(r["converged"]),
                    int(r["suspicious_plateau"]),
                    int(r["diverged"]),
                    f"{r['seconds']:.6f}",
                ]
            )

    agg_rows = []
    for act in activations:
        for b in b_values:
            vals = [r for r in run_rows if r["activation"] == act and r["B"] == b]
            fit = [r["fitness"] for r in vals]
            fit_seed = next(v["fitness"] for v in vals if v["seed"] == 0)
            agg_rows.append(
                {
                    "B": b,
                    "activation": act,
                    "mean_fitness": float(np.mean(fit)),
                    "std_fitness": float(np.std(fit)),
                    "fit_seed0": float(fit_seed),
                    "mean_best_epoch": float(np.mean([v["best_epoch"] for v in vals])),
                    "converged_false_count": int(sum(1 for v in vals if not v["converged"])),
                    "suspicious_count": int(sum(1 for v in vals if v["suspicious_plateau"])),
                    "diverged_count": int(sum(1 for v in vals if v["diverged"])),
                }
            )

    grid_csv = args.results_dir / "grid_truth.csv"
    with grid_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "B",
                "activation",
                "mean_fitness",
                "std_fitness",
                "fit_seed0",
                "mean_best_epoch",
                "converged_false_count",
                "suspicious_count",
                "diverged_count",
            ]
        )
        for r in agg_rows:
            w.writerow(
                [
                    r["B"],
                    r["activation"],
                    f"{r['mean_fitness']:.8f}",
                    f"{r['std_fitness']:.8f}",
                    f"{r['fit_seed0']:.8f}",
                    f"{r['mean_best_epoch']:.2f}",
                    r["converged_false_count"],
                    r["suspicious_count"],
                    r["diverged_count"],
                ]
            )

    # Heatmap for convenience.
    mat = np.zeros((len(activations), len(b_values)), dtype=np.float64)
    for i, act in enumerate(activations):
        for j, b in enumerate(b_values):
            mat[i, j] = next(r["mean_fitness"] for r in agg_rows if r["activation"] == act and r["B"] == b)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(activations)))
    ax.set_yticklabels(activations)
    ax.set_xticks(np.arange(len(b_values)))
    ax.set_xticklabels([str(b) for b in b_values], rotation=45, ha="right")
    ax.set_xlabel("B")
    ax.set_title("Grid Ground Truth (mean validation macro-F1)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("mean macro-F1")
    fig.tight_layout()
    fig.savefig(args.figures_dir / "grid_heatmap.png", dpi=200)
    plt.close(fig)

    (args.results_dir / "grid_runtime.json").write_text(
        json.dumps(
            {
                "preprocessing": preprocessing,
                "lr": lr,
                "seeds": seeds,
                "elapsed_seconds": elapsed,
                "n_runs": len(run_rows),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Grid complete: {len(run_rows)} runs in {elapsed:.1f}s")


if __name__ == "__main__":
    main()

