#!/usr/bin/env python3
"""T-S8 post-hoc diagnostic with PATIENCE=40."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core.data import load_arrays, load_or_create_split_indices, preprocess_images
from core.determinism import configure_determinism
from core.train import train_with_early_stopping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    preprocessing = choice["preprocessing"]
    lr = float(choice["lr"])

    train_x_all, train_y_all, _test_x, _test_y = load_arrays(args.data_dir)
    train_idx, val_idx, _, _ = load_or_create_split_indices(train_y_all, args.results_dir, seed=0)
    train_x = preprocess_images(train_x_all[train_idx], preprocessing)
    train_y = train_y_all[train_idx]
    val_x = preprocess_images(train_x_all[val_idx], preprocessing)
    val_y = train_y_all[val_idx]

    cells = (
        [("sigmoid", b) for b in [96, 128, 256, 1024]]
        + [("tanh", b) for b in [384, 512, 768]]
        + [("relu", 1024)]
    )
    seeds = [0, 1, 2, 3, 4]

    runs = []
    for act, b in cells:
        for seed in seeds:
            configure_determinism(seed=seed, num_threads=1)
            out = train_with_early_stopping(
                train_x=train_x,
                train_y=train_y,
                val_x=val_x,
                val_y=val_y,
                activation=act,
                batch_size=b,
                lr=lr,
                seed=seed,
                device=args.device,
                min_epochs=30,
                patience=40,
                min_delta=1e-3,
                max_epochs=300,
            )
            runs.append(
                {
                    "activation": act,
                    "B": b,
                    "seed": seed,
                    "fitness": out.best_f1,
                    "best_epoch": out.best_epoch,
                    "epochs_run": out.epochs_run,
                    "converged": out.converged,
                    "suspicious_plateau": out.suspicious_plateau,
                }
            )

    with (args.results_dir / "ts8_patience40_runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["activation", "B", "seed", "fitness", "best_epoch", "epochs_run", "converged", "suspicious_plateau"])
        for r in runs:
            w.writerow(
                [
                    r["activation"],
                    r["B"],
                    r["seed"],
                    f"{r['fitness']:.8f}",
                    r["best_epoch"],
                    r["epochs_run"],
                    int(r["converged"]),
                    int(r["suspicious_plateau"]),
                ]
            )

    frozen_runs = list(csv.DictReader((args.results_dir / "grid_truth_runs.csv").open("r", encoding="utf-8")))
    summary = []
    for act, b in cells:
        vals_new = [r["fitness"] for r in runs if r["activation"] == act and r["B"] == b]
        vals_old = [float(r["fitness"]) for r in frozen_runs if r["activation"] == act and int(r["B"]) == b and int(r["seed"]) in seeds]
        mean_new = float(np.mean(vals_new))
        mean_old = float(np.mean(vals_old))
        delta = mean_new - mean_old
        summary.append(
            {
                "activation": act,
                "B": b,
                "mean_frozen": mean_old,
                "mean_pat40": mean_new,
                "delta": delta,
            }
        )

    with (args.results_dir / "ts8_patience40_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["activation", "B", "mean_frozen", "mean_pat40", "delta"])
        for r in summary:
            w.writerow([r["activation"], r["B"], f"{r['mean_frozen']:.8f}", f"{r['mean_pat40']:.8f}", f"{r['delta']:.8f}"])

    sig128 = next(r for r in summary if r["activation"] == "sigmoid" and r["B"] == 128)["delta"]
    tanh512 = next(r for r in summary if r["activation"] == "tanh" and r["B"] == 512)["delta"]
    verdict = {
        "sigmoid_B128_delta": sig128,
        "tanh_B512_delta": tanh512,
        "clause_sigmoid": bool(sig128 >= 0.02),
        "clause_tanh": bool(tanh512 >= 0.02),
        "overall_pass": bool(sig128 >= 0.02 and tanh512 >= 0.02),
    }
    (args.results_dir / "ts8_patience40_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()

