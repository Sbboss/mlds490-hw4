#!/usr/bin/env python3
"""Post-hoc checks after CP1: 9-cell table, boundary LR, and T-C4b."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from core.config import MAX_EPOCHS, MIN_DELTA, MIN_EPOCHS, PATIENCE
from core.data import load_arrays, load_or_create_split_indices, preprocess_images
from core.determinism import configure_determinism
from core.metrics import macro_f1_score
from core.train import train_with_early_stopping


def _read_pilot_rows(pilot_csv: Path) -> list[dict]:
    with pilot_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _update_validation_summary_with_tc4b(summary_path: Path, tc4b_row: dict) -> None:
    text = summary_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    table_header = "| id | what | prediction | measured | verdict |"
    idx = lines.index(table_header)
    insert_at = idx + 2
    while insert_at < len(lines) and lines[insert_at].startswith("| "):
        insert_at += 1

    new_row = (
        f"| T-C4b (post hoc) | {tc4b_row['what']} | {tc4b_row['prediction']} | "
        f"{tc4b_row['measured']} | {tc4b_row['verdict']} |"
    )

    # If present, replace; else insert.
    existing = None
    for i, line in enumerate(lines):
        if line.startswith("| T-C4b (post hoc) |"):
            existing = i
            break
    if existing is not None:
        lines[existing] = new_row
    else:
        lines.insert(insert_at, new_row)

    # Recompute suite counts for core row.
    pass_count = 0
    not_held = 0
    not_run = 0
    for line in lines:
        if line.startswith("| T-C") and "| PASS |" in line:
            pass_count += 1
        elif line.startswith("| T-C") and "| NOT HELD |" in line:
            not_held += 1
        elif line.startswith("| T-C") and "| NOT RUN |" in line:
            not_run += 1
    for i, line in enumerate(lines):
        if line.startswith("| core (T-C1..T-C8) |"):
            lines[i] = f"| core (T-C1..T-C8) | {pass_count} | {not_held} | {not_run} |"
            break

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--validation-summary", type=Path, default=Path("validation_summary.md"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--pilot-path", type=Path, default=Path("results/lr_preproc_pilot.csv"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--null-repeats", type=int, default=2000)
    args = parser.parse_args()

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    frozen_preproc = choice["preprocessing"]
    frozen_lr = float(choice["lr"])

    pilot_rows = _read_pilot_rows(args.pilot_path)
    frozen_rows = [
        r
        for r in pilot_rows
        if r["preprocessing"] == frozen_preproc and abs(float(r["lr"]) - frozen_lr) < 1e-12
    ]

    # 9-cell table at frozen setting.
    cell_groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in frozen_rows:
        cell_groups[(r["activation"], int(r["B"]))].append(r)

    table_rows = []
    nonconv_or_div = []
    for act in ["relu", "sigmoid", "tanh"]:
        for b in [16, 128, 1024]:
            vals = cell_groups[(act, b)]
            mean_f1 = float(np.mean([float(v["fitness"]) for v in vals]))
            mean_best_epoch = float(np.mean([float(v["best_epoch"]) for v in vals]))
            conv_false = sum(1 for v in vals if int(v["converged"]) == 0)
            div_true = sum(1 for v in vals if int(v.get("diverged", "0")) == 1)
            susp = sum(1 for v in vals if int(v["suspicious_plateau"]) == 1)
            table_rows.append(
                [act, b, f"{mean_f1:.8f}", f"{mean_best_epoch:.2f}", conv_false, div_true, susp]
            )
            if conv_false > 0 or div_true > 0:
                nonconv_or_div.append(
                    {
                        "activation": act,
                        "B": b,
                        "converged_false_runs": conv_false,
                        "diverged_runs": div_true,
                    }
                )

    _write_csv(
        args.results_dir / "frozen_9cell_table.csv",
        ["activation", "B", "mean_best_f1", "mean_best_epoch", "converged_false_runs", "diverged_runs", "suspicious_plateau_runs"],
        table_rows,
    )

    # Boundary check (post hoc): lr in {0.6, 1.0}, inverted preprocessing.
    train_x_all, train_y_all, _test_x, _test_y = load_arrays(args.data_dir)
    train_idx, val_idx, _, _ = load_or_create_split_indices(train_y_all, args.results_dir, seed=0)
    train_x = preprocess_images(train_x_all[train_idx], frozen_preproc)
    train_y = train_y_all[train_idx]
    val_x = preprocess_images(train_x_all[val_idx], frozen_preproc)
    val_y = train_y_all[val_idx]

    boundary_detail = []
    for lr in [0.6, 1.0]:
        for activation in ["relu", "sigmoid", "tanh"]:
            for b in [16, 128, 1024]:
                for seed in [0, 1]:
                    configure_determinism(seed=seed, num_threads=1)
                    out = train_with_early_stopping(
                        train_x=train_x,
                        train_y=train_y,
                        val_x=val_x,
                        val_y=val_y,
                        activation=activation,
                        batch_size=b,
                        lr=lr,
                        seed=seed,
                        device=args.device,
                        min_epochs=MIN_EPOCHS,
                        patience=PATIENCE,
                        min_delta=MIN_DELTA,
                        max_epochs=MAX_EPOCHS,
                    )
                    boundary_detail.append(
                        {
                            "lr": lr,
                            "activation": activation,
                            "B": b,
                            "seed": seed,
                            "fitness": out.best_f1,
                            "best_epoch": out.best_epoch,
                            "epochs_run": out.epochs_run,
                            "converged": int(out.converged),
                            "diverged": int(out.diverged),
                            "suspicious_plateau": int(out.suspicious_plateau),
                            "seconds": out.seconds,
                        }
                    )

    _write_csv(
        args.results_dir / "lr_boundary_posthoc.csv",
        [
            "lr",
            "activation",
            "B",
            "seed",
            "fitness",
            "best_epoch",
            "epochs_run",
            "converged",
            "diverged",
            "suspicious_plateau",
            "seconds",
        ],
        [
            [
                r["lr"],
                r["activation"],
                r["B"],
                r["seed"],
                f"{r['fitness']:.8f}",
                r["best_epoch"],
                r["epochs_run"],
                r["converged"],
                r["diverged"],
                r["suspicious_plateau"],
                f"{r['seconds']:.6f}",
            ]
            for r in boundary_detail
        ],
    )

    summary_rows = []
    for lr in [0.6, 1.0]:
        vals = [r["fitness"] for r in boundary_detail if abs(r["lr"] - lr) < 1e-12]
        best_epochs = [r["best_epoch"] for r in boundary_detail if abs(r["lr"] - lr) < 1e-12]
        conv_false = sum(1 for r in boundary_detail if abs(r["lr"] - lr) < 1e-12 and r["converged"] == 0)
        diverged = sum(1 for r in boundary_detail if abs(r["lr"] - lr) < 1e-12 and r["diverged"] == 1)
        suspicious = sum(1 for r in boundary_detail if abs(r["lr"] - lr) < 1e-12 and r["suspicious_plateau"] == 1)
        summary_rows.append(
            [lr, f"{float(np.mean(vals)):.8f}", f"{float(np.std(vals)):.8f}", f"{float(np.mean(best_epochs)):.2f}", conv_false, diverged, suspicious]
        )
    _write_csv(
        args.results_dir / "lr_boundary_posthoc_summary.csv",
        ["lr", "mean_best_f1", "std_best_f1", "mean_best_epoch", "converged_false_runs", "diverged_runs", "suspicious_plateau_runs"],
        summary_rows,
    )

    # T-C4b post hoc null check.
    # Recreate shuffled-label training result (same logic as T-C4).
    configure_determinism(seed=0, num_threads=1)
    y_shuffled = np.random.default_rng(2).permutation(train_y)
    shuffled_out = train_with_early_stopping(
        train_x=train_x,
        train_y=y_shuffled,
        val_x=val_x,
        val_y=val_y,
        activation="relu",
        batch_size=128,
        lr=frozen_lr,
        seed=0,
        device=args.device,
        min_epochs=MIN_EPOCHS,
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        max_epochs=MAX_EPOCHS,
    )
    observed = float(shuffled_out.best_f1)
    n_epochs = int(shuffled_out.epochs_run)

    rng = np.random.default_rng(4242)
    null_max = np.zeros(args.null_repeats, dtype=np.float64)
    n_val = len(val_y)
    for i in range(args.null_repeats):
        epoch_scores = []
        for _ in range(n_epochs):
            y_pred = rng.integers(0, 10, size=n_val)
            epoch_scores.append(macro_f1_score(val_y, y_pred))
        null_max[i] = float(np.max(epoch_scores))
    lo, hi = np.quantile(null_max, [0.025, 0.975])
    held = bool(lo <= observed <= hi)

    tc4b = {
        "id": "T-C4b (post hoc)",
        "what": "null simulation for shuffled-label max-over-epochs macro-F1",
        "prediction": "observed shuffled-label best F1 is inside the 95% null band",
        "measured": f"observed={observed:.8f}, null95=[{lo:.8f}, {hi:.8f}], epochs={n_epochs}, repeats={args.null_repeats}",
        "verdict": "PASS" if held else "NOT HELD",
        "observed": observed,
        "null95_lo": float(lo),
        "null95_hi": float(hi),
        "epochs": n_epochs,
        "repeats": args.null_repeats,
    }
    (args.results_dir / "tc4b_posthoc.json").write_text(json.dumps(tc4b, indent=2), encoding="utf-8")
    _update_validation_summary_with_tc4b(args.validation_summary, tc4b)

    checkpoint = {
        "frozen_setting": {"preprocessing": frozen_preproc, "lr": frozen_lr},
        "frozen_9cell_table_csv": "results/frozen_9cell_table.csv",
        "nonconv_or_diverged_cells": nonconv_or_div,
        "boundary_summary_csv": "results/lr_boundary_posthoc_summary.csv",
        "tc4b_json": "results/tc4b_posthoc.json",
    }
    (args.results_dir / "cp1_posthoc_checkpoint.json").write_text(
        json.dumps(checkpoint, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(checkpoint, indent=2))


if __name__ == "__main__":
    main()

