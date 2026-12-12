#!/usr/bin/env python3
"""T-S7 lr confound mini-grid."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core.objective import SharedObjective


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    preprocessing = choice["preprocessing"]

    b_values = [16, 64, 256, 1024]
    acts = ["relu", "sigmoid", "tanh"]
    lrs = [0.3, 1.0, 3.0]
    seeds = [0, 1, 2]

    runs = []
    for lr in lrs:
        obj = SharedObjective(
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            preprocessing=preprocessing,
            lr=lr,
            device=args.device,
            include_seed_in_cache=True,
        )
        for act in acts:
            for b in b_values:
                for seed in seeds:
                    rec = obj.evaluate(batch_size=b, activation=act, seed=seed, tag=f"ts7_lr={lr}", use_cache=True)
                    runs.append(
                        {
                            "lr": lr,
                            "activation": act,
                            "B": b,
                            "seed": seed,
                            "fitness": rec.fitness,
                            "best_epoch": rec.best_epoch,
                            "epochs_run": rec.epochs_run,
                            "converged": rec.converged,
                            "suspicious_plateau": rec.suspicious_plateau,
                        }
                    )

    with (args.results_dir / "ts7_lr_confound_runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lr", "activation", "B", "seed", "fitness", "best_epoch", "epochs_run", "converged", "suspicious_plateau"])
        for r in runs:
            w.writerow(
                [
                    r["lr"],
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

    # Aggregate for verdict.
    def mean_f1(act: str, b: int, lr: float) -> float:
        vals = [r["fitness"] for r in runs if r["activation"] == act and r["B"] == b and abs(r["lr"] - lr) < 1e-12]
        return float(np.mean(vals))

    rows = []
    clause_a = []
    clause_b = []
    for act in acts:
        f_1024 = {lr: mean_f1(act, 1024, lr) for lr in lrs}
        best_lr_1024 = max(lrs, key=lambda lr: f_1024[lr])
        improve = f_1024[best_lr_1024] - f_1024[0.3]
        c_a = improve >= 0.02

        gap_lr03 = mean_f1(act, 16, 0.3) - mean_f1(act, 1024, 0.3)
        gap_best = mean_f1(act, 16, best_lr_1024) - mean_f1(act, 1024, best_lr_1024)
        c_b = gap_best < gap_lr03
        clause_a.append(c_a)
        clause_b.append(c_b)

        # For relu clause (c): best B at relu best lr.
        rows.append(
            {
                "activation": act,
                "best_lr_at_B1024": best_lr_1024,
                "f1_B1024_lr03": f_1024[0.3],
                "f1_B1024_bestlr": f_1024[best_lr_1024],
                "improvement": improve,
                "gap_lr03_B16_minus_B1024": gap_lr03,
                "gap_bestlr_B16_minus_B1024": gap_best,
                "clause_a": c_a,
                "clause_b": c_b,
            }
        )

    # Clause (c): relu best B at relu best lr <= 64.
    relu_row = next(r for r in rows if r["activation"] == "relu")
    relu_best_lr = relu_row["best_lr_at_B1024"]
    relu_b_scores = {b: mean_f1("relu", b, relu_best_lr) for b in b_values}
    relu_best_b = max(relu_b_scores, key=lambda b: relu_b_scores[b])
    clause_c = relu_best_b <= 64

    with (args.results_dir / "ts7_lr_confound_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "activation",
                "best_lr_at_B1024",
                "f1_B1024_lr03",
                "f1_B1024_bestlr",
                "improvement",
                "gap_lr03_B16_minus_B1024",
                "gap_bestlr_B16_minus_B1024",
                "clause_a",
                "clause_b",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["activation"],
                    r["best_lr_at_B1024"],
                    f"{r['f1_B1024_lr03']:.8f}",
                    f"{r['f1_B1024_bestlr']:.8f}",
                    f"{r['improvement']:.8f}",
                    f"{r['gap_lr03_B16_minus_B1024']:.8f}",
                    f"{r['gap_bestlr_B16_minus_B1024']:.8f}",
                    int(r["clause_a"]),
                    int(r["clause_b"]),
                ]
            )

    verdict_payload = {
        "clause_a_all": bool(all(clause_a)),
        "clause_b_all": bool(all(clause_b)),
        "clause_c_relu": bool(clause_c),
        "relu_best_lr": relu_best_lr,
        "relu_best_B_at_best_lr": int(relu_best_b),
        "relu_b_scores_at_best_lr": relu_b_scores,
        "overall_pass": bool(all(clause_a) and all(clause_b) and clause_c),
    }
    (args.results_dir / "ts7_lr_confound_verdict.json").write_text(json.dumps(verdict_payload, indent=2), encoding="utf-8")
    print(json.dumps(verdict_payload, indent=2))


if __name__ == "__main__":
    main()

