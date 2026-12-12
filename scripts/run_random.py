#!/usr/bin/env python3
"""Random search baselines at fixed unique-evaluation budget."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core.objective import SharedObjective
from core.search_space import act_idx_to_name, log2b_to_batch_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--unique-budget", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--run-id", type=str, default="main")
    parser.add_argument("--mode", type=str, choices=["bo_encoding", "gridcells"], default="bo_encoding")
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--curve-csv", type=Path, default=None)
    args = parser.parse_args()

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    b_values = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]

    rows = []
    curve_rows = []
    for rep in range(args.repeats):
        rng = np.random.default_rng(1000 + rep)
        obj = SharedObjective(
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            preprocessing=choice["preprocessing"],
            lr=float(choice["lr"]),
            device=args.device,
            include_seed_in_cache=False,
        )
        seen = set()
        best = -1.0
        k = 0
        while len(seen) < args.unique_budget:
            if args.mode == "bo_encoding":
                log2b = float(rng.uniform(4.0, 10.0))
                act_idx = float(rng.uniform(0.0, 3.0 - 1e-9))
                b = int(log2b_to_batch_size(log2b))
                act = act_idx_to_name(act_idx)
            else:
                b = int(rng.choice(b_values))
                act = str(rng.choice(["relu", "sigmoid", "tanh"]))
            if (b, act) in seen:
                continue
            seen.add((b, act))
            rec = obj.evaluate(batch_size=b, activation=act, seed=0, tag=f"random_rep={rep}", use_cache=True)
            best = max(best, rec.fitness)
            curve_rows.append([rep, k, f"{best:.8f}"])
            k += 1
        rows.append(
            {
                "repeat": rep,
                "best_fitness": best,
                "n_calls": obj.n_calls,
                "n_evaluations": obj.n_evaluations,
                "mode": args.mode,
            }
        )

    if args.out_csv is None:
        out_csv = args.results_dir / ("random_search.csv" if args.mode == "bo_encoding" else "random_search_gridcells.csv")
    else:
        out_csv = args.out_csv
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["repeat", "best_fitness", "n_calls", "n_evaluations", "mode"])
        for r in rows:
            w.writerow([r["repeat"], f"{r['best_fitness']:.8f}", r["n_calls"], r["n_evaluations"], r["mode"]])

    if args.curve_csv is None:
        curve_csv = args.results_dir / f"random_curve_{args.run_id}.csv"
    else:
        curve_csv = args.curve_csv
    with curve_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["repeat", "eval_index", "best_so_far", "mode"])
        for r in curve_rows:
            w.writerow([r[0], r[1], r[2], args.mode])
    print(f"Wrote {out_csv} and {curve_csv}")


if __name__ == "__main__":
    main()

