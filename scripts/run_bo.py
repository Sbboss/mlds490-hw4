#!/usr/bin/env python3
"""Run Bayesian optimization with cached shared objective."""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from bayes_opt import BayesianOptimization
from bayes_opt.acquisition import UpperConfidenceBound

from core.objective import SharedObjective
from core.search_space import act_idx_to_name, log2b_to_batch_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--run-id", type=str, default="seed0")
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--init-points", type=int, default=5)
    parser.add_argument("--n-iter", type=int, default=25)
    parser.add_argument("--kappa", type=float, default=2.576)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))

    objective = SharedObjective(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        preprocessing=choice["preprocessing"],
        lr=float(choice["lr"]),
        device=args.device,
        include_seed_in_cache=False,
    )

    probes = []
    duplicate_calls = 0
    seen = set()

    def f(log2B: float, act_idx: float) -> float:
        nonlocal duplicate_calls
        b = log2b_to_batch_size(log2B)
        act = act_idx_to_name(act_idx)
        key = (b, act)
        if key in seen:
            duplicate_calls += 1
        else:
            seen.add(key)
        rec = objective.evaluate(batch_size=b, activation=act, tag="bo", use_cache=True)
        probes.append(
            {
                "log2B": float(log2B),
                "act_idx": float(act_idx),
                "B": b,
                "activation": act,
                "fitness": rec.fitness,
                "best_epoch": rec.best_epoch,
                "epochs_run": rec.epochs_run,
                "converged": rec.converged,
                "suspicious_plateau": rec.suspicious_plateau,
                "seconds": rec.seconds,
            }
        )
        return float(rec.fitness)

    acquisition = UpperConfidenceBound(kappa=args.kappa)
    optimizer = BayesianOptimization(
        f=f,
        pbounds={"log2B": (4.0, 10.0), "act_idx": (0.0, 3.0 - 1e-9)},
        acquisition_function=acquisition,
        random_state=args.random_state,
        verbose=2,
        allow_duplicate_points=False,
    )

    t0 = time.time()
    buf = io.StringIO()
    with redirect_stdout(buf):
        optimizer.maximize(init_points=args.init_points, n_iter=args.n_iter)
    elapsed = time.time() - t0
    progress = buf.getvalue()

    # Save progress log (required).
    (args.results_dir / f"bo_progress_{args.run_id}.txt").write_text(progress, encoding="utf-8")

    # Save probes.
    probe_csv = args.results_dir / f"bo_probes_{args.run_id}.csv"
    with probe_csv.open("w", encoding="utf-8", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(
            [
                "iter",
                "log2B",
                "act_idx",
                "B",
                "activation",
                "fitness",
                "best_epoch",
                "epochs_run",
                "converged",
                "suspicious_plateau",
                "seconds",
            ]
        )
        for i, p in enumerate(probes):
            w.writerow(
                [
                    i,
                    f"{p['log2B']:.8f}",
                    f"{p['act_idx']:.8f}",
                    p["B"],
                    p["activation"],
                    f"{p['fitness']:.8f}",
                    p["best_epoch"],
                    p["epochs_run"],
                    int(p["converged"]),
                    int(p["suspicious_plateau"]),
                    f"{p['seconds']:.6f}",
                ]
            )

    objective.flush_records_csv(args.results_dir / f"evals_bo_{args.run_id}.csv")

    max_row = max(probes, key=lambda p: p["fitness"])
    summary = {
        "run_id": args.run_id,
        "random_state": args.random_state,
        "init_points": args.init_points,
        "n_iter": args.n_iter,
        "kappa": args.kappa,
        "bayes_opt_version": "3.4.0",
        "best": max_row,
        "n_calls": objective.n_calls,
        "n_evaluations": objective.n_evaluations,
        "n_cache_hits": objective.n_cache_hits,
        "duplicate_calls_after_rounding": duplicate_calls,
        "wall_seconds": elapsed,
    }
    (args.results_dir / f"bo_run_summary_{args.run_id}.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # Save GP posterior slices for NS2 plotting.
    posterior_csv = args.results_dir / f"bo_posterior_{args.run_id}.csv"
    try:
        with posterior_csv.open("w", encoding="utf-8", newline="") as fcsv:
            w = csv.writer(fcsv)
            w.writerow(["activation", "log2B", "B", "mean", "std"])
            log_grid = np.linspace(4.0, 10.0, 121)
            for act_name, act_center in [("relu", 0.5), ("sigmoid", 1.5), ("tanh", 2.5)]:
                X = np.column_stack([log_grid, np.full_like(log_grid, act_center)])
                mean, std = optimizer._gp.predict(X, return_std=True)
                for l2, m, s in zip(log_grid, mean, std):
                    w.writerow([act_name, f"{l2:.6f}", log2b_to_batch_size(float(l2)), f"{float(m):.8f}", f"{float(s):.8f}"])
    except Exception:
        # Keep run robust if package internals differ.
        pass
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

