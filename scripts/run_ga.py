#!/usr/bin/env python3
"""Run canonical GA and optional repeats."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from core.objective import SharedObjective
from ga.genetic import run_ga


def save_generation_logs(path: Path, logs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "generation",
                "avg_fitness",
                "max_fitness",
                "min_fitness",
                "unique_genotypes",
                "age_histogram_json",
                "best_B",
                "best_activation",
                "cache_hits_this_gen",
                "calls_this_gen",
                "roulette_mode",
                "n_crossover_events",
                "fill_count",
            ]
        )
        for g in logs:
            w.writerow(
                [
                    g["generation"],
                    f"{g['avg_fitness']:.8f}",
                    f"{g['max_fitness']:.8f}",
                    f"{g['min_fitness']:.8f}",
                    g["unique_genotypes"],
                    json.dumps(g["age_histogram"]),
                    g["best_B"],
                    g["best_activation"],
                    g["cache_hits_this_gen"],
                    g["calls_this_gen"],
                    g["roulette_mode"],
                    g["n_crossover_events"],
                    g["fill_count"],
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", type=str, default="seed0")
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--pc", type=float, default=0.8)
    parser.add_argument("--pm", type=float, default=1.0 / 12.0)
    parser.add_argument("--amax", type=int, default=3)
    args = parser.parse_args()

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    objective = SharedObjective(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        preprocessing=choice["preprocessing"],
        lr=float(choice["lr"]),
        device=args.device,
        include_seed_in_cache=False,
    )

    t0 = time.time()
    out = run_ga(
        objective=objective,
        seed=args.seed,
        population_size=args.population,
        generations=args.generations,
        p_crossover=args.pc,
        p_mutation=args.pm,
        max_age=args.amax,
    )
    elapsed = time.time() - t0

    # Save objective eval records.
    objective.flush_records_csv(args.results_dir / f"evals_ga_{args.run_id}.csv")
    save_generation_logs(args.results_dir / f"ga_generation_log_{args.run_id}.csv", out["generation_logs"])
    with (args.results_dir / f"ga_population_snapshots_{args.run_id}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "B", "activation", "age", "fitness"])
        for r in out["population_snapshots"]:
            w.writerow([r["generation"], r["B"], r["activation"], r["age"], f"{r['fitness']:.8f}"])

    # Plot required avg/max curve.
    gens = [g["generation"] for g in out["generation_logs"]]
    avg = [g["avg_fitness"] for g in out["generation_logs"]]
    mx = [g["max_fitness"] for g in out["generation_logs"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(gens, avg, label="avg_fitness", lw=2)
    ax.plot(gens, mx, label="max_fitness", lw=2)
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness (macro-F1)")
    ax.set_title("GA Fitness Curve")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.figures_dir / "ga_fitness_curve.png", dpi=200)
    plt.close(fig)

    best_last = out["best_last_decoded"]
    best_ever = out["best_ever_decoded"]
    summary = {
        "run_id": args.run_id,
        "seed": args.seed,
        "population": args.population,
        "generations": args.generations,
        "pc": args.pc,
        "pm": args.pm,
        "amax": args.amax,
        "best_last": {
            "B": best_last["B"],
            "activation": best_last["activation"],
            "fitness": out["best_last"].fitness,
            "best_epoch": out["best_last"].best_epoch,
            "epochs_run": out["best_last"].epochs_run,
        },
        "best_ever": {
            "B": best_ever["B"],
            "activation": best_ever["activation"],
            "fitness": out["best_ever"].fitness,
            "best_epoch": out["best_ever"].best_epoch,
            "epochs_run": out["best_ever"].epochs_run,
        },
        "repair_count": out["repair_count"],
        "n_calls": out["n_calls"],
        "n_evaluations": out["n_evaluations"],
        "n_cache_hits": out["n_cache_hits"],
        "wall_seconds": elapsed,
    }
    (args.results_dir / f"ga_run_summary_{args.run_id}.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

