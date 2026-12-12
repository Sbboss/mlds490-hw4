#!/usr/bin/env python3
"""Run GA/BO repeats and collect best-so-far curves."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def curve_from_evals_csv(path: Path) -> list[tuple[int, float]]:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    seen = set()
    best = -1.0
    curve = []
    unique_i = 0
    for r in rows:
        key = (int(r["B"]), r["activation"])
        fit = float(r["fitness"])
        if key not in seen:
            seen.add(key)
            best = max(best, fit)
            curve.append((unique_i, best))
            unique_i += 1
    return curve


def run_cmd(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--ga-seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--bo-states", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--python", type=str, default=sys.executable)
    args = parser.parse_args()

    ga_seeds = [int(x) for x in args.ga_seeds.split(",") if x.strip()]
    bo_states = [int(x) for x in args.bo_states.split(",") if x.strip()]

    ga_rows = []
    ga_curve_rows = []
    for seed in ga_seeds:
        run_id = f"rep_seed{seed}"
        run_cmd(
            [
                args.python,
                "scripts/run_ga.py",
                "--seed",
                str(seed),
                "--run-id",
                run_id,
            ],
            cwd=Path("."),
        )
        summary = json.loads((args.results_dir / f"ga_run_summary_{run_id}.json").read_text(encoding="utf-8"))
        ga_rows.append(
            [
                seed,
                summary["best_last"]["B"],
                summary["best_last"]["activation"],
                f"{summary['best_last']['fitness']:.8f}",
                summary["n_evaluations"],
                summary["n_cache_hits"],
                f"{summary['wall_seconds']:.6f}",
            ]
        )
        curve = curve_from_evals_csv(args.results_dir / f"evals_ga_{run_id}.csv")
        for i, best in curve:
            ga_curve_rows.append([seed, i, f"{best:.8f}"])

    with (args.results_dir / "ga_repeats.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "best_B_last", "best_act_last", "best_fitness_last", "n_evaluations", "n_cache_hits", "wall_seconds"])
        w.writerows(ga_rows)
    with (args.results_dir / "ga_curve_repeats.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "unique_eval_index", "best_so_far"])
        w.writerows(ga_curve_rows)

    bo_rows = []
    bo_curve_rows = []
    for state in bo_states:
        run_id = f"rs{state}"
        run_cmd(
            [
                args.python,
                "scripts/run_bo.py",
                "--run-id",
                run_id,
                "--random-state",
                str(state),
            ],
            cwd=Path("."),
        )
        summary = json.loads((args.results_dir / f"bo_run_summary_{run_id}.json").read_text(encoding="utf-8"))
        bo_rows.append(
            [
                state,
                summary["best"]["B"],
                summary["best"]["activation"],
                f"{summary['best']['fitness']:.8f}",
                summary["duplicate_calls_after_rounding"],
                summary["n_evaluations"],
                summary["n_cache_hits"],
                f"{summary['wall_seconds']:.6f}",
            ]
        )
        curve = curve_from_evals_csv(args.results_dir / f"evals_bo_{run_id}.csv")
        for i, best in curve:
            bo_curve_rows.append([state, i, f"{best:.8f}"])

    with (args.results_dir / "bo_repeats.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["random_state", "best_B", "best_act", "best_fitness", "duplicates", "n_evaluations", "n_cache_hits", "wall_seconds"])
        w.writerows(bo_rows)
    with (args.results_dir / "bo_curve_repeats.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["random_state", "unique_eval_index", "best_so_far"])
        w.writerows(bo_curve_rows)
    print("Wrote ga_repeats.csv, bo_repeats.csv and repeat curves.")


if __name__ == "__main__":
    main()

