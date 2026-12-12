#!/usr/bin/env python3
"""Update T-G9 and T-B4 using repeat data at 30 unique evaluations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def median_best(path: Path, col: str = "best_fitness") -> float:
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    vals = [float(r[col]) for r in rows]
    return float(np.median(vals))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    rs_path = args.results_dir / "random_search.csv"
    ga_rep_path = args.results_dir / "ga_repeats.csv"
    bo_rep_path = args.results_dir / "bo_repeats.csv"

    rs_med = median_best(rs_path)
    ga_med = median_best(ga_rep_path, col="best_fitness_last")
    bo_med = median_best(bo_rep_path, col="best_fitness")
    with rs_path.open("r", encoding="utf-8") as f:
        rs_n = len(list(csv.DictReader(f)))
    with ga_rep_path.open("r", encoding="utf-8") as f:
        ga_n = len(list(csv.DictReader(f)))
    with bo_rep_path.open("r", encoding="utf-8") as f:
        bo_n = len(list(csv.DictReader(f)))

    ga_path = args.results_dir / "ga_tests_results.json"
    ga_rows = json.loads(ga_path.read_text(encoding="utf-8"))
    for r in ga_rows:
        if r["id"] == "T-G9":
            ok = ga_med >= rs_med
            r["measured"] = f"ga_median={ga_med:.8f}, random_median={rs_med:.8f}, ga_repeats={ga_n}, random_repeats={rs_n}, budget=30"
            r["verdict"] = "PASS" if ok else "NOT HELD"
    ga_path.write_text(json.dumps(ga_rows, indent=2), encoding="utf-8")
    md = ["| id | measured | verdict |", "|---|---|---|"]
    for r in ga_rows:
        md.append(f"| {r['id']} | {r['measured']} | {r['verdict']} |")
    (args.results_dir / "ga_tests_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    bo_path = args.results_dir / "bo_tests_results.json"
    bo_rows = json.loads(bo_path.read_text(encoding="utf-8"))
    for r in bo_rows:
        if r["id"] == "T-B4":
            ok = bo_med >= rs_med
            r["measured"] = f"bo_median={bo_med:.8f}, random_median={rs_med:.8f}, bo_repeats={bo_n}, random_repeats={rs_n}, budget=30"
            r["verdict"] = "PASS" if ok else "NOT HELD"
    bo_path.write_text(json.dumps(bo_rows, indent=2), encoding="utf-8")
    md = ["| id | measured | verdict |", "|---|---|---|"]
    for r in bo_rows:
        md.append(f"| {r['id']} | {r['measured']} | {r['verdict']} |")
    (args.results_dir / "bo_tests_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Updated T-G9 and T-B4 using repeats: ga_med={ga_med:.8f}, bo_med={bo_med:.8f}, random_med={rs_med:.8f}")


if __name__ == "__main__":
    main()

