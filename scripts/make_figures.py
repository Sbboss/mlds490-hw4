#!/usr/bin/env python3
"""Create NS1/NS2/NS3 comparison figures."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    grid = load_csv(args.results_dir / "grid_truth.csv")
    b_vals = sorted({int(r["B"]) for r in grid})
    acts = ["relu", "sigmoid", "tanh"]
    act_to_y = {a: i for i, a in enumerate(acts)}

    # NS1: GA population on landscape.
    mat = np.zeros((len(acts), len(b_vals)), dtype=float)
    for i, a in enumerate(acts):
        for j, b in enumerate(b_vals):
            mat[i, j] = float(next(r["mean_fitness"] for r in grid if r["activation"] == a and int(r["B"]) == b))
    snaps = load_csv(args.results_dir / "ga_population_snapshots_seed0.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    gens = [0, 3, 7, 14]
    for ax, g in zip(axes.flat, gens):
        ax.imshow(mat, aspect="auto", cmap="viridis", alpha=0.6)
        sub = [r for r in snaps if int(r["generation"]) == g]
        xs = [int(np.argmin(np.abs(np.array(b_vals, dtype=float) - float(r["B"])))) for r in sub]
        ys = [act_to_y[r["activation"]] for r in sub]
        sz = [30 + 18 * int(r["age"]) for r in sub]
        col = [float(r["fitness"]) for r in sub]
        sc = ax.scatter(xs, ys, c=col, s=sz, cmap="magma", edgecolors="black", linewidths=0.3)
        ax.set_title(f"Generation {g}")
        ax.set_yticks(np.arange(len(acts)))
        ax.set_yticklabels(acts)
        ax.set_xticks(np.arange(len(b_vals)))
        ax.set_xticklabels([str(b) for b in b_vals], rotation=45, ha="right")
    fig.colorbar(sc, ax=axes.ravel().tolist(), label="population fitness")
    fig.tight_layout()
    fig.savefig(args.figures_dir / "ns1_ga_landscape_population.png", dpi=200)
    plt.close(fig)

    # NS2: BO posterior.
    posterior = load_csv(args.results_dir / "bo_posterior_seed0.csv")
    probes = load_csv(args.results_dir / "bo_probes_seed0.csv")
    fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    for i, act in enumerate(acts):
        ax = axes[i]
        post = [r for r in posterior if r["activation"] == act]
        x = np.array([float(r["log2B"]) for r in post], dtype=float)
        m = np.array([float(r["mean"]) for r in post], dtype=float)
        s = np.array([float(r["std"]) for r in post], dtype=float)
        ax.plot(x, m, label="GP mean", lw=2)
        ax.fill_between(x, m - 2 * s, m + 2 * s, alpha=0.2, label="GP ±2 std")

        true = sorted([r for r in grid if r["activation"] == act], key=lambda r: int(r["B"]))
        xt = np.array([np.log2(int(r["B"])) for r in true], dtype=float)
        yt = np.array([float(r["mean_fitness"]) for r in true], dtype=float)
        ax.plot(xt, yt, "--", lw=1.5, label="grid mean")

        p = [r for r in probes if r["activation"] == act]
        if p:
            px = np.array([float(r["log2B"]) for r in p], dtype=float)
            py = np.array([float(r["fitness"]) for r in p], dtype=float)
            it = np.arange(len(p))
            ax.scatter(px, py, c=it, cmap="plasma", s=16, alpha=0.8, label="probes")
        ax.set_ylabel(f"{act}\nmacro-F1")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
    axes[-1].set_xlabel("log2(B)")
    fig.tight_layout()
    fig.savefig(args.figures_dir / "ns2_bo_posterior.png", dpi=200)
    plt.close(fig)

    # NS3: budget race.
    race = load_csv(args.results_dir / "budget_race_summary.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"ga": "tab:blue", "bo": "tab:orange", "random": "tab:green"}
    for method in ["ga", "bo", "random"]:
        sub = sorted([r for r in race if r["method"] == method], key=lambda r: int(r["eval_index"]))
        x = np.array([int(r["eval_index"]) for r in sub], dtype=int)
        med = np.array([float(r["median"]) for r in sub], dtype=float)
        q25 = np.array([float(r["q25"]) for r in sub], dtype=float)
        q75 = np.array([float(r["q75"]) for r in sub], dtype=float)
        ax.plot(x, med, lw=2, label=f"{method} median", color=colors[method])
        ax.fill_between(x, q25, q75, alpha=0.15, color=colors[method])
    grid_best = max(float(r["mean_fitness"]) for r in grid)
    ax.axhline(grid_best, color="black", linestyle="--", label="grid best")
    ax.set_xlabel("unique evaluations")
    ax.set_ylabel("best-so-far validation macro-F1")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.figures_dir / "ns3_budget_race.png", dpi=200)
    plt.close(fig)
    print("Wrote NS1, NS2, NS3 figures.")


if __name__ == "__main__":
    main()

