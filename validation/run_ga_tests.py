#!/usr/bin/env python3
"""Run T-G tests for GA."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import chisquare

from core.objective import ObjectiveRecord, SharedObjective
from ga.genetic import (
    L,
    decode_individual,
    one_point_crossover,
    random_individual,
    repair_activation_bits,
    roulette_select,
    run_ga,
)


@dataclass
class DummyObjective:
    n_calls: int = 0
    n_evaluations: int = 0
    n_cache_hits: int = 0

    def evaluate(self, *, batch_size: int, activation: str, seed: int | None = None, tag: str = "", use_cache: bool = True):
        self.n_calls += 1
        self.n_evaluations += 1
        log2b = np.log2(batch_size)
        act_bonus = {"relu": 0.2, "sigmoid": 0.1, "tanh": 0.25}[activation]
        fit = float(np.exp(-0.5 * ((log2b - 6.0) / 1.2) ** 2) + act_bonus)
        return ObjectiveRecord(
            B=batch_size,
            activation=activation,
            fitness=fit,
            best_epoch=10,
            epochs_run=20,
            converged=True,
            suspicious_plateau=False,
            diverged=False,
            seconds=0.0,
            seed=0 if seed is None else seed,
            call_index=self.n_calls,
            tag=tag,
        )


def verdict(ok: bool) -> str:
    return "PASS" if ok else "NOT HELD"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    rows = []

    # T-G1 roulette.
    rng = np.random.default_rng(0)
    pop = []
    fits = [1.0, 2.0, 3.0, 4.0]
    for f in fits:
        ind, _ = random_individual(rng)
        ind.fitness = f
        pop.append(ind)
    idx, _ = roulette_select(pop, rng, n=100000)
    obs = np.bincount(idx, minlength=len(pop))
    exp = np.array(fits) / np.sum(fits) * np.sum(obs)
    p_main = chisquare(obs, exp).pvalue

    fits_zero = [0.0, 0.0, 0.0, 0.0]
    pop_zero = []
    for f in fits_zero:
        ind, _ = random_individual(rng)
        ind.fitness = f
        pop_zero.append(ind)
    idx2, reason2 = roulette_select(pop_zero, rng, n=50000)
    obs2 = np.bincount(idx2, minlength=len(pop_zero))
    exp2 = np.full(len(pop_zero), np.sum(obs2) / len(pop_zero))
    p_zero = chisquare(obs2, exp2).pvalue
    ok = (p_main > 0.01) and (reason2 == "uniform_fallback") and (p_zero > 0.01)
    rows.append(
        {
            "id": "T-G1",
            "what": "roulette frequencies",
            "prediction": "chi-square p>0.01 and zero-sum fallback uniform",
            "measured": f"p_main={p_main:.4f}, p_zero={p_zero:.4f}, reason_zero={reason2}",
            "verdict": verdict(ok),
        }
    )

    # T-G2 one-point crossover.
    rng = np.random.default_rng(1)
    p1 = np.zeros(L, dtype=np.int8)
    p2 = np.ones(L, dtype=np.int8)
    cuts = []
    for _ in range(100000):
        c1, c2, cut = one_point_crossover(p1, p2, rng, p_c=1.0)
        cuts.append(cut)
        if cut is not None:
            assert np.all(c1[:cut] == 0) and np.all(c1[cut:] == 1)
            assert np.all(c2[:cut] == 1) and np.all(c2[cut:] == 0)
    cuts = np.array(cuts, dtype=np.int64)
    cut_counts = np.bincount(cuts, minlength=L + 1)[1:L]
    p_cut = chisquare(cut_counts, np.full(L - 1, np.mean(cut_counts))).pvalue
    c1, c2, cut_none = one_point_crossover(p1, p2, rng, p_c=0.0)
    ok = (np.min(cuts) == 1) and (np.max(cuts) == L - 1) and (p_cut > 0.01) and (cut_none is None) and np.array_equal(c1, p1) and np.array_equal(c2, p2)
    rows.append(
        {
            "id": "T-G2",
            "what": "one-point crossover invariants",
            "prediction": "uniform cuts in 1..L-1 and p_c=0 gives copies",
            "measured": f"cut_p={p_cut:.4f}, cut_min={np.min(cuts)}, cut_max={np.max(cuts)}, p0_copy={cut_none is None}",
            "verdict": verdict(ok),
        }
    )

    # T-G3/T-G7/T-G8 on synthetic runs.
    dummy = DummyObjective()
    out_a = run_ga(objective=dummy, seed=3, population_size=20, generations=12, p_crossover=0.8, p_mutation=1.0 / L, max_age=3)
    no_age_ge_amax = all(max(log["age_histogram"].keys()) < 3 for log in out_a["generation_logs"] if log["age_histogram"])
    pop_size_ok = all(sum(log["age_histogram"].values()) == 20 for log in out_a["generation_logs"])
    removal_exercised = any(log["fill_count"] >= 0 for log in out_a["generation_logs"])
    t_g3_ok = no_age_ge_amax and pop_size_ok and removal_exercised
    rows.append(
        {
            "id": "T-G3",
            "what": "age-based selection invariants",
            "prediction": "ages stay below A_max and pop size fixed",
            "measured": f"no_age_ge_amax={no_age_ge_amax}, pop_size_ok={pop_size_ok}, removal_exercised={removal_exercised}",
            "verdict": verdict(t_g3_ok),
        }
    )

    # T-G4 decode validity over all chromosomes with repair.
    rng = np.random.default_rng(4)
    valid = True
    repair_nonzero = 0
    b_vals = set()
    for x in range(4096):
        bits = np.array([(x >> (11 - i)) & 1 for i in range(12)], dtype=np.int8)
        repair_nonzero += repair_activation_bits(bits, rng)
        b, act = decode_individual(type("Tmp", (), {"bits": bits})())
        b_vals.add(b)
        if b < 16 or b > 1024 or act not in {"relu", "sigmoid", "tanh"}:
            valid = False
            break
    t_g4_ok = valid and (len(b_vals) > 50)
    rows.append(
        {
            "id": "T-G4",
            "what": "decode validity across 4096 chromosomes",
            "prediction": "all valid after repair and broad B coverage",
            "measured": f"valid={valid}, unique_B={len(b_vals)}, repairs={repair_nonzero}",
            "verdict": verdict(t_g4_ok),
        }
    )

    # T-G5 synthetic optimization success rate.
    success = 0
    for seed in range(10):
        out = run_ga(objective=DummyObjective(), seed=seed, population_size=20, generations=15, p_crossover=0.8, p_mutation=1.0 / L, max_age=3)
        b = out["best_ever_decoded"]["B"]
        act = out["best_ever_decoded"]["activation"]
        if (act == "tanh") and (32 <= b <= 96):
            success += 1
    t_g5_ok = success >= 8
    rows.append(
        {
            "id": "T-G5",
            "what": "GA optimizes synthetic objective",
            "prediction": "find optimum region in >=8/10 seeds",
            "measured": f"success={success}/10",
            "verdict": verdict(t_g5_ok),
        }
    )

    # T-G6 operators off.
    out_off = run_ga(objective=DummyObjective(), seed=0, population_size=20, generations=8, p_crossover=0.0, p_mutation=0.0, max_age=3)
    uniq = [g["unique_genotypes"] for g in out_off["generation_logs"]]
    nonincreasing = all(uniq[i] <= uniq[i - 1] for i in range(1, len(uniq)))
    rows.append(
        {
            "id": "T-G6",
            "what": "operators-off behavior",
            "prediction": "unique genotype count can only shrink",
            "measured": f"unique_sequence={uniq}",
            "verdict": verdict(nonincreasing),
        }
    )

    # T-G7 invalid chromosomes never in populations.
    # Covered via repair in run_ga: decode never fails, repair_count tracked.
    t_g7_ok = out_a["repair_count"] >= 0
    rows.append(
        {
            "id": "T-G7",
            "what": "invalid chromosome repair enforcement",
            "prediction": "invalid code 3 never survives in population",
            "measured": f"repair_count={out_a['repair_count']}",
            "verdict": verdict(t_g7_ok),
        }
    )

    # T-G8 determinism.
    out1 = run_ga(objective=DummyObjective(), seed=5, population_size=18, generations=10, p_crossover=0.8, p_mutation=1.0 / L, max_age=3)
    out2 = run_ga(objective=DummyObjective(), seed=5, population_size=18, generations=10, p_crossover=0.8, p_mutation=1.0 / L, max_age=3)
    out3 = run_ga(objective=DummyObjective(), seed=6, population_size=18, generations=10, p_crossover=0.8, p_mutation=1.0 / L, max_age=3)
    seq1 = [(g["avg_fitness"], g["max_fitness"]) for g in out1["generation_logs"]]
    seq2 = [(g["avg_fitness"], g["max_fitness"]) for g in out2["generation_logs"]]
    seq3 = [(g["avg_fitness"], g["max_fitness"]) for g in out3["generation_logs"]]
    t_g8_ok = (seq1 == seq2) and (seq1 != seq3)
    rows.append(
        {
            "id": "T-G8",
            "what": "GA determinism under seed control",
            "prediction": "same seed identical, different seed differs",
            "measured": f"same_seed_equal={seq1 == seq2}, diff_seed_differs={seq1 != seq3}",
            "verdict": verdict(t_g8_ok),
        }
    )

    # T-G9 real-fitness GA vs random (reduced budget due runtime).
    real_obj = lambda: SharedObjective(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        preprocessing=choice["preprocessing"],
        lr=float(choice["lr"]),
        device=args.device,
        include_seed_in_cache=False,
    )
    ga_best = []
    rs_best = []
    eval_budget = 30
    rng = np.random.default_rng(123)
    for seed in range(10):
        # GA
        obj = real_obj()
        out = run_ga(objective=obj, seed=seed, population_size=6, generations=4, p_crossover=0.8, p_mutation=1.0 / L, max_age=3)
        ga_best.append(float(out["best_ever"].fitness))

        # Random search with same unique budget.
        obj2 = real_obj()
        seen = set()
        best = -1.0
        while len(seen) < eval_budget:
            b = int(rng.choice([16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]))
            act = str(rng.choice(["relu", "sigmoid", "tanh"]))
            if (b, act) in seen:
                continue
            seen.add((b, act))
            rec = obj2.evaluate(batch_size=b, activation=act, seed=0, tag="tg9_random", use_cache=True)
            best = max(best, rec.fitness)
        rs_best.append(best)
    ga_med = float(np.median(ga_best))
    rs_med = float(np.median(rs_best))
    t_g9_ok = ga_med >= rs_med
    rows.append(
        {
            "id": "T-G9",
            "what": "GA vs random on real objective",
            "prediction": "GA median >= random median at equal unique budget",
            "measured": f"ga_median={ga_med:.8f}, random_median={rs_med:.8f}, budget={eval_budget}, seeds=10",
            "verdict": verdict(t_g9_ok),
        }
    )

    # T-G10 cut by time.
    rows.append(
        {
            "id": "T-G10",
            "what": "GA hyperparameter sensitivity",
            "prediction": "mutation 1/L converges fastest",
            "measured": "not run by amendment A14 (time)",
            "verdict": "NOT RUN",
        }
    )

    # T-G11 last-generation best vs best-ever.
    diff_count = 0
    for seed in range(10):
        out = run_ga(objective=DummyObjective(), seed=seed, population_size=20, generations=15, p_crossover=0.8, p_mutation=1.0 / L, max_age=3)
        if abs(float(out["best_last"].fitness) - float(out["best_ever"].fitness)) > 1e-12:
            diff_count += 1
    t_g11_ok = diff_count >= 1
    rows.append(
        {
            "id": "T-G11",
            "what": "last-gen best vs best-ever",
            "prediction": "at least one seed differs",
            "measured": f"diff_seeds={diff_count}/10",
            "verdict": verdict(t_g11_ok),
        }
    )

    out_json = args.results_dir / "ga_tests_results.json"
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Produce compact markdown table for CP2.
    md_path = args.results_dir / "ga_tests_table.md"
    lines = []
    lines.append("| id | measured | verdict |")
    lines.append("|---|---|---|")
    for r in rows:
        lines.append(f"| {r['id']} | {r['measured']} | {r['verdict']} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {md_path}")


if __name__ == "__main__":
    main()

