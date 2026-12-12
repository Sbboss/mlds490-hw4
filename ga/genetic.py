"""GA implementation: roulette, one-point crossover, age-based selection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core.objective import SharedObjective
from core.search_space import bitstring_to_config


L = 12


@dataclass
class Individual:
    bits: np.ndarray  # shape (12,), values in {0,1}
    age: int = 0
    fitness: float | None = None
    best_epoch: int | None = None
    epochs_run: int | None = None
    converged: bool | None = None
    suspicious_plateau: bool | None = None
    diverged: bool | None = None
    seconds: float | None = None

    def key(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self.bits.tolist())


def repair_activation_bits(bits: np.ndarray, rng: np.random.Generator) -> int:
    """Repair invalid activation code 3; returns 1 if repaired else 0."""
    code = (int(bits[10]) << 1) | int(bits[11])
    if code != 3:
        return 0
    new_code = int(rng.integers(0, 3))
    bits[10] = (new_code >> 1) & 1
    bits[11] = new_code & 1
    return 1


def random_individual(rng: np.random.Generator) -> tuple[Individual, int]:
    bits = rng.integers(0, 2, size=L, dtype=np.int8)
    repairs = repair_activation_bits(bits, rng)
    return Individual(bits=bits, age=0), repairs


def decode_individual(ind: Individual) -> tuple[int, str]:
    return bitstring_to_config(ind.bits.tolist())


def evaluate_individual(ind: Individual, obj: SharedObjective, generation: int, use_cache: bool = True) -> Individual:
    b, act = decode_individual(ind)
    rec = obj.evaluate(batch_size=b, activation=act, tag=f"generation={generation}", use_cache=use_cache)
    ind.fitness = rec.fitness
    ind.best_epoch = rec.best_epoch
    ind.epochs_run = rec.epochs_run
    ind.converged = rec.converged
    ind.suspicious_plateau = rec.suspicious_plateau
    ind.diverged = rec.diverged
    ind.seconds = rec.seconds
    return ind


def roulette_select(population: list[Individual], rng: np.random.Generator, n: int) -> tuple[np.ndarray, str]:
    fit = np.array([0.0 if (ind.fitness is None or np.isnan(ind.fitness)) else float(ind.fitness) for ind in population], dtype=np.float64)
    if np.allclose(fit, fit[0]) or np.sum(fit) <= 0.0:
        probs = np.full(len(population), 1.0 / len(population), dtype=np.float64)
        reason = "uniform_fallback"
    else:
        probs = fit / np.sum(fit)
        reason = "fitness_proportional"
    idx = rng.choice(len(population), size=n, replace=True, p=probs)
    return idx, reason


def one_point_crossover(
    p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator, p_c: float
) -> tuple[np.ndarray, np.ndarray, int | None]:
    if rng.random() >= p_c:
        return p1.copy(), p2.copy(), None
    cut = int(rng.integers(1, L))
    c1 = np.concatenate([p1[:cut], p2[cut:]])
    c2 = np.concatenate([p2[:cut], p1[cut:]])
    return c1, c2, cut


def mutate(bits: np.ndarray, rng: np.random.Generator, p_m: float) -> np.ndarray:
    flips = rng.random(size=L) < p_m
    out = bits.copy()
    out[flips] = 1 - out[flips]
    return out


def run_ga(
    *,
    objective: SharedObjective,
    seed: int,
    population_size: int = 20,
    generations: int = 15,
    p_crossover: float = 0.8,
    p_mutation: float = 1.0 / L,
    max_age: int = 3,
) -> dict:
    rng = np.random.default_rng(seed)

    population: list[Individual] = []
    repair_count = 0
    for _ in range(population_size):
        ind, repairs = random_individual(rng)
        repair_count += repairs
        population.append(ind)

    generation_logs = []
    population_snapshots = []
    best_ever = None

    for g in range(generations):
        if g > 0:
            for ind in population:
                ind.age += 1

        before_calls = objective.n_calls
        before_hits = objective.n_cache_hits

        # Evaluate current population.
        for i in range(len(population)):
            population[i] = evaluate_individual(population[i], objective, generation=g, use_cache=True)

        fits = np.array([float(ind.fitness) for ind in population], dtype=np.float64)
        best_idx = int(np.argmax(fits))
        best_ind = population[best_idx]
        if (best_ever is None) or (best_ind.fitness > best_ever.fitness):
            best_ever = Individual(
                bits=best_ind.bits.copy(),
                age=best_ind.age,
                fitness=best_ind.fitness,
                best_epoch=best_ind.best_epoch,
                epochs_run=best_ind.epochs_run,
                converged=best_ind.converged,
                suspicious_plateau=best_ind.suspicious_plateau,
                diverged=best_ind.diverged,
                seconds=best_ind.seconds,
            )

        parent_idx, roulette_reason = roulette_select(population, rng, population_size)
        parents = [population[i] for i in parent_idx.tolist()]

        offspring: list[Individual] = []
        crossover_cuts = []
        for i in range(0, population_size, 2):
            p1 = parents[i].bits
            p2 = parents[(i + 1) % population_size].bits
            c1, c2, cut = one_point_crossover(p1, p2, rng, p_crossover)
            if cut is not None:
                crossover_cuts.append(cut)
            c1 = mutate(c1, rng, p_mutation)
            c2 = mutate(c2, rng, p_mutation)
            repair_count += repair_activation_bits(c1, rng)
            repair_count += repair_activation_bits(c2, rng)
            offspring.append(Individual(bits=c1, age=0))
            offspring.append(Individual(bits=c2, age=0))
        offspring = offspring[:population_size]

        for i in range(len(offspring)):
            offspring[i] = evaluate_individual(offspring[i], objective, generation=g, use_cache=True)

        # Age-based selection from current population + offspring.
        pool = population + offspring
        pool = [ind for ind in pool if ind.age < max_age]
        if len(pool) > population_size:
            pool.sort(key=lambda x: float(x.fitness), reverse=True)
            survivors = pool[:population_size]
            fill_count = 0
        elif len(pool) < population_size:
            fill_count = population_size - len(pool)
            survivors = list(pool)
            for _ in range(fill_count):
                ind, repairs = random_individual(rng)
                repair_count += repairs
                ind = evaluate_individual(ind, objective, generation=g, use_cache=True)
                survivors.append(ind)
        else:
            survivors = list(pool)
            fill_count = 0

        population = survivors

        unique_genotypes = len({ind.key() for ind in population})
        age_hist = {}
        for ind in population:
            age_hist[ind.age] = age_hist.get(ind.age, 0) + 1
        best_last = max(population, key=lambda x: float(x.fitness))
        b_last, act_last = decode_individual(best_last)
        gen_log = {
            "generation": g,
            "avg_fitness": float(np.mean([ind.fitness for ind in population])),
            "max_fitness": float(np.max([ind.fitness for ind in population])),
            "min_fitness": float(np.min([ind.fitness for ind in population])),
            "unique_genotypes": unique_genotypes,
            "age_histogram": age_hist,
            "best_B": b_last,
            "best_activation": act_last,
            "cache_hits_this_gen": objective.n_cache_hits - before_hits,
            "calls_this_gen": objective.n_calls - before_calls,
            "roulette_mode": roulette_reason,
            "n_crossover_events": len(crossover_cuts),
            "fill_count": fill_count,
        }
        generation_logs.append(gen_log)
        for ind in population:
            b_snap, act_snap = decode_individual(ind)
            population_snapshots.append(
                {
                    "generation": g,
                    "B": b_snap,
                    "activation": act_snap,
                    "age": ind.age,
                    "fitness": float(ind.fitness),
                }
            )

    best_last = max(population, key=lambda x: float(x.fitness))
    best_last_b, best_last_act = decode_individual(best_last)
    best_ever_b, best_ever_act = decode_individual(best_ever)
    return {
        "population": population,
        "generation_logs": generation_logs,
        "best_last": best_last,
        "best_last_decoded": {"B": best_last_b, "activation": best_last_act},
        "best_ever": best_ever,
        "best_ever_decoded": {"B": best_ever_b, "activation": best_ever_act},
        "repair_count": repair_count,
        "population_snapshots": population_snapshots,
        "n_calls": objective.n_calls,
        "n_evaluations": objective.n_evaluations,
        "n_cache_hits": objective.n_cache_hits,
    }

