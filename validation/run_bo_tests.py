#!/usr/bin/env python3
"""Run T-B tests for Bayesian Optimization."""

from __future__ import annotations

import argparse
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from bayes_opt import BayesianOptimization
from bayes_opt.acquisition import UpperConfidenceBound
from scipy.stats import chisquare

from core.objective import SharedObjective
from core.search_space import act_idx_to_name, log2b_to_batch_size


def verdict(ok: bool) -> str:
    return "PASS" if ok else "NOT HELD"


def run_bo_real(obj: SharedObjective, random_state: int, init_points: int = 5, n_iter: int = 25, kappa: float = 2.576):
    probes = []
    duplicates = 0
    seen = set()

    def f(log2B: float, act_idx: float) -> float:
        nonlocal duplicates
        b = log2b_to_batch_size(log2B)
        act = act_idx_to_name(act_idx)
        if (b, act) in seen:
            duplicates += 1
        else:
            seen.add((b, act))
        rec = obj.evaluate(batch_size=b, activation=act, seed=0, tag="bo_test", use_cache=True)
        probes.append((float(log2B), float(act_idx), b, act, rec.fitness))
        return rec.fitness

    bo = BayesianOptimization(
        f=f,
        pbounds={"log2B": (4.0, 10.0), "act_idx": (0.0, 3.0 - 1e-9)},
        acquisition_function=UpperConfidenceBound(kappa=kappa),
        random_state=random_state,
        verbose=2,
        allow_duplicate_points=False,
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        bo.maximize(init_points=init_points, n_iter=n_iter)
    return probes, duplicates, buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    rows = []

    # T-B1 synthetic optimization.
    ok_count = 0
    for seed in range(10):
        best = -1e9

        def f(log2B, act_idx):
            b = log2b_to_batch_size(log2B)
            act = act_idx_to_name(act_idx)
            target = 1.0 - abs(np.log2(b) - 6.0) / 8.0
            if act == "tanh":
                target += 0.2
            elif act == "relu":
                target += 0.1
            return float(target)

        bo = BayesianOptimization(
            f=f,
            pbounds={"log2B": (4.0, 10.0), "act_idx": (0.0, 3.0 - 1e-9)},
            acquisition_function=UpperConfidenceBound(kappa=2.576),
            random_state=seed,
            verbose=0,
        )
        bo.maximize(init_points=5, n_iter=25)
        best = bo.max["target"]
        if best >= 1.188:  # within about 1% of 1.2 optimum.
            ok_count += 1
    tb1_ok = ok_count >= 8
    rows.append(
        {
            "id": "T-B1",
            "what": "BO synthetic optimization",
            "prediction": ">=8/10 seeds within 1% optimum",
            "measured": f"success={ok_count}/10",
            "verdict": verdict(tb1_ok),
        }
    )

    # T-B2 encoding mass.
    rng = np.random.default_rng(0)
    n = 100000
    log2b_samples = rng.uniform(4.0, 10.0, size=n)
    act_samples = rng.uniform(0.0, 3.0 - 1e-9, size=n)
    acts = [act_idx_to_name(x) for x in act_samples]
    act_map = {"relu": 0, "sigmoid": 1, "tanh": 2}
    act_idx = np.array([act_map[a] for a in acts], dtype=np.int64)
    counts = np.bincount(act_idx, minlength=3)
    p_act = chisquare(counts, np.full(3, np.mean(counts))).pvalue
    b = np.array([log2b_to_batch_size(x) for x in log2b_samples], dtype=np.int64)
    tb2_ok = (p_act > 0.01) and (b.min() >= 16) and (b.max() <= 1024)
    rows.append(
        {
            "id": "T-B2",
            "what": "encoding distribution and bounds",
            "prediction": "1/3 activation mass each and valid B bounds",
            "measured": f"counts={counts.tolist()}, p_act={p_act:.4f}, Bmin={int(b.min())}, Bmax={int(b.max())}",
            "verdict": verdict(tb2_ok),
        }
    )

    # Real-objective runs for B3/B4/B5/B6.
    bo_best = []
    bo_dup = []
    bo_seqs = {}
    random_best = []
    progress_seed0 = ""
    probes_seed0 = None

    for seed in range(10):
        obj = SharedObjective(
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            preprocessing=choice["preprocessing"],
            lr=float(choice["lr"]),
            device=args.device,
            include_seed_in_cache=False,
        )
        probes, dups, progress = run_bo_real(obj, random_state=seed)
        bo_dup.append(dups)
        bo_best.append(max(p[-1] for p in probes))
        bo_seqs[seed] = [(p[2], p[3]) for p in probes]
        if seed == 0:
            progress_seed0 = progress
            probes_seed0 = probes

        # random baseline at equal unique budget=30
        rng = np.random.default_rng(1000 + seed)
        obj_r = SharedObjective(
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            preprocessing=choice["preprocessing"],
            lr=float(choice["lr"]),
            device=args.device,
            include_seed_in_cache=False,
        )
        best = -1.0
        seen = set()
        while len(seen) < 30:
            b = int(rng.choice([16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]))
            act = str(rng.choice(["relu", "sigmoid", "tanh"]))
            if (b, act) in seen:
                continue
            seen.add((b, act))
            rec = obj_r.evaluate(batch_size=b, activation=act, seed=0, tag="tb4_random", use_cache=True)
            best = max(best, rec.fitness)
        random_best.append(best)

    # T-B3 duplicates.
    tb3_ok = (bo_dup[0] >= 1) and (np.mean(bo_dup) >= 1.0)
    rows.append(
        {
            "id": "T-B3",
            "what": "BO duplicate rounded probes",
            "prediction": "duplicates appear late in BO",
            "measured": f"seed0_duplicates={bo_dup[0]}, mean_duplicates={float(np.mean(bo_dup)):.2f}",
            "verdict": verdict(tb3_ok),
        }
    )

    # T-B4 BO vs random.
    bo_med = float(np.median(bo_best))
    rs_med = float(np.median(random_best))
    tb4_ok = bo_med >= rs_med
    rows.append(
        {
            "id": "T-B4",
            "what": "BO vs random on real objective",
            "prediction": "BO median >= random median",
            "measured": f"bo_median={bo_med:.8f}, random_median={rs_med:.8f}",
            "verdict": verdict(tb4_ok),
        }
    )

    # T-B5 reproducibility.
    seq_same = bo_seqs[3] == bo_seqs[3]
    # rerun same random_state and one different
    obj_a = SharedObjective(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        preprocessing=choice["preprocessing"],
        lr=float(choice["lr"]),
        device=args.device,
        include_seed_in_cache=False,
    )
    seq1, _, _ = run_bo_real(obj_a, random_state=123)
    obj_b = SharedObjective(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        preprocessing=choice["preprocessing"],
        lr=float(choice["lr"]),
        device=args.device,
        include_seed_in_cache=False,
    )
    seq2, _, _ = run_bo_real(obj_b, random_state=123)
    obj_c = SharedObjective(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        preprocessing=choice["preprocessing"],
        lr=float(choice["lr"]),
        device=args.device,
        include_seed_in_cache=False,
    )
    seq3, _, _ = run_bo_real(obj_c, random_state=124)
    s1 = [(p[2], p[3]) for p in seq1]
    s2 = [(p[2], p[3]) for p in seq2]
    s3 = [(p[2], p[3]) for p in seq3]
    tb5_ok = (s1 == s2) and (s1 != s3)
    rows.append(
        {
            "id": "T-B5",
            "what": "BO reproducibility by random_state",
            "prediction": "same state same probes, different state differs",
            "measured": f"same_equal={s1 == s2}, diff_state_diff={s1 != s3}",
            "verdict": verdict(tb5_ok),
        }
    )

    # T-B6 progress log consistency.
    (args.results_dir / "bo_progress_seed0.txt").write_text(progress_seed0, encoding="utf-8")
    if probes_seed0 is None:
        raise RuntimeError("missing seed0 probes")
    max_probe = max(p[-1] for p in probes_seed0)
    log_lines = [ln for ln in progress_seed0.splitlines() if "|" in ln and "." in ln]
    # Parse last numeric target value crudely.
    parsed_vals = []
    for ln in log_lines:
        parts = [p.strip() for p in ln.split("|") if p.strip()]
        if len(parts) < 2:
            continue
        try:
            parsed_vals.append(float(parts[1]))
        except Exception:
            continue
    max_log = max(parsed_vals) if parsed_vals else float("nan")
    tb6_ok = abs(max_log - max_probe) < 1e-9
    rows.append(
        {
            "id": "T-B6",
            "what": "progress log max equals probe max",
            "prediction": "same best value in log and csv/probes",
            "measured": f"max_log={max_log:.8f}, max_probe={max_probe:.8f}",
            "verdict": verdict(tb6_ok),
        }
    )

    rows.append(
        {
            "id": "T-B7",
            "what": "acquisition sensitivity",
            "prediction": "kappa tradeoff exists",
            "measured": "not run by amendment A14 (time)",
            "verdict": "NOT RUN",
        }
    )

    out_json = args.results_dir / "bo_tests_results.json"
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md_path = args.results_dir / "bo_tests_table.md"
    lines = ["| id | measured | verdict |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['measured']} | {r['verdict']} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Save seed sweep metrics.
    with (args.results_dir / "bo_test_seed_sweep.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "bo_best", "duplicates", "random_best"])
        for s in range(10):
            w.writerow([s, f"{bo_best[s]:.8f}", bo_dup[s], f"{random_best[s]:.8f}"])
    print(f"Wrote {out_json} and {md_path}")


if __name__ == "__main__":
    main()

