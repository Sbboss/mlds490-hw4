#!/usr/bin/env python3
"""Run system tests T-S1..T-S8 with strict clause reporting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core.objective import SharedObjective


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

    grid_rows = list(csv.DictReader((args.results_dir / "grid_truth.csv").open("r", encoding="utf-8")))
    # T-S1 consistency check against pilot (not independent).
    best = max(grid_rows, key=lambda r: float(r["mean_fitness"]))
    best_B = int(best["B"])
    best_act = best["activation"]
    pilot_rows = list(csv.DictReader((args.results_dir / "frozen_9cell_table.csv").open("r", encoding="utf-8")))
    pilot_best = max(pilot_rows, key=lambda r: float(r["mean_best_f1"]))
    pilot_best_B = int(pilot_best["B"])
    pilot_best_act = pilot_best["activation"]
    b_by_act = {}
    for act in ["relu", "sigmoid", "tanh"]:
        sub = [r for r in grid_rows if r["activation"] == act]
        sub_best = max(sub, key=lambda r: float(r["mean_fitness"]))
        b_by_act[act] = int(sub_best["B"])
    ts1_ok = (best_B <= 64) and (best_act == pilot_best_act)
    rows.append(
        {
            "id": "T-S1",
            "what": "consistency check vs pilot landscape (not independent)",
            "prediction": "grid best aligns with pilot trend and low-B optimum",
            "measured": f"grid_best=(B={best_B},act={best_act}), pilot_best=(B={pilot_best_B},act={pilot_best_act}), per_act_best_B={b_by_act}",
            "verdict": verdict(ts1_ok),
        }
    )

    ga_sum = json.loads((args.results_dir / "ga_run_summary_seed0.json").read_text(encoding="utf-8"))
    bo_sum = json.loads((args.results_dir / "bo_run_summary_seed0.json").read_text(encoding="utf-8"))
    ga_cfg = (int(ga_sum["best_last"]["B"]), ga_sum["best_last"]["activation"], float(ga_sum["best_last"]["fitness"]))
    bo_cfg = (int(bo_sum["best"]["B"]), bo_sum["best"]["activation"], float(bo_sum["best"]["fitness"]))

    # T-S2 noise study.
    obj = SharedObjective(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        preprocessing=choice["preprocessing"],
        lr=float(choice["lr"]),
        device=args.device,
        include_seed_in_cache=True,
    )
    noise_lines = []
    for name, (b, act, fit0) in [("ga", ga_cfg), ("bo", bo_cfg)]:
        vals = []
        for seed in [1, 2, 3, 4]:
            rec = obj.evaluate(batch_size=b, activation=act, seed=seed, tag=f"ts2_{name}", use_cache=True)
            vals.append(rec.fitness)
        mean_other = float(np.mean(vals))
        noise_lines.append((name, fit0, mean_other, float(np.std(vals))))
    # Top-5 ranking noise: compare seed0 ranking vs seed1-4 mean ranking.
    grid_runs = list(csv.DictReader((args.results_dir / "grid_truth_runs.csv").open("r", encoding="utf-8")))
    seed0_score = {}
    mean_score = {}
    for r in grid_rows:
        key = (int(r["B"]), r["activation"])
        seed0_score[key] = float(r["fit_seed0"])
    for key in seed0_score:
        vals = [float(x["fitness"]) for x in grid_runs if int(x["B"]) == key[0] and x["activation"] == key[1] and int(x["seed"]) in [1, 2, 3, 4]]
        mean_score[key] = float(np.mean(vals))
    top5_seed0 = [k for k, _ in sorted(seed0_score.items(), key=lambda kv: kv[1], reverse=True)[:5]]
    top5_mean = [k for k, _ in sorted(mean_score.items(), key=lambda kv: kv[1], reverse=True)[:5]]
    overlap = len(set(top5_seed0).intersection(set(top5_mean)))
    ts2_ok = overlap < 5
    rows.append(
        {
            "id": "T-S2",
            "what": "noise study of selected configs and top-5 ranking",
            "prediction": "nontrivial seed noise affects ranking",
            "measured": f"selected={noise_lines}, top5_overlap_seed0_vs_mean={overlap}/5",
            "verdict": verdict(ts2_ok),
        }
    )

    # T-S3 selection bias (validation vs test).
    ga_final = json.loads((args.results_dir / "ga_final.json").read_text(encoding="utf-8"))
    bo_final = json.loads((args.results_dir / "bo_final.json").read_text(encoding="utf-8"))
    ga_gap = ga_final["test_f1"] - ga_sum["best_last"]["fitness"]
    bo_gap = bo_final["test_f1"] - bo_sum["best"]["fitness"]
    ts3_ok = (abs(ga_gap) <= 0.02) and (abs(bo_gap) <= 0.02)
    rows.append(
        {
            "id": "T-S3",
            "what": "validation/test selection bias",
            "prediction": "test within ~1-2 points of validation",
            "measured": f"ga_gap={ga_gap:.6f}, bo_gap={bo_gap:.6f}",
            "verdict": verdict(ts3_ok),
        }
    )

    # T-S4 final retrain sanity + repeat table.
    ga_curve = np.array(ga_final["train_f1_curve"], dtype=float)
    bo_curve = np.array(bo_final["train_f1_curve"], dtype=float)
    ga_ok = ga_curve[-1] >= ga_sum["best_last"]["fitness"]
    bo_ok = bo_curve[-1] >= bo_sum["best"]["fitness"]
    test_gap = abs(ga_final["test_f1"] - bo_final["test_f1"])
    repeat_table_path = args.results_dir / "repeat_test_eval.csv"
    repeat_rows = list(csv.DictReader(repeat_table_path.open("r", encoding="utf-8"))) if repeat_table_path.exists() else []
    repeat_count = len(repeat_rows)
    repeat_ok = repeat_count > 0
    if repeat_rows:
        max_abs_gap = max(abs(float(r["test_f1"]) - float(r["val_f1"])) for r in repeat_rows)
    else:
        max_abs_gap = float("inf")
    ts4_ok = ga_ok and bo_ok and (test_gap <= 0.03) and repeat_ok
    rows.append(
        {
            "id": "T-S4",
            "what": "final retrain sanity",
            "prediction": "final train >= search val and repeat test table is present",
            "measured": f"ga_final_vs_val={ga_curve[-1]:.6f}/{ga_sum['best_last']['fitness']:.6f}, bo_final_vs_val={bo_curve[-1]:.6f}/{bo_sum['best']['fitness']:.6f}, canonical_test_gap={test_gap:.6f}, repeat_rows={repeat_count}, repeat_max_abs(test-val)={max_abs_gap:.6f}",
            "verdict": verdict(ts4_ok),
        }
    )

    # T-S5 budget race.
    ga_curve_rows = list(csv.DictReader((args.results_dir / "ga_curve_repeats.csv").open("r", encoding="utf-8")))
    bo_curve_rows = list(csv.DictReader((args.results_dir / "bo_curve_repeats.csv").open("r", encoding="utf-8")))
    rnd_curve_rows = list(csv.DictReader((args.results_dir / "random_curve_main.csv").open("r", encoding="utf-8")))

    def summarize(curve_rows):
        by_eval = {}
        for r in curve_rows:
            i = int(r["unique_eval_index"] if "unique_eval_index" in r else r["eval_index"])
            by_eval.setdefault(i, []).append(float(r["best_so_far"]))
        summary = []
        for i in sorted(by_eval):
            vals = np.array(by_eval[i], dtype=float)
            summary.append((i, float(np.median(vals)), float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))))
        return summary

    ga_sum_curve = summarize(ga_curve_rows)
    bo_sum_curve = summarize(bo_curve_rows)
    rnd_sum_curve = summarize(rnd_curve_rows)

    with (args.results_dir / "budget_race_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "eval_index", "median", "q25", "q75"])
        for method, data in [("ga", ga_sum_curve), ("bo", bo_sum_curve), ("random", rnd_sum_curve)]:
            for i, med, q25, q75 in data:
                w.writerow([method, i, f"{med:.8f}", f"{q25:.8f}", f"{q75:.8f}"])

    # Strict clause checks at 30 unique evaluations.
    med_by_eval = {}
    for method, data in [("ga", ga_sum_curve), ("bo", bo_sum_curve), ("random", rnd_sum_curve)]:
        med_by_eval[method] = {i: med for i, med, _q25, _q75 in data}

    i30 = 29
    c1 = med_by_eval["bo"].get(i30, -1.0) >= med_by_eval["random"].get(i30, 1e9)
    c2 = med_by_eval["ga"].get(i30, -1.0) >= med_by_eval["random"].get(i30, 1e9)
    over = [i for i in sorted(set(med_by_eval["ga"]).intersection(set(med_by_eval["random"]))) if med_by_eval["ga"][i] > med_by_eval["random"][i]]
    first_over = over[0] if over else None
    c3 = first_over is not None
    final_common = max(sorted(set(med_by_eval["ga"]).intersection(set(med_by_eval["bo"]))))
    c4 = med_by_eval["bo"][final_common] >= med_by_eval["ga"][final_common]
    failing = [name for name, ok in [("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4)] if not ok]
    ts5_ok = c1 and c2 and c3 and c4
    rows.append(
        {
            "id": "T-S5",
            "what": "budget race curves",
            "prediction": "all strict clauses C1..C4 hold",
            "measured": f"C1_bo30_vs_rand30={med_by_eval['bo'].get(i30, float('nan')):.8f}>={med_by_eval['random'].get(i30, float('nan')):.8f}; C2_ga30_vs_rand30={med_by_eval['ga'].get(i30, float('nan')):.8f}>={med_by_eval['random'].get(i30, float('nan')):.8f}; C3_first_ga_over_rand={first_over}; C4_bo_final_vs_ga_final@{final_common}={med_by_eval['bo'][final_common]:.8f}>={med_by_eval['ga'][final_common]:.8f}; failing={failing}",
            "verdict": verdict(ts5_ok),
        }
    )

    rows.append(
        {
            "id": "T-S6",
            "what": "activation ablation",
            "prediction": "activation and B not fully separable",
            "measured": "not run by amendment A14 (time)",
            "verdict": "NOT RUN",
        }
    )
    rows.append(
        {
            "id": "T-S7",
            "what": "lr confound mini-grid check",
            "prediction": "B=1024 improves at higher lr and gap shrinks",
            "measured": "not run yet",
            "verdict": "NOT RUN",
        }
    )
    rows.append(
        {
            "id": "T-S8",
            "what": "patience diagnostic reruns",
            "prediction": "sigmoid128 and tanh512 rise by >=0.02 vs frozen rule",
            "measured": "not run yet",
            "verdict": "NOT RUN",
        }
    )

    ts7_path = args.results_dir / "ts7_lr_confound_verdict.json"
    if ts7_path.exists():
        ts7 = json.loads(ts7_path.read_text(encoding="utf-8"))
        for r in rows:
            if r["id"] == "T-S7":
                r["measured"] = (
                    f"clause_a_all={ts7['clause_a_all']}, clause_b_all={ts7['clause_b_all']}, "
                    f"clause_c_relu={ts7['clause_c_relu']}, relu_best_lr={ts7['relu_best_lr']}, relu_best_B={ts7['relu_best_B_at_best_lr']}"
                )
                r["verdict"] = verdict(bool(ts7["overall_pass"]))

    ts8_path = args.results_dir / "ts8_patience40_verdict.json"
    if ts8_path.exists():
        ts8 = json.loads(ts8_path.read_text(encoding="utf-8"))
        for r in rows:
            if r["id"] == "T-S8":
                r["measured"] = (
                    f"sigmoid128_delta={ts8['sigmoid_B128_delta']:.8f}, tanh512_delta={ts8['tanh_B512_delta']:.8f}, "
                    f"clauses=({ts8['clause_sigmoid']},{ts8['clause_tanh']})"
                )
                r["verdict"] = verdict(bool(ts8["overall_pass"]))

    out_json = args.results_dir / "system_tests_results.json"
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md = args.results_dir / "system_tests_table.md"
    lines = ["| id | measured | verdict |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['measured']} | {r['verdict']} |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {md}")


if __name__ == "__main__":
    main()

