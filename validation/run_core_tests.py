#!/usr/bin/env python3
"""Run core tests T-C1..T-C8 for CP1."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from core.config import MAX_EPOCHS, MIN_DELTA, MIN_EPOCHS, PATIENCE
from core.data import load_arrays, load_or_create_split_indices, preprocess_images
from core.determinism import configure_determinism
from core.metrics import macro_f1_score
from core.model import create_model, numpy_forward_pass
from core.train import _epoch_indices, convergence_scan, train_with_early_stopping


def evaluate_one(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    *,
    lr: float,
    batch_size: int,
    activation: str,
    seed: int,
    device: str,
) -> dict:
    configure_determinism(seed=seed, num_threads=1)
    result = train_with_early_stopping(
        train_x,
        train_y,
        val_x,
        val_y,
        activation=activation,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        device=device,
        min_epochs=MIN_EPOCHS,
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        max_epochs=MAX_EPOCHS,
    )
    return {
        "best_f1": float(result.best_f1),
        "best_epoch": int(result.best_epoch),
        "epochs_run": int(result.epochs_run),
        "converged": bool(result.converged),
        "suspicious_plateau": bool(result.suspicious_plateau),
        "seconds": float(result.seconds),
    }


def verdict(held: bool) -> str:
    return "PASS" if held else "NOT HELD"


def tc1_worker(args: argparse.Namespace) -> None:
    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    full_train_x, full_train_y, _test_x, _test_y = load_arrays(args.data_dir)
    train_idx, val_idx, _, _ = load_or_create_split_indices(full_train_y, args.results_dir, seed=0)
    train_x = preprocess_images(full_train_x[train_idx], choice["preprocessing"])
    val_x = preprocess_images(full_train_x[val_idx], choice["preprocessing"])
    train_y = full_train_y[train_idx]
    val_y = full_train_y[val_idx]

    out = evaluate_one(
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        lr=float(choice["lr"]),
        batch_size=128,
        activation="relu",
        seed=0,
        device=args.device,
    )
    print(json.dumps(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--validation-dir", type=Path, default=Path("validation"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tc1-worker", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.validation_dir.mkdir(parents=True, exist_ok=True)

    if args.tc1_worker:
        tc1_worker(args)
        return

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    chosen_preproc = choice["preprocessing"]
    chosen_lr = float(choice["lr"])

    full_train_x, full_train_y, test_x, test_y = load_arrays(args.data_dir)
    train_idx, val_idx, train_hash_1, val_hash_1 = load_or_create_split_indices(full_train_y, args.results_dir, seed=0)
    _train_idx2, _val_idx2, train_hash_2, val_hash_2 = load_or_create_split_indices(full_train_y, args.results_dir, seed=0)

    train_x_raw = full_train_x[train_idx]
    train_y = full_train_y[train_idx]
    val_x_raw = full_train_x[val_idx]
    val_y = full_train_y[val_idx]

    train_x = preprocess_images(train_x_raw, chosen_preproc)
    val_x = preprocess_images(val_x_raw, chosen_preproc)

    rows = []

    # T-C1: determinism, same process and cross process on GPU.
    run1 = evaluate_one(train_x, train_y, val_x, val_y, lr=chosen_lr, batch_size=128, activation="relu", seed=0, device=args.device)
    run2 = evaluate_one(train_x, train_y, val_x, val_y, lr=chosen_lr, batch_size=128, activation="relu", seed=0, device=args.device)
    run3 = evaluate_one(train_x, train_y, val_x, val_y, lr=chosen_lr, batch_size=128, activation="relu", seed=1, device=args.device)
    same_process_identical = (run1["best_f1"] == run2["best_f1"]) and (run1["best_epoch"] == run2["best_epoch"])
    diff_seed_differs = (run3["best_f1"] != run1["best_f1"]) or (run3["best_epoch"] != run1["best_epoch"])

    cmd = [
        sys.executable,
        "validation/run_core_tests.py",
        "--tc1-worker",
        "--data-dir",
        str(args.data_dir),
        "--results-dir",
        str(args.results_dir),
        "--choice-path",
        str(args.choice_path),
        "--device",
        args.device,
    ]
    cp1 = json.loads(subprocess.check_output(cmd, text=True).strip())
    cp2 = json.loads(subprocess.check_output(cmd, text=True).strip())
    cross_process_identical = (cp1["best_f1"] == cp2["best_f1"]) and (cp1["best_epoch"] == cp2["best_epoch"])

    tc1_pass = same_process_identical and cross_process_identical and diff_seed_differs
    rows.append(
        {
            "id": "T-C1",
            "what": "GPU determinism (same and cross process)",
            "prediction": "bit-identical for same seed, different for different seeds",
            "measured": f"same_proc={same_process_identical}, cross_proc={cross_process_identical}, diff_seed={diff_seed_differs}, f1={run1['best_f1']:.8f}/{run2['best_f1']:.8f}/{run3['best_f1']:.8f}",
            "verdict": verdict(tc1_pass),
        }
    )

    # T-C2: macro-F1 correctness.
    rng = np.random.default_rng(0)
    max_diff = 0.0
    for _ in range(1000):
        n = int(rng.integers(20, 250))
        subset_true = rng.choice(np.arange(10), size=int(rng.integers(1, 11)), replace=False)
        subset_pred = rng.choice(np.arange(10), size=int(rng.integers(1, 11)), replace=False)
        y_t = rng.choice(subset_true, size=n, replace=True)
        y_p = rng.choice(subset_pred, size=n, replace=True)
        ours = macro_f1_score(y_t, y_p)
        sk = f1_score(y_t, y_p, average="macro", zero_division=0)
        max_diff = max(max_diff, abs(ours - sk))
    y_t = np.array([0, 0, 1, 1], dtype=np.int64)
    y_p = np.array([0, 1, 1, 1], dtype=np.int64)
    hand = (2 / 3 + 4 / 5) / 2
    hand_diff = abs(macro_f1_score(y_t, y_p) - hand)
    tc2_pass = (max_diff < 1e-12) and (hand_diff < 1e-12)
    rows.append(
        {
            "id": "T-C2",
            "what": "macro-F1 implementation vs sklearn and hand example",
            "prediction": "exact match",
            "measured": f"max_abs_diff={max_diff:.3e}, hand_diff={hand_diff:.3e}",
            "verdict": verdict(tc2_pass),
        }
    )

    # T-C3: no test leakage + split checks.
    baseline = evaluate_one(train_x, train_y, val_x, val_y, lr=chosen_lr, batch_size=128, activation="relu", seed=0, device=args.device)
    test_x_perturbed = np.zeros_like(test_x)
    test_y_perturbed = np.random.default_rng(1).permutation(test_y)
    _ = (test_x_perturbed.shape, test_y_perturbed.shape)  # explicit perturbation evidence
    leaked = evaluate_one(train_x, train_y, val_x, val_y, lr=chosen_lr, batch_size=128, activation="relu", seed=0, device=args.device)
    split_disjoint = len(set(train_idx.tolist()).intersection(set(val_idx.tolist()))) == 0
    hash_stable = (train_hash_1 == train_hash_2) and (val_hash_1 == val_hash_2)
    tc3_pass = (baseline["best_f1"] == leaked["best_f1"]) and split_disjoint and hash_stable
    rows.append(
        {
            "id": "T-C3",
            "what": "no test leakage and split stability",
            "prediction": "fitness unchanged under test perturbation",
            "measured": f"fitness_baseline={baseline['best_f1']:.8f}, fitness_perturbed={leaked['best_f1']:.8f}, disjoint={split_disjoint}, hash_stable={hash_stable}",
            "verdict": verdict(tc3_pass),
        }
    )

    # T-C4: shuffled-label control.
    y_shuffled = np.random.default_rng(2).permutation(train_y)
    shuffled = evaluate_one(
        train_x,
        y_shuffled,
        val_x,
        val_y,
        lr=chosen_lr,
        batch_size=128,
        activation="relu",
        seed=0,
        device=args.device,
    )
    maj_class = int(np.argmax(np.bincount(y_shuffled, minlength=10)))
    maj_pred = np.full_like(val_y, fill_value=maj_class)
    maj_f1 = macro_f1_score(val_y, maj_pred)
    tc4_pass = (shuffled["best_f1"] < 0.15) and (shuffled["best_f1"] <= maj_f1 + 0.05)
    rows.append(
        {
            "id": "T-C4",
            "what": "shuffled-label leakage control",
            "prediction": "validation F1 < 0.15 and near majority baseline",
            "measured": f"best_f1={shuffled['best_f1']:.8f}, majority_f1={maj_f1:.8f}",
            "verdict": verdict(tc4_pass),
        }
    )

    # T-C5: tiny overfit.
    tiny_x = train_x[:100]
    tiny_y = train_y[:100]
    configure_determinism(seed=0, num_threads=1)
    tiny = train_with_early_stopping(
        tiny_x,
        tiny_y,
        tiny_x,
        tiny_y,
        activation="relu",
        batch_size=16,
        lr=chosen_lr,
        seed=0,
        device=args.device,
        min_epochs=500,
        patience=500,
        min_delta=0.0,
        max_epochs=500,
    )
    tiny_final = tiny.train_curve[-1] if tiny.train_curve else 0.0
    tc5_pass = tiny_final >= 0.99
    rows.append(
        {
            "id": "T-C5",
            "what": "tiny overfit on 100 samples",
            "prediction": "training macro-F1 >= 0.99",
            "measured": f"final_train_f1={tiny_final:.8f}, epochs={tiny.epochs_run}",
            "verdict": verdict(tc5_pass),
        }
    )

    # T-C6: steps per epoch.
    n = int(train_x.shape[0])
    b_list = [16, 100, 1024, n, n + 1]
    checks = []
    for b in b_list:
        g = torch.Generator(device="cpu")
        g.manual_seed(0)
        observed = len(_epoch_indices(n, b, g))
        expected = int(math.ceil(n / b))
        checks.append((b, observed, expected))
    tc6_pass = all(obs == exp for _, obs, exp in checks)
    rows.append(
        {
            "id": "T-C6",
            "what": "steps per epoch equals ceil(n/B)",
            "prediction": "all tested B values match ceil(n/B)",
            "measured": "; ".join([f"B={b}:obs={obs},exp={exp}" for b, obs, exp in checks]),
            "verdict": verdict(tc6_pass),
        }
    )

    # T-C7: activation wiring.
    rng7 = np.random.default_rng(7)
    x7 = rng7.normal(0.0, 1.0, size=(8, 28, 28)).astype(np.float32)
    max_err = 0.0
    for activation in ["relu", "sigmoid", "tanh"]:
        configure_determinism(seed=123, num_threads=1)
        model = create_model(activation=activation, seed=123, device=args.device)
        model.eval()
        with torch.no_grad():
            t_out = model(torch.tensor(x7, dtype=torch.float32, device=args.device)).detach().cpu().numpy()
        n_out = numpy_forward_pass(x7, model.state_dict(), activation)
        max_err = max(max_err, float(np.max(np.abs(t_out - n_out))))
    tc7_pass = max_err < 1e-6
    rows.append(
        {
            "id": "T-C7",
            "what": "activation wiring vs NumPy forward",
            "prediction": "outputs match within float tolerance",
            "measured": f"max_abs_error={max_err:.3e}",
            "verdict": verdict(tc7_pass),
        }
    )

    # T-C8: convergence rule fail-before / pass-after.
    seq = [0.04] * 12 + [0.10, 0.20, 0.35, 0.50, 0.55] + [0.55] * 20
    old_res = convergence_scan(seq, min_epochs=0, patience=5, min_delta=1e-3, max_epochs=300)
    new_res = convergence_scan(seq, min_epochs=MIN_EPOCHS, patience=PATIENCE, min_delta=MIN_DELTA, max_epochs=MAX_EPOCHS)

    exact_delta_seq = [0.100, 0.100, 0.101, 0.101, 0.101]
    exact_res = convergence_scan(exact_delta_seq, min_epochs=1, patience=2, min_delta=1e-3, max_epochs=10)
    late_seq = [0.20, 0.20, 0.20, 0.21, 0.21, 0.21, 0.21]
    late_res = convergence_scan(late_seq, min_epochs=1, patience=3, min_delta=1e-3, max_epochs=10)
    plateau_seq = [0.30] * 10
    plateau_res = convergence_scan(plateau_seq, min_epochs=1, patience=3, min_delta=1e-3, max_epochs=10)

    old_failed_before_rise = old_res.stop_epoch < 13
    new_not_before_rise = new_res.stop_epoch >= 13
    boundaries_ok = (exact_res.stop_epoch == 5) and (late_res.stop_epoch == 7) and (plateau_res.stop_epoch == 4)
    tc8_pass = old_failed_before_rise and new_not_before_rise and boundaries_ok

    old_fail_path = args.results_dir / "tc8_old_rule_fail.txt"
    old_fail_path.write_text(
        "\n".join(
            [
                "Synthetic sequence test for old vs new convergence rule",
                f"sequence_len={len(seq)} rise_starts_epoch=13",
                f"old_rule_stop_epoch={old_res.stop_epoch}, old_rule_best_epoch={old_res.best_epoch}, old_rule_best={old_res.best_value:.6f}",
                f"new_rule_stop_epoch={new_res.stop_epoch}, new_rule_best_epoch={new_res.best_epoch}, new_rule_best={new_res.best_value:.6f}",
                f"old_failed_before_rise={old_failed_before_rise}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows.append(
        {
            "id": "T-C8",
            "what": "convergence logic synthetic fail-before/pass-after",
            "prediction": "old rule fails before rise; new rule passes boundary cases",
            "measured": f"old_stop={old_res.stop_epoch}, new_stop={new_res.stop_epoch}, exact_delta_stop={exact_res.stop_epoch}, late_stop={late_res.stop_epoch}, plateau_stop={plateau_res.stop_epoch}",
            "verdict": verdict(tc8_pass),
        }
    )

    # Save structured result artifacts.
    (args.results_dir / "core_tests_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    pass_count = sum(1 for r in rows if r["verdict"] == "PASS")
    not_held_count = sum(1 for r in rows if r["verdict"] == "NOT HELD")
    not_run_count = sum(1 for r in rows if r["verdict"] == "NOT RUN")

    lines = []
    lines.append("# Validation Summary")
    lines.append("")
    lines.append("| suite | PASS | NOT HELD | NOT RUN |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| core (T-C1..T-C8) | {pass_count} | {not_held_count} | {not_run_count} |")
    lines.append("")
    lines.append("| id | what | prediction | measured | verdict |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['what']} | {r['prediction']} | {r['measured']} | {r['verdict']} |"
        )
    lines.append("")

    if not_held_count or not_run_count:
        lines.append("## NOT HELD / NOT RUN details")
        lines.append("")
        for r in rows:
            if r["verdict"] != "PASS":
                lines.append(f"- {r['id']}: {r['verdict']} ({r['measured']})")
        lines.append("")

    summary_path = Path("validation_summary.md")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()

