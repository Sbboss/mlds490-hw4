#!/usr/bin/env python3
"""Final retraining on train+validation for selected GA/BO configs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from core.data import load_arrays, load_or_create_split_indices, preprocess_images
from core.determinism import configure_determinism
from core.metrics import macro_f1_score
from core.model import create_model


def train_fixed_epochs(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    activation: str,
    batch_size: int,
    lr: float,
    epochs: int,
    seed: int,
    device: str,
) -> dict:
    configure_determinism(seed=seed, num_threads=1)
    model = create_model(activation=activation, seed=seed, device=device)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    ce = torch.nn.CrossEntropyLoss()

    xtr = torch.tensor(x_train, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_train, dtype=torch.long, device=device)
    xte = torch.tensor(x_test, dtype=torch.float32, device=device)

    train_curve = []
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    n = xtr.shape[0]
    for _epoch in range(1, epochs + 1):
        perm = torch.randperm(n, generator=g, device="cpu")
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size].to(device=device)
            xb = xtr.index_select(0, idx)
            yb = ytr.index_select(0, idx)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = ce(logits, yb)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred_tr = model(xtr).argmax(dim=1).cpu().numpy()
        train_curve.append(float(macro_f1_score(y_train, pred_tr)))

    with torch.no_grad():
        pred_te = model(xte).argmax(dim=1).cpu().numpy()
    test_f1 = float(macro_f1_score(y_test, pred_te))
    test_acc = float(np.mean(pred_te == y_test))
    per_class = {}
    for c in range(10):
        y_true_c = (y_test == c).astype(np.int64)
        y_pred_c = (pred_te == c).astype(np.int64)
        tp = int(np.sum((y_true_c == 1) & (y_pred_c == 1)))
        fp = int(np.sum((y_true_c == 0) & (y_pred_c == 1)))
        fn = int(np.sum((y_true_c == 1) & (y_pred_c == 0)))
        denom = 2 * tp + fp + fn
        per_class[str(c)] = 0.0 if denom == 0 else float(2 * tp / denom)

    return {
        "train_curve": train_curve,
        "test_f1": test_f1,
        "test_accuracy": test_acc,
        "per_class_f1": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--ga-summary", type=Path, default=Path("results/ga_run_summary_seed0.json"))
    parser.add_argument("--bo-summary", type=Path, default=Path("results/bo_run_summary_seed0.json"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    choice = json.loads(args.choice_path.read_text(encoding="utf-8"))
    lr = float(choice["lr"])
    preprocessing = choice["preprocessing"]
    train_x_all, train_y_all, test_x, test_y = load_arrays(args.data_dir)
    train_idx, val_idx, _, _ = load_or_create_split_indices(train_y_all, args.results_dir, seed=0)

    x_merge = np.concatenate([train_x_all[train_idx], train_x_all[val_idx]], axis=0)
    y_merge = np.concatenate([train_y_all[train_idx], train_y_all[val_idx]], axis=0)
    x_merge = preprocess_images(x_merge, preprocessing)
    test_x = preprocess_images(test_x, preprocessing)

    ga_sum = json.loads(args.ga_summary.read_text(encoding="utf-8"))
    bo_sum = json.loads(args.bo_summary.read_text(encoding="utf-8"))

    for method, summary in [("ga", ga_sum["best_last"]), ("bo", bo_sum["best"])]:
        out = train_fixed_epochs(
            x_merge,
            y_merge,
            test_x,
            test_y,
            activation=summary["activation"],
            batch_size=int(summary["B"]),
            lr=lr,
            epochs=int(summary["best_epoch"]),
            seed=0,
            device=args.device,
        )
        payload = {
            "method": method,
            "B": int(summary["B"]),
            "activation": summary["activation"],
            "epochs": int(summary["best_epoch"]),
            "lr": lr,
            "preprocessing": preprocessing,
            "train_f1_curve": out["train_curve"],
            "test_f1": out["test_f1"],
            "test_accuracy": out["test_accuracy"],
            "per_class_f1": out["per_class_f1"],
        }
        (args.results_dir / f"{method}_final.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        fig, ax = plt.subplots(figsize=(6, 4))
        xs = np.arange(1, len(out["train_curve"]) + 1)
        ax.plot(xs, out["train_curve"], lw=2)
        ax.set_xlabel("epoch")
        ax.set_ylabel("train macro-F1")
        ax.set_title(f"{method.upper()} Final Train Curve")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.figures_dir / f"{method}_final_train_f1.png", dpi=200)
        plt.close(fig)
    print("Wrote ga_final.json, bo_final.json and final-train figures.")


if __name__ == "__main__":
    main()

