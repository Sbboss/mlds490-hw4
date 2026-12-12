#!/usr/bin/env python3
"""Evaluate test F1 for all GA/BO repeat-selected configurations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from core.data import load_arrays, load_or_create_split_indices, preprocess_images
from core.determinism import configure_determinism
from core.metrics import macro_f1_score
from core.model import create_model


def train_eval(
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
) -> float:
    configure_determinism(seed=seed, num_threads=1)
    model = create_model(activation=activation, seed=seed, device=device)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    ce = torch.nn.CrossEntropyLoss()

    xtr = torch.tensor(x_train, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_train, dtype=torch.long, device=device)
    xte = torch.tensor(x_test, dtype=torch.float32, device=device)

    n = xtr.shape[0]
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    for _ in range(epochs):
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
        pred = model(xte).argmax(dim=1).cpu().numpy()
    return float(macro_f1_score(y_test, pred))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--choice-path", type=Path, default=Path("results/lr_preproc_choice.json"))
    parser.add_argument("--ga-seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--bo-states", type=str, default="0,1,2,3,4,5,6,7,8,9")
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

    rows = []
    for seed in [int(x) for x in args.ga_seeds.split(",") if x.strip()]:
        p = args.results_dir / f"ga_run_summary_rep_seed{seed}.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        cfg = s["best_last"]
        test_f1 = train_eval(
            x_merge,
            y_merge,
            test_x,
            test_y,
            activation=cfg["activation"],
            batch_size=int(cfg["B"]),
            lr=lr,
            epochs=int(cfg["best_epoch"]),
            seed=0,
            device=args.device,
        )
        rows.append(
            {
                "method": "ga",
                "repeat_id": seed,
                "B": int(cfg["B"]),
                "activation": cfg["activation"],
                "val_f1": float(cfg["fitness"]),
                "test_f1": test_f1,
            }
        )

    for state in [int(x) for x in args.bo_states.split(",") if x.strip()]:
        p = args.results_dir / f"bo_run_summary_rs{state}.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        cfg = s["best"]
        test_f1 = train_eval(
            x_merge,
            y_merge,
            test_x,
            test_y,
            activation=cfg["activation"],
            batch_size=int(cfg["B"]),
            lr=lr,
            epochs=int(cfg["best_epoch"]),
            seed=0,
            device=args.device,
        )
        rows.append(
            {
                "method": "bo",
                "repeat_id": state,
                "B": int(cfg["B"]),
                "activation": cfg["activation"],
                "val_f1": float(cfg["fitness"]),
                "test_f1": test_f1,
            }
        )

    out_csv = args.results_dir / "repeat_test_eval.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "repeat_id", "B", "activation", "val_f1", "test_f1"])
        for r in rows:
            w.writerow([r["method"], r["repeat_id"], r["B"], r["activation"], f"{r['val_f1']:.8f}", f"{r['test_f1']:.8f}"])
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()

