"""Training and convergence logic for shared fitness."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from core.metrics import macro_f1_score
from core.model import create_model


@dataclass
class TrainResult:
    best_f1: float
    best_epoch: int
    epochs_run: int
    converged: bool
    suspicious_plateau: bool
    val_curve: list[float]
    train_curve: list[float]
    seconds: float
    diverged: bool
    steps_per_epoch: int


@dataclass
class ConvergenceResult:
    stop_epoch: int
    best_epoch: int
    best_value: float
    converged: bool


def convergence_scan(
    values: list[float],
    min_epochs: int,
    patience: int,
    min_delta: float,
    max_epochs: int,
) -> ConvergenceResult:
    best = -float("inf")
    best_epoch = 0
    no_improve = 0

    for epoch, value in enumerate(values[:max_epochs], start=1):
        if value >= best + min_delta:
            best = value
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= min_epochs and no_improve >= patience:
            return ConvergenceResult(
                stop_epoch=epoch,
                best_epoch=best_epoch,
                best_value=float(best),
                converged=True,
            )

    stop_epoch = min(len(values), max_epochs)
    return ConvergenceResult(
        stop_epoch=stop_epoch,
        best_epoch=best_epoch,
        best_value=float(best if best != -float("inf") else 0.0),
        converged=False,
    )


def _epoch_indices(n_samples: int, batch_size: int, generator: torch.Generator) -> list[torch.Tensor]:
    perm_cpu = torch.randperm(n_samples, generator=generator, device="cpu")
    batches = []
    for start in range(0, n_samples, batch_size):
        batches.append(perm_cpu[start : start + batch_size])
    return batches


def train_with_early_stopping(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    *,
    activation: str,
    batch_size: int,
    lr: float,
    seed: int,
    device: str,
    min_epochs: int,
    patience: int,
    min_delta: float,
    max_epochs: int,
) -> TrainResult:
    start = time.perf_counter()
    model = create_model(activation=activation, seed=seed, device=device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    x_train = torch.tensor(train_x, dtype=torch.float32, device=device)
    y_train = torch.tensor(train_y, dtype=torch.long, device=device)
    x_val = torch.tensor(val_x, dtype=torch.float32, device=device)

    n_samples = x_train.shape[0]
    steps_per_epoch = math.ceil(n_samples / batch_size)
    shuffle_gen = torch.Generator(device="cpu")
    shuffle_gen.manual_seed(seed)

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    converged = False
    diverged = False
    val_curve: list[float] = []
    train_curve: list[float] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        batch_list = _epoch_indices(n_samples, batch_size, shuffle_gen)
        for idx_cpu in batch_list:
            idx = idx_cpu.to(device=device, non_blocking=True)
            xb = x_train.index_select(0, idx)
            yb = y_train.index_select(0, idx)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            optimizer.step()
        if diverged:
            break

        model.eval()
        with torch.no_grad():
            train_pred = model(x_train).argmax(dim=1).detach().cpu().numpy()
            val_pred = model(x_val).argmax(dim=1).detach().cpu().numpy()
        train_f1 = macro_f1_score(train_y, train_pred)
        val_f1 = macro_f1_score(val_y, val_pred)
        train_curve.append(float(train_f1))
        val_curve.append(float(val_f1))

        if val_f1 >= best_f1 + min_delta:
            best_f1 = float(val_f1)
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= min_epochs and no_improve >= patience:
            converged = True
            break

    epochs_run = len(val_curve)
    if diverged:
        best_f1 = 0.0
        best_epoch = 0
        converged = False
    suspicious_plateau = best_f1 < 0.25
    seconds = time.perf_counter() - start

    return TrainResult(
        best_f1=float(best_f1),
        best_epoch=int(best_epoch),
        epochs_run=int(epochs_run),
        converged=bool(converged),
        suspicious_plateau=bool(suspicious_plateau),
        val_curve=val_curve,
        train_curve=train_curve,
        seconds=float(seconds),
        diverged=bool(diverged),
        steps_per_epoch=int(steps_per_epoch),
    )

