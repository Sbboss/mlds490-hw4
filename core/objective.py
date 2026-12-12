"""Shared deterministic objective used by GA and BO."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.config import FIT_SEED, MAX_EPOCHS, MIN_DELTA, MIN_EPOCHS, PATIENCE
from core.data import load_arrays, load_or_create_split_indices, preprocess_images
from core.determinism import configure_determinism
from core.train import TrainResult, train_with_early_stopping


@dataclass
class ObjectiveRecord:
    B: int
    activation: str
    fitness: float
    best_epoch: int
    epochs_run: int
    converged: bool
    suspicious_plateau: bool
    diverged: bool
    seconds: float
    seed: int
    call_index: int
    tag: str


class SharedObjective:
    """Deterministic objective with cache on (B, activation)."""

    def __init__(
        self,
        *,
        data_dir: Path,
        results_dir: Path,
        preprocessing: str,
        lr: float,
        device: str,
        fit_seed: int = FIT_SEED,
        include_seed_in_cache: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.preprocessing = preprocessing
        self.lr = float(lr)
        self.device = device
        self.fit_seed = int(fit_seed)
        self.include_seed_in_cache = include_seed_in_cache

        train_x_all, train_y_all, _test_x, _test_y = load_arrays(data_dir)
        train_idx, val_idx, _, _ = load_or_create_split_indices(train_y_all, results_dir, seed=0)
        self.train_x = preprocess_images(train_x_all[train_idx], preprocessing)
        self.train_y = train_y_all[train_idx]
        self.val_x = preprocess_images(train_x_all[val_idx], preprocessing)
        self.val_y = train_y_all[val_idx]

        self.cache: dict[tuple, ObjectiveRecord] = {}
        self.records: list[ObjectiveRecord] = []
        self.n_calls = 0
        self.n_evaluations = 0
        self.n_cache_hits = 0

    def _cache_key(self, batch_size: int, activation: str, seed: int) -> tuple:
        if self.include_seed_in_cache:
            return (int(batch_size), str(activation), int(seed))
        return (int(batch_size), str(activation))

    def evaluate(
        self,
        *,
        batch_size: int,
        activation: str,
        seed: int | None = None,
        tag: str = "",
        use_cache: bool = True,
    ) -> ObjectiveRecord:
        if seed is None:
            seed = self.fit_seed
        self.n_calls += 1
        call_index = self.n_calls
        key = self._cache_key(batch_size, activation, seed)
        if use_cache and key in self.cache:
            self.n_cache_hits += 1
            cached = self.cache[key]
            record = ObjectiveRecord(
                B=cached.B,
                activation=cached.activation,
                fitness=cached.fitness,
                best_epoch=cached.best_epoch,
                epochs_run=cached.epochs_run,
                converged=cached.converged,
                suspicious_plateau=cached.suspicious_plateau,
                diverged=cached.diverged,
                seconds=0.0,
                seed=seed,
                call_index=call_index,
                tag=tag,
            )
            self.records.append(record)
            return record

        configure_determinism(seed=seed, num_threads=1)
        out: TrainResult = train_with_early_stopping(
            train_x=self.train_x,
            train_y=self.train_y,
            val_x=self.val_x,
            val_y=self.val_y,
            activation=activation,
            batch_size=int(batch_size),
            lr=self.lr,
            seed=seed,
            device=self.device,
            min_epochs=MIN_EPOCHS,
            patience=PATIENCE,
            min_delta=MIN_DELTA,
            max_epochs=MAX_EPOCHS,
        )
        rec = ObjectiveRecord(
            B=int(batch_size),
            activation=str(activation),
            fitness=float(out.best_f1),
            best_epoch=int(out.best_epoch),
            epochs_run=int(out.epochs_run),
            converged=bool(out.converged),
            suspicious_plateau=bool(out.suspicious_plateau),
            diverged=bool(out.diverged),
            seconds=float(out.seconds),
            seed=int(seed),
            call_index=call_index,
            tag=tag,
        )
        self.n_evaluations += 1
        if use_cache:
            self.cache[key] = rec
        self.records.append(rec)
        return rec

    def flush_records_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "B",
                    "activation",
                    "fitness",
                    "best_epoch",
                    "epochs_run",
                    "converged",
                    "suspicious_plateau",
                    "diverged",
                    "seconds",
                    "seed",
                    "call_index",
                    "tag",
                ]
            )
            for r in self.records:
                w.writerow(
                    [
                        r.B,
                        r.activation,
                        f"{r.fitness:.8f}",
                        r.best_epoch,
                        r.epochs_run,
                        int(r.converged),
                        int(r.suspicious_plateau),
                        int(r.diverged),
                        f"{r.seconds:.6f}",
                        r.seed,
                        r.call_index,
                        r.tag,
                    ]
                )

