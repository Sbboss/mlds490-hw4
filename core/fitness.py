"""Shared fitness wrapper with memoization hooks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.train import TrainResult, train_with_early_stopping


@dataclass
class FitnessStats:
    n_calls: int = 0
    n_evaluations: int = 0
    n_cache_hits: int = 0


class FitnessCache:
    def __init__(self, include_seed_in_key: bool = True):
        self.include_seed_in_key = include_seed_in_key
        self._store: dict[tuple, TrainResult] = {}
        self.stats = FitnessStats()

    def _key(self, batch_size: int, activation: str, seed: int) -> tuple:
        if self.include_seed_in_key:
            return (int(batch_size), str(activation), int(seed))
        return (int(batch_size), str(activation))

    def evaluate(
        self,
        *,
        train_x: np.ndarray,
        train_y: np.ndarray,
        val_x: np.ndarray,
        val_y: np.ndarray,
        batch_size: int,
        activation: str,
        seed: int,
        lr: float,
        device: str,
        min_epochs: int,
        patience: int,
        min_delta: float,
        max_epochs: int,
        use_cache: bool = True,
    ) -> TrainResult:
        self.stats.n_calls += 1
        key = self._key(batch_size, activation, seed)
        if use_cache and key in self._store:
            self.stats.n_cache_hits += 1
            return self._store[key]

        result = train_with_early_stopping(
            train_x=train_x,
            train_y=train_y,
            val_x=val_x,
            val_y=val_y,
            activation=activation,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            device=device,
            min_epochs=min_epochs,
            patience=patience,
            min_delta=min_delta,
            max_epochs=max_epochs,
        )
        self.stats.n_evaluations += 1
        if use_cache:
            self._store[key] = result
        return result

