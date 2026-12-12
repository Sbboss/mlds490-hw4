"""Data loading, split handling, and preprocessing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


def load_arrays(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_x = np.load(data_dir / "train_X.npy")
    train_y = np.load(data_dir / "train_y.npy")
    test_x = np.load(data_dir / "test_X.npy")
    test_y = np.load(data_dir / "test_y.npy")
    return train_x, train_y, test_x, test_y


def split_hash(indices: np.ndarray) -> str:
    arr = np.asarray(indices, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def load_or_create_split_indices(
    train_y: np.ndarray,
    results_dir: Path,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    split_path = results_dir / "split_indices.json"
    if split_path.exists():
        payload = json.loads(split_path.read_text(encoding="utf-8"))
        train_idx = np.asarray(payload["train_indices"], dtype=np.int64)
        val_idx = np.asarray(payload["val_indices"], dtype=np.int64)
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train_idx, val_idx = next(sss.split(np.zeros_like(train_y), train_y))
        split_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "train_indices": train_idx.tolist(),
                    "val_indices": val_idx.tolist(),
                }
            ),
            encoding="utf-8",
        )
    return train_idx, val_idx, split_hash(train_idx), split_hash(val_idx)


def preprocess_images(x: np.ndarray, mode: str) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    if mode == "raw":
        return x
    if mode == "inverted":
        return (1.0 - x).astype(np.float32, copy=False)
    raise ValueError(f"Unknown preprocessing mode: {mode}")

