#!/usr/bin/env python3
"""Build digits-only Assignment4 arrays from HW3 federated files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _flatten_train(train_obj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    images = []
    labels = []
    for client in train_obj:
        images.extend(client["images"])
        labels.extend(client["labels"])
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def _flatten_test(test_obj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    payload = test_obj[0]
    return (
        np.asarray(payload["images"], dtype=np.float32),
        np.asarray(payload["labels"], dtype=np.int64),
    )


def make_digit_samples_figure(train_x: np.ndarray, train_y: np.ndarray, out_path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(10, 5, figsize=(8, 12))
    for cls in range(10):
        idx = np.flatnonzero(train_y == cls)
        picks = rng.choice(idx, size=5, replace=len(idx) < 5)
        for j, pick in enumerate(picks):
            ax = axes[cls, j]
            ax.imshow(train_x[pick], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(str(cls), rotation=0, labelpad=12, va="center")
    fig.suptitle("Digit Samples: 5 Random Images Per Class", y=0.995)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("Assignment3-data"))
    parser.add_argument("--output-dir", type=Path, default=Path("Assignment4-data"))
    parser.add_argument("--figure-path", type=Path, default=Path("figures/digit_samples.png"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train_obj = np.load(args.input_dir / "train_data.npy", allow_pickle=True)
    test_obj = np.load(args.input_dir / "test_data.npy", allow_pickle=True)
    train_x, train_y = _flatten_train(train_obj)
    test_x, test_y = _flatten_test(test_obj)

    train_mask = (train_y >= 0) & (train_y <= 9)
    test_mask = (test_y >= 0) & (test_y <= 9)
    train_x = train_x[train_mask]
    train_y = train_y[train_mask]
    test_x = test_x[test_mask]
    test_y = test_y[test_mask]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "train_X.npy", train_x.astype(np.float32))
    np.save(args.output_dir / "train_y.npy", train_y.astype(np.int64))
    np.save(args.output_dir / "test_X.npy", test_x.astype(np.float32))
    np.save(args.output_dir / "test_y.npy", test_y.astype(np.int64))

    make_digit_samples_figure(train_x, train_y, args.figure_path, seed=args.seed)

    print("Wrote Assignment4-data arrays and digit_samples figure.")
    for name, labels in [("train", train_y), ("test", test_y)]:
        counts = np.bincount(labels, minlength=10)
        print(f"{name} n={len(labels)} counts={counts.tolist()}")


if __name__ == "__main__":
    main()

