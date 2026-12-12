"""Metrics used by both optimizers and tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MacroF1Details:
    value: float
    per_class_f1: list[float]
    included_classes: list[int]
    excluded_absent_both: list[int]


def macro_f1_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
    return_details: bool = False,
) -> float | MacroF1Details:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    per_class = []
    included = []
    excluded = []

    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))

        if tp == 0 and fp == 0 and fn == 0:
            excluded.append(c)
            continue

        denom = 2 * tp + fp + fn
        f1 = 0.0 if denom == 0 else (2.0 * tp / denom)
        per_class.append(float(f1))
        included.append(c)

    value = float(np.mean(per_class)) if per_class else 0.0
    if return_details:
        return MacroF1Details(
            value=value,
            per_class_f1=per_class,
            included_classes=included,
            excluded_absent_both=excluded,
        )
    return value

