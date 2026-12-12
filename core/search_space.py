"""Search-space encoders/decoders."""

from __future__ import annotations

import math


ACT_INDEX_TO_NAME = {0: "relu", 1: "sigmoid", 2: "tanh"}
ACT_NAME_TO_INDEX = {v: k for k, v in ACT_INDEX_TO_NAME.items()}


def log2b_to_batch_size(log2b: float) -> int:
    b = int(round(2 ** float(log2b)))
    return int(min(1024, max(16, b)))


def act_idx_to_name(act_idx: float) -> str:
    idx = int(math.floor(float(act_idx)))
    idx = min(2, max(0, idx))
    return ACT_INDEX_TO_NAME[idx]


def bitstring_to_config(bits: list[int]) -> tuple[int, str]:
    if len(bits) != 12:
        raise ValueError("Expected 12 bits")
    x = 0
    for b in bits[:10]:
        x = (x << 1) | int(b)
    log2b = 4.0 + 6.0 * x / 1023.0
    batch_size = log2b_to_batch_size(log2b)

    act_code = (int(bits[10]) << 1) | int(bits[11])
    if act_code == 0:
        act = "relu"
    elif act_code == 1:
        act = "sigmoid"
    elif act_code == 2:
        act = "tanh"
    else:
        raise ValueError("Invalid activation code 3")
    return batch_size, act

