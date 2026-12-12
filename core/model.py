"""Model definition and deterministic construction."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from core.config import HIDDEN_DIM, INPUT_DIM, NUM_CLASSES


def _activation_module(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unknown activation: {name}")


class MLP(nn.Module):
    def __init__(self, activation: str):
        super().__init__()
        self.fc1 = nn.Linear(INPUT_DIM, HIDDEN_DIM)
        self.activation = _activation_module(activation)
        self.fc2 = nn.Linear(HIDDEN_DIM, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.shape[0], -1)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x


def create_model(activation: str, seed: int, device: str) -> nn.Module:
    # Deterministic init happens on CPU, then the full model is moved to GPU.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = MLP(activation)
    return model.to(device)


def numpy_forward_pass(x: np.ndarray, state_dict: dict[str, torch.Tensor], activation: str) -> np.ndarray:
    x = x.reshape(x.shape[0], -1)
    w1 = state_dict["fc1.weight"].detach().cpu().numpy()
    b1 = state_dict["fc1.bias"].detach().cpu().numpy()
    w2 = state_dict["fc2.weight"].detach().cpu().numpy()
    b2 = state_dict["fc2.bias"].detach().cpu().numpy()

    h = x @ w1.T + b1
    if activation == "relu":
        h = np.maximum(h, 0.0)
    elif activation == "sigmoid":
        h = 1.0 / (1.0 + np.exp(-h))
    elif activation == "tanh":
        h = np.tanh(h)
    else:
        raise ValueError(f"Unknown activation: {activation}")
    return h @ w2.T + b2

