"""Fully connected (dense) layer: ``y = x W^T + b``."""
from __future__ import annotations

import numpy as np

from .module import Module, Parameter


class Linear(Module):
    """A layer of ``out_features`` neurons, each seeing ``in_features`` inputs.

    Works on inputs of any rank: ``(..., in_features) -> (..., out_features)``,
    so the same layer serves both an MLP on ``(batch, features)`` and a
    transformer on ``(batch, seq_len, features)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rng: np.random.Generator | None = None,
        init_std: float | None = None,
    ):
        rng = rng or np.random.default_rng()
        # He/Kaiming-style scaling keeps activations from exploding or
        # vanishing as networks get deeper (plain randn does not).
        std = init_std if init_std is not None else np.sqrt(2.0 / in_features)
        self.weight = Parameter(rng.standard_normal((out_features, in_features)) * std)
        self.bias = Parameter(np.zeros(out_features)) if bias else None
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        out = x @ self.weight.data.T
        if self.bias is not None:
            out = out + self.bias.data
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        x2 = self.x.reshape(-1, self.in_features)
        g2 = grad_output.reshape(-1, self.out_features)
        self.weight.grad += g2.T @ x2
        if self.bias is not None:
            self.bias.grad += g2.sum(axis=0)
        return grad_output @ self.weight.data

    def __repr__(self) -> str:
        return f"Linear({self.in_features} -> {self.out_features})"
