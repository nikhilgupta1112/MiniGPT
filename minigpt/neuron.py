"""A single artificial neuron: ``y = w . x + b``.

This is the smallest building block of the project and is kept mostly as a
teaching aid -- :class:`minigpt.linear.Linear` is simply many of these
neurons evaluated in parallel with one matrix multiplication.
"""
from __future__ import annotations

import numpy as np

from .module import Module, Parameter


class Neuron(Module):
    def __init__(self, n_inputs: int, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        self.weights = Parameter(rng.standard_normal(n_inputs) / np.sqrt(n_inputs))
        self.bias = Parameter(np.zeros(()))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (n_inputs,) or (batch, n_inputs) -> scalar or (batch,)."""
        self.x = np.asarray(x, dtype=np.float64)
        return self.x @ self.weights.data + self.bias.data

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad_output = np.asarray(grad_output, dtype=np.float64)
        x2 = self.x.reshape(-1, self.x.shape[-1])
        g2 = grad_output.reshape(-1)
        self.weights.grad += g2 @ x2
        self.bias.grad += g2.sum()
        return np.multiply.outer(grad_output, self.weights.data)
