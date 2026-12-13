"""Layer normalization over the last axis."""
from __future__ import annotations

import numpy as np

from .module import Module, Parameter


class LayerNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        self.gamma = Parameter(np.ones(dim))
        self.beta = Parameter(np.zeros(dim))
        self.eps = eps

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.x_hat = (x - mean) * self.inv_std
        return self.gamma.data * self.x_hat + self.beta.data

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        dim = grad_output.shape[-1]
        g2 = grad_output.reshape(-1, dim)
        self.gamma.grad += (g2 * self.x_hat.reshape(-1, dim)).sum(axis=0)
        self.beta.grad += g2.sum(axis=0)

        dx_hat = grad_output * self.gamma.data
        # Derivative of (x - mean) / std w.r.t. x, written in vectorized form.
        return self.inv_std * (
            dx_hat
            - dx_hat.mean(axis=-1, keepdims=True)
            - self.x_hat * (dx_hat * self.x_hat).mean(axis=-1, keepdims=True)
        )
