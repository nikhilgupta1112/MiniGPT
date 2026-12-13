"""Element-wise non-linearities."""
from __future__ import annotations

import numpy as np

from .module import Module


class ReLU(Module):
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * self.mask


class GELU(Module):
    """Gaussian Error Linear Unit (tanh approximation), as used in GPT-2."""

    _C = np.sqrt(2.0 / np.pi)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        self.tanh = np.tanh(self._C * (x + 0.044715 * x**3))
        return 0.5 * x * (1.0 + self.tanh)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        x, t = self.x, self.tanh
        d_inner = self._C * (1.0 + 3 * 0.044715 * x**2)
        local = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * d_inner
        return grad_output * local


class Softmax(Module):
    """Softmax over the last axis (numerically stable)."""

    def forward(self, logits: np.ndarray) -> np.ndarray:
        self.out = softmax(logits)
        return self.out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        s = self.out
        return s * (grad_output - (grad_output * s).sum(axis=-1, keepdims=True))


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)
