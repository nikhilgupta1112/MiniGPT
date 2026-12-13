"""Generic container that chains layers together."""
from __future__ import annotations

import numpy as np

from .module import Module


class Sequential(Module):
    """Runs layers in order on forward, and in reverse order on backward.

    >>> net = Sequential(Linear(3, 16), ReLU(), Linear(16, 8))
    """

    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer(x)
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad_output = layer.backward(grad_output)
        return grad_output

    def __repr__(self) -> str:
        inner = ",\n  ".join(repr(layer) if type(layer).__repr__ is not object.__repr__
                            else type(layer).__name__ for layer in self.layers)
        return f"Sequential(\n  {inner}\n)"
