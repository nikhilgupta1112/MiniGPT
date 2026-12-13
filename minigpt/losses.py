"""Loss functions.

Convention: ``forward`` returns the *mean* loss and ``backward`` returns the
gradient of that mean with respect to the loss input. Layers therefore never
need to divide by the batch size themselves.
"""
from __future__ import annotations

import numpy as np

from .activations import softmax


class MSELoss:
    def forward(self, prediction: np.ndarray, target: np.ndarray) -> float:
        self.diff = prediction - np.asarray(target, dtype=np.float64)
        return float(np.mean(self.diff**2))

    __call__ = forward

    def backward(self) -> np.ndarray:
        return 2.0 * self.diff / self.diff.size


class CrossEntropyLoss:
    """Softmax + negative log-likelihood, fused for numerical stability.

    Takes raw *logits* of shape ``(..., num_classes)`` and integer targets of
    shape ``(...)``. The fused gradient is simply ``softmax(logits) - onehot``.
    """

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        num_classes = logits.shape[-1]
        self.logits_shape = logits.shape
        flat = logits.reshape(-1, num_classes)
        self.targets = np.asarray(targets).reshape(-1)
        n = flat.shape[0]

        shifted = flat - flat.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        self.probs = np.exp(log_probs)
        return float(-log_probs[np.arange(n), self.targets].mean())

    __call__ = forward

    def backward(self) -> np.ndarray:
        n = self.probs.shape[0]
        grad = self.probs.copy()
        grad[np.arange(n), self.targets] -= 1.0
        return (grad / n).reshape(self.logits_shape)


__all__ = ["MSELoss", "CrossEntropyLoss", "softmax"]
