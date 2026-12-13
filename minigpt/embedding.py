"""Lookup-table embedding: integer token ids -> dense vectors."""
from __future__ import annotations

import numpy as np

from .module import Module, Parameter


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int,
                 rng: np.random.Generator | None = None, init_std: float = 0.02):
        rng = rng or np.random.default_rng()
        self.weight = Parameter(rng.standard_normal((num_embeddings, embedding_dim)) * init_std)

    def forward(self, ids: np.ndarray) -> np.ndarray:
        self.ids = np.asarray(ids)
        return self.weight.data[self.ids]

    def backward(self, grad_output: np.ndarray) -> None:
        # np.add.at handles repeated ids correctly (plain fancy-index += does not)
        # and works for ids of any shape, e.g. (batch, seq_len).
        np.add.at(self.weight.grad, self.ids, grad_output)
        return None  # integer ids have no gradient
