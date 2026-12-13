"""Multi-head causal self-attention -- the heart of a GPT."""
from __future__ import annotations

import numpy as np

from .activations import softmax
from .linear import Linear
from .module import Module


class CausalSelfAttention(Module):
    """Each position attends to itself and earlier positions only.

    Shapes: B = batch, T = sequence length, C = embedding dim,
    H = number of heads, D = C / H = head dim.
    """

    def __init__(self, n_embd: int, n_head: int, rng: np.random.Generator | None = None,
                 proj_init_std: float = 0.02):
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = Linear(n_embd, 3 * n_embd, rng=rng, init_std=0.02)
        self.proj = Linear(n_embd, n_embd, rng=rng, init_std=proj_init_std)

    def _split_heads(self, t: np.ndarray) -> np.ndarray:  # (B,T,C) -> (B,H,T,D)
        B, T, _ = t.shape
        return t.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

    def _merge_heads(self, t: np.ndarray) -> np.ndarray:  # (B,H,T,D) -> (B,T,C)
        B, _, T, _ = t.shape
        return t.transpose(0, 2, 1, 3).reshape(B, T, self.n_embd)

    def forward(self, x: np.ndarray) -> np.ndarray:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = (self._split_heads(t) for t in np.split(qkv, 3, axis=-1))

        self.scale = 1.0 / np.sqrt(self.head_dim)
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale          # (B,H,T,T)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)              # future positions
        scores = np.where(mask, -np.inf, scores)
        att = softmax(scores, axis=-1)

        out = att @ v                                                  # (B,H,T,D)
        self.cache = (q, k, v, att)
        return self.proj(self._merge_heads(out))

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        q, k, v, att = self.cache
        d_out = self._split_heads(self.proj.backward(grad_output))     # (B,H,T,D)

        d_att = d_out @ v.transpose(0, 1, 3, 2)                        # (B,H,T,T)
        d_v = att.transpose(0, 1, 3, 2) @ d_out
        # Softmax backward; masked entries have att == 0 so their grad is 0.
        d_scores = att * (d_att - (d_att * att).sum(axis=-1, keepdims=True))
        d_scores *= self.scale
        d_q = d_scores @ k
        d_k = d_scores.transpose(0, 1, 3, 2) @ q

        d_qkv = np.concatenate(
            [self._merge_heads(d_q), self._merge_heads(d_k), self._merge_heads(d_v)], axis=-1
        )
        return self.qkv.backward(d_qkv)
