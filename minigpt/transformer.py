"""A pre-norm transformer block (the GPT-2 layout)."""
from __future__ import annotations

import numpy as np

from .activations import GELU
from .attention import CausalSelfAttention
from .layernorm import LayerNorm
from .linear import Linear
from .module import Module
from .network import Sequential


class TransformerBlock(Module):
    """x = x + Attention(LN(x));  x = x + MLP(LN(x))"""

    def __init__(self, n_embd: int, n_head: int, n_layer: int = 1,
                 rng: np.random.Generator | None = None):
        # GPT-2 trick: shrink the init of layers that write into the residual
        # stream so its variance does not grow with depth.
        resid_std = 0.02 / np.sqrt(2 * n_layer)
        self.ln1 = LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, rng=rng, proj_init_std=resid_std)
        self.ln2 = LayerNorm(n_embd)
        self.mlp = Sequential(
            Linear(n_embd, 4 * n_embd, rng=rng, init_std=0.02),
            GELU(),
            Linear(4 * n_embd, n_embd, rng=rng, init_std=resid_std),
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        # A residual connection passes the gradient straight through *and*
        # through the branch, so the two contributions are summed.
        grad = grad_output + self.ln2.backward(self.mlp.backward(grad_output))
        grad = grad + self.ln1.backward(self.attn.backward(grad))
        return grad
