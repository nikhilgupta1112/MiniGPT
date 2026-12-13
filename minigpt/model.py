"""MiniGPT: a decoder-only transformer language model in pure NumPy."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .activations import softmax
from .embedding import Embedding
from .layernorm import LayerNorm
from .linear import Linear
from .module import Module
from .transformer import TransformerBlock


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 64   # maximum context length
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 2
    seed: int = 0


class GPT(Module):
    def __init__(self, config: GPTConfig):
        self.config = config
        rng = np.random.default_rng(config.seed)
        self.tok_emb = Embedding(config.vocab_size, config.n_embd, rng=rng)
        self.pos_emb = Embedding(config.block_size, config.n_embd, rng=rng)
        self.blocks = [
            TransformerBlock(config.n_embd, config.n_head, config.n_layer, rng=rng)
            for _ in range(config.n_layer)
        ]
        self.ln_f = LayerNorm(config.n_embd)
        self.head = Linear(config.n_embd, config.vocab_size, bias=False, rng=rng, init_std=0.02)

    def forward(self, idx: np.ndarray) -> np.ndarray:
        """idx: (B, T) integer token ids -> logits (B, T, vocab_size)."""
        _, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.config.block_size}")
        x = self.tok_emb(idx) + self.pos_emb(np.arange(T))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    def backward(self, grad_logits: np.ndarray) -> None:
        grad = self.ln_f.backward(self.head.backward(grad_logits))
        for block in reversed(self.blocks):
            grad = block.backward(grad)
        self.tok_emb.backward(grad)
        self.pos_emb.backward(grad.sum(axis=0))  # positions are shared across the batch

    def generate(self, idx: np.ndarray, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
        """Autoregressively sample ``max_new_tokens`` tokens after ``idx`` (B, T)."""
        rng = rng or np.random.default_rng()
        idx = np.array(idx, dtype=np.int64)
        for _ in range(max_new_tokens):
            context = idx[:, -self.config.block_size:]
            logits = self.forward(context)[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                kth = np.sort(logits, axis=-1)[:, -top_k][:, None]
                logits = np.where(logits < kth, -np.inf, logits)
            probs = softmax(logits)
            next_ids = np.array([rng.choice(len(p), p=p) for p in probs])
            idx = np.concatenate([idx, next_ids[:, None]], axis=1)
        return idx

    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        path = Path(path)
        np.savez(path, __config__=json.dumps(asdict(self.config)), **self.state_dict())

    @classmethod
    def load(cls, path: str | Path) -> "GPT":
        data = np.load(path, allow_pickle=False)
        config = GPTConfig(**json.loads(str(data["__config__"])))
        model = cls(config)
        model.load_state_dict({k: data[k] for k in data.files if k != "__config__"})
        return model
