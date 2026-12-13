"""Base classes shared by every layer.

Every layer follows the same tiny contract:

* ``forward(x)``  computes the output and caches whatever backward needs.
* ``backward(grad_output)`` receives dLoss/dOutput, *accumulates* gradients
  into its parameters and returns dLoss/dInput for the previous layer.

Parameters are wrapped in :class:`Parameter` so optimizers can update any
model generically, no matter how deeply layers are nested.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np


class Parameter:
    """A trainable tensor together with its gradient."""

    def __init__(self, data: np.ndarray):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def zero_grad(self) -> None:
        self.grad.fill(0.0)

    def __repr__(self) -> str:
        return f"Parameter(shape={self.data.shape})"


class Module:
    """Base class for layers and models.

    Sub-modules and parameters are discovered automatically from attributes
    (including lists/tuples of modules), similar to ``torch.nn.Module``.
    """

    training: bool = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    # ------------------------------------------------------------------ #
    # Parameter discovery
    # ------------------------------------------------------------------ #
    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Parameter]]:
        for name, value in vars(self).items():
            full = f"{prefix}{name}"
            if isinstance(value, Parameter):
                yield full, value
            elif isinstance(value, Module):
                yield from value.named_parameters(prefix=f"{full}.")
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, Module):
                        yield from item.named_parameters(prefix=f"{full}.{i}.")
                    elif isinstance(item, Parameter):
                        yield f"{full}.{i}", item

    def parameters(self) -> list[Parameter]:
        return [p for _, p in self.named_parameters()]

    def num_parameters(self) -> int:
        return sum(p.data.size for p in self.parameters())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def state_dict(self) -> dict[str, np.ndarray]:
        return {name: p.data.copy() for name, p in self.named_parameters()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        params = dict(self.named_parameters())
        missing = set(params) - set(state)
        if missing:
            raise KeyError(f"Missing parameters in state dict: {sorted(missing)}")
        for name, p in params.items():
            if state[name].shape != p.data.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: {state[name].shape} vs {p.data.shape}"
                )
            p.data[...] = state[name]
