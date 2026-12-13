"""Step 2: a multi-layer network (Linear -> ReLU -> Linear) learns a
non-linear mapping from 3 inputs to 8 outputs.

Run:  python examples/02_mlp_regression.py
"""
import numpy as np

from minigpt import AdamW, Linear, MSELoss, ReLU, Sequential

rng = np.random.default_rng(0)
x = rng.uniform(-2, 2, size=(256, 3))
y = np.concatenate([np.sin(x), x**2, x[:, :1] * x[:, 1:2], np.abs(x[:, 2:])], axis=1)  # 8 targets

network = Sequential(
    Linear(3, 64, rng=rng),
    ReLU(),
    Linear(64, 64, rng=rng),
    ReLU(),
    Linear(64, 8, rng=rng),
)
print(network, f"\nparameters: {network.num_parameters():,}\n")

opt = AdamW(network.parameters(), lr=3e-3)
loss_fn = MSELoss()

for epoch in range(1, 1001):
    opt.zero_grad()
    loss = loss_fn(network(x), y)
    network.backward(loss_fn.backward())
    opt.step()
    if epoch % 100 == 0:
        print(f"epoch {epoch:4d}  loss {loss:.5f}")
