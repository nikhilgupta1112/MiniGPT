"""Step 1: a single neuron learns a linear function  y = 3*x1 - 2*x2 + 1.

Run:  python examples/01_single_neuron.py
"""
import numpy as np

from minigpt import SGD, MSELoss, Neuron

rng = np.random.default_rng(0)
x = rng.standard_normal((100, 2))
y = 3 * x[:, 0] - 2 * x[:, 1] + 1

neuron = Neuron(2, rng=rng)
opt = SGD(neuron.parameters(), lr=0.1)
loss_fn = MSELoss()

for epoch in range(100):
    opt.zero_grad()
    loss = loss_fn(neuron(x), y)
    neuron.backward(loss_fn.backward())
    opt.step()
    if epoch % 20 == 0 or epoch == 99:
        print(f"epoch {epoch:3d}  loss {loss:.6f}")

print(f"\nlearned weights {neuron.weights.data.round(3)}  bias {neuron.bias.data:.3f}")
print("true    weights [ 3. -2.]  bias 1.000")
