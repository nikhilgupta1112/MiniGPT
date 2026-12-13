"""Numerical gradient checks for every hand-written backward pass.

For each layer we compare the analytic gradient from ``backward`` against a
central finite-difference estimate. If these pass, back-propagation is right.
"""
import numpy as np
import pytest

from minigpt import (
    GELU, GPT, CausalSelfAttention, CrossEntropyLoss, Embedding, GPTConfig, LayerNorm,
    Linear, MSELoss, Neuron, ReLU, Sequential, Softmax, TransformerBlock,
)

EPS = 1e-6
TOL = 1e-6


def rel_error(a, b):
    """Norm-based relative error; robust to entries that are (near) zero."""
    return np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(a) + np.linalg.norm(b))


def numerical_grad(f, x):
    """d f() / d x by central differences, perturbing ``x`` in place."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + EPS
        plus = f()
        x[i] = old - EPS
        minus = f()
        x[i] = old
        grad[i] = (plus - minus) / (2 * EPS)
    return grad


def check_layer(layer, x, rng):
    """Use loss = sum(out * R) for a random R so dLoss/dOut = R."""
    out = layer.forward(x)
    R = rng.standard_normal(out.shape)
    layer.zero_grad()
    dx = layer.backward(R)

    loss = lambda: float((layer.forward(x) * R).sum())
    assert rel_error(dx, numerical_grad(loss, x)) < TOL, "input gradient mismatch"
    for name, p in layer.named_parameters():
        assert rel_error(p.grad, numerical_grad(loss, p.data)) < TOL, f"{name} mismatch"


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_neuron(rng):
    check_layer(Neuron(4, rng=rng), rng.standard_normal((3, 4)), rng)


@pytest.mark.parametrize("shape", [(5, 4), (2, 3, 4)])
def test_linear(rng, shape):
    check_layer(Linear(4, 6, rng=rng), rng.standard_normal(shape), rng)


@pytest.mark.parametrize("cls", [ReLU, GELU, Softmax])
def test_activations(rng, cls):
    x = rng.standard_normal((3, 5))
    x[np.abs(x) < 1e-3] = 0.5  # keep ReLU away from its kink
    check_layer(cls(), x, rng)


def test_layernorm(rng):
    ln = LayerNorm(6)
    ln.gamma.data = rng.standard_normal(6)
    ln.beta.data = rng.standard_normal(6)
    check_layer(ln, rng.standard_normal((2, 3, 6)), rng)


def test_sequential(rng):
    net = Sequential(Linear(3, 8, rng=rng), GELU(), Linear(8, 2, rng=rng))
    check_layer(net, rng.standard_normal((4, 3)), rng)


def test_attention(rng):
    attn = CausalSelfAttention(n_embd=8, n_head=2, rng=rng, proj_init_std=0.5)
    attn.qkv.weight.data *= 20  # larger weights -> non-trivial attention patterns
    check_layer(attn, rng.standard_normal((2, 5, 8)), rng)


def test_attention_is_causal(rng):
    attn = CausalSelfAttention(n_embd=8, n_head=2, rng=rng)
    x = rng.standard_normal((1, 6, 8))
    y1 = attn.forward(x.copy())
    x[:, 4:] += 10.0  # changing the future...
    y2 = attn.forward(x)
    np.testing.assert_allclose(y1[:, :4], y2[:, :4])  # ...must not affect the past


def test_transformer_block(rng):
    block = TransformerBlock(n_embd=8, n_head=2, rng=rng)
    check_layer(block, rng.standard_normal((2, 4, 8)), rng)


def test_embedding(rng):
    emb = Embedding(5, 3, rng=rng)
    ids = np.array([[0, 2, 2], [4, 0, 1]])  # repeated ids must accumulate
    R = rng.standard_normal((2, 3, 3))
    emb.zero_grad()
    emb.forward(ids)
    emb.backward(R)
    loss = lambda: float((emb.forward(ids) * R).sum())
    assert rel_error(emb.weight.grad, numerical_grad(loss, emb.weight.data)) < TOL


def test_mse_loss(rng):
    pred, target = rng.standard_normal((4, 3)), rng.standard_normal((4, 3))
    mse = MSELoss()
    mse.forward(pred, target)
    num = numerical_grad(lambda: mse.forward(pred, target), pred)
    mse.forward(pred, target)
    assert rel_error(mse.backward(), num) < TOL


def test_cross_entropy_loss(rng):
    logits, targets = rng.standard_normal((2, 3, 7)), rng.integers(0, 7, size=(2, 3))
    ce = CrossEntropyLoss()
    num = numerical_grad(lambda: ce.forward(logits, targets), logits)
    ce.forward(logits, targets)
    assert rel_error(ce.backward(), num) < TOL


def test_full_gpt(rng):
    model = GPT(GPTConfig(vocab_size=7, block_size=6, n_embd=8, n_head=2, n_layer=2, seed=1))
    idx = rng.integers(0, 7, size=(2, 5))
    targets = rng.integers(0, 7, size=(2, 5))
    ce = CrossEntropyLoss()

    model.zero_grad()
    ce.forward(model.forward(idx), targets)
    model.backward(ce.backward())

    loss = lambda: ce.forward(model.forward(idx), targets)
    for name, p in model.named_parameters():
        assert rel_error(p.grad, numerical_grad(loss, p.data)) < TOL, f"{name} mismatch"
