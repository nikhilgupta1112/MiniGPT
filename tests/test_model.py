import numpy as np

from minigpt import (
    GPT, AdamW, CharTokenizer, CrossEntropyLoss, GPTConfig, Linear, MSELoss, ReLU, Sequential,
)


def test_mlp_learns_regression():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 3))
    y = np.stack([x.sum(1), x[:, 0] * 2 - x[:, 2]], axis=1)
    net = Sequential(Linear(3, 32, rng=rng), ReLU(), Linear(32, 2, rng=rng))
    opt = AdamW(net.parameters(), lr=1e-2)
    mse = MSELoss()
    first = mse(net(x), y)
    for _ in range(300):
        opt.zero_grad()
        mse(net(x), y)
        net.backward(mse.backward())
        opt.step()
    assert mse(net(x), y) < 0.05 * first


def test_gpt_overfits_tiny_sequence():
    tok = CharTokenizer.from_text("hello world")
    data = tok.encode("hello world")
    x, y = data[None, :-1], data[None, 1:]
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=16, n_embd=32, n_head=4, n_layer=1))
    opt = AdamW(model.parameters(), lr=1e-2)
    ce = CrossEntropyLoss()
    for _ in range(150):
        opt.zero_grad()
        ce(model(x), y)
        model.backward(ce.backward())
        opt.step()
    assert ce(model(x), y) < 0.1
    out = model.generate(data[None, :1], max_new_tokens=10, top_k=1)
    assert tok.decode(out[0]) == "hello world"


def test_save_and_load_roundtrip(tmp_path):
    model = GPT(GPTConfig(vocab_size=5, block_size=8, n_embd=8, n_head=2, n_layer=1))
    idx = np.array([[0, 1, 2, 3]])
    path = tmp_path / "model.npz"
    model.save(path)
    loaded = GPT.load(path)
    np.testing.assert_allclose(model(idx), loaded(idx))


def test_tokenizer_roundtrip():
    tok = CharTokenizer.from_text("abc cab")
    assert tok.decode(tok.encode("cab abc")) == "cab abc"
