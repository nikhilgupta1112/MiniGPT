"""Step 3: train a character-level GPT on a text file and generate new text.

Run:
    python examples/03_train_gpt.py                       # Tiny Shakespeare (auto-download)
    python examples/03_train_gpt.py --data my_text.txt    # your own corpus
    python examples/03_train_gpt.py --steps 3000 --n-layer 4 --n-embd 128
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from minigpt import GPT, AdamW, CharTokenizer, CrossEntropyLoss, GPTConfig, clip_grad_norm

ROOT = Path(__file__).resolve().parent.parent
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_text(path: str | None) -> str:
    if path:
        return Path(path).read_text(encoding="utf-8")
    local = ROOT / "data" / "tinyshakespeare.txt"
    if not local.exists():
        print(f"Downloading Tiny Shakespeare to {local} ...")
        local.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(SHAKESPEARE_URL, local)
    return local.read_text(encoding="utf-8")


def get_batch(data: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator):
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s : s + block_size] for s in starts])
    y = np.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x, y


def estimate_loss(model, data, args, rng, iters: int = 10) -> float:
    ce = CrossEntropyLoss()
    return float(np.mean([
        ce(model(x), y) for x, y in (get_batch(data, args.batch_size, args.block_size, rng)
                                     for _ in range(iters))
    ]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", help="path to a UTF-8 text file (default: Tiny Shakespeare)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--n-embd", type=int, default=64)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-layer", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--out", default=str(ROOT / "checkpoints"))
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    text = load_text(args.data)
    tok = CharTokenizer.from_text(text)
    data = tok.encode(text)
    split = int(0.9 * len(data))
    train, val = data[:split], data[split:]
    print(f"corpus: {len(text):,} chars | vocab: {tok.vocab_size}")

    config = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size,
                       n_embd=args.n_embd, n_head=args.n_head, n_layer=args.n_layer,
                       seed=args.seed)
    model = GPT(config)
    print(f"model: {model.num_parameters():,} parameters | {config}")

    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    ce = CrossEntropyLoss()
    history = []
    warmup = max(1, args.steps // 20)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        # linear warm-up then cosine decay to 10% of the peak learning rate
        if step <= warmup:
            opt.lr = args.lr * step / warmup
        else:
            progress = (step - warmup) / max(1, args.steps - warmup)
            opt.lr = args.lr * (0.1 + 0.45 * (1 + np.cos(np.pi * progress)))

        x, y = get_batch(train, args.batch_size, args.block_size, rng)
        opt.zero_grad()
        loss = ce(model(x), y)
        model.backward(ce.backward())
        clip_grad_norm(opt.params, 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == 1:
            val_loss = estimate_loss(model, val, args, rng)
            history.append({"step": step, "train_loss": loss, "val_loss": val_loss})
            print(f"step {step:5d} | train {loss:.4f} | val {val_loss:.4f} | "
                  f"lr {opt.lr:.2e} | {time.time() - t0:6.1f}s")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "gpt.npz")
    tok.save(out / "tokenizer.json")
    (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"\nsaved model, tokenizer and loss history to {out}/")

    prompt = tok.encode("\n")[None, :]
    sample = model.generate(prompt, max_new_tokens=400, temperature=0.8, top_k=10, rng=rng)
    print("\n----- sample -----\n" + tok.decode(sample[0]))


if __name__ == "__main__":
    main()
