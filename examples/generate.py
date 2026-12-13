"""Generate text from a checkpoint saved by 03_train_gpt.py.

Run:  python examples/generate.py --prompt "ROMEO:" --tokens 300
"""
import argparse
from pathlib import Path

import numpy as np

from minigpt import GPT, CharTokenizer

ROOT = Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=str(ROOT / "checkpoints"))
p.add_argument("--prompt", default="\n")
p.add_argument("--tokens", type=int, default=300)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top-k", type=int, default=10)
p.add_argument("--seed", type=int, default=None)
args = p.parse_args()

model = GPT.load(Path(args.ckpt) / "gpt.npz")
tok = CharTokenizer.load(Path(args.ckpt) / "tokenizer.json")
idx = tok.encode(args.prompt)[None, :]
out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k,
                     rng=np.random.default_rng(args.seed))
print(tok.decode(out[0]))
