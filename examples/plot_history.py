"""Plot the loss curve saved by 03_train_gpt.py (requires matplotlib)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "checkpoints" / "history.json"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "loss_curve.png"

history = json.loads(src.read_text())
steps = [h["step"] for h in history]

fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
ax.plot(steps, [h["train_loss"] for h in history], label="train", color="#2563eb")
ax.plot(steps, [h["val_loss"] for h in history], label="validation", color="#ea580c")
ax.set_xlabel("training step")
ax.set_ylabel("cross-entropy loss")
ax.set_title("MiniGPT on Tiny Shakespeare (pure NumPy, CPU)")
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
dst.parent.mkdir(exist_ok=True)
fig.savefig(dst)
print(f"saved {dst}")
