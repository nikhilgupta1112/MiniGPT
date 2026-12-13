"""MiniGPT -- a GPT-style language model built from scratch with NumPy only."""
from .activations import GELU, ReLU, Softmax, softmax
from .attention import CausalSelfAttention
from .embedding import Embedding
from .layernorm import LayerNorm
from .linear import Linear
from .losses import CrossEntropyLoss, MSELoss
from .model import GPT, GPTConfig
from .module import Module, Parameter
from .network import Sequential
from .neuron import Neuron
from .optim import SGD, AdamW, clip_grad_norm
from .tokenizer import CharTokenizer
from .transformer import TransformerBlock

__version__ = "0.1.0"

__all__ = [
    "GELU", "ReLU", "Softmax", "softmax", "CausalSelfAttention", "Embedding", "LayerNorm",
    "Linear", "CrossEntropyLoss", "MSELoss", "GPT", "GPTConfig", "Module", "Parameter",
    "Sequential", "Neuron", "SGD", "AdamW", "clip_grad_norm", "CharTokenizer",
    "TransformerBlock",
]
