import importlib.metadata

from .adamW import AdamW, learning_rate_schedule, gradient_clipping
from .transformer import TransformerLM
from .checkpointing import load_checkpoint, save_checkpoint
from .data_loading import data_loading
from .cross_entropy import cross_entropy

try:
    __version__ = importlib.metadata.version("cs336_basics")
except importlib.metadata.PackageNotFoundError:
    pass
