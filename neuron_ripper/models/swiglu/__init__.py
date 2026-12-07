"""Shared inspection and structural surgery for dense gated-MLP causal LMs."""

from .adapter import GatedMLPAdapter, SwiGLUAdapter
from .rebuild import architecture_report, rebuild
from .surgery import compact_ffn, mask_ffn
from .vocab_surgery import compact_vocab, save_pruned_checkpoint, write_pruned_tokenizer

__all__ = [
    "GatedMLPAdapter",
    "SwiGLUAdapter",
    "architecture_report",
    "compact_ffn",
    "compact_vocab",
    "mask_ffn",
    "rebuild",
    "save_pruned_checkpoint",
    "write_pruned_tokenizer",
]
