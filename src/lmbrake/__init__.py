"""lmbrake - a semantic cache for LLM calls.

Reuse answers for prompts that are semantically close to past ones, to cut
tokens, cost and latency. Zero-key, zero-dependency; plug in a real embedder for
production-grade paraphrase matching.
"""

from __future__ import annotations

from .cache import Entry, Hit, SemanticCache, Stats
from .embed import HashEmbedder, cosine, normalize, tokenize

__version__ = "0.2.0"

__all__ = [
    "Entry",
    "HashEmbedder",
    "Hit",
    "SemanticCache",
    "Stats",
    "__version__",
    "cosine",
    "normalize",
    "tokenize",
]
