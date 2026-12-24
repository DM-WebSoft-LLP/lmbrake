"""A deterministic, dependency-free text embedder + cosine similarity.

This is a lexical (signed hashing) vectorizer: it matches prompts that share
vocabulary, which is enough to catch rephrasings and repeated questions offline.
For true paraphrase matching in production, plug in a real sentence embedder
(sentence-transformers, OpenAI, Voyage); any object with `embed(text) -> list[float]`
works.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import List

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "or",
    "in", "on", "for", "with", "your", "you", "me", "my", "i", "do", "does", "can",
    "what", "whats", "how", "please", "tell", "about", "it", "this", "that",
}


def tokenize(text: str) -> List[str]:
    # Drop stopwords and single characters (e.g. the stray "s" from "what's").
    return [t for t in _WORD.findall(text.lower()) if len(t) > 1 and t not in _STOP]


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


class HashEmbedder:
    """Signed feature-hashing vectorizer, L2-normalized."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for token in tokenize(text):
            h = hashlib.md5(token.encode()).digest()
            bucket = (h[0] | (h[1] << 8)) % self.dim
            sign = 1.0 if (h[2] & 1) else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm else vec


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
