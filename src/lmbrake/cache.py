"""The semantic cache."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from .embed import HashEmbedder, cosine, normalize


@dataclass
class Entry:
    prompt: str
    vector: List[float]
    response: str
    created: float
    last_used: float
    uses: int = 0


@dataclass
class Hit:
    response: str
    score: float
    prompt: str          # the cached prompt that matched
    exact: bool


@dataclass
class Stats:
    hits: int = 0
    misses: int = 0
    saved_chars: int = 0        # characters of response served from cache

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0

    @property
    def saved_tokens(self) -> int:
        return self.saved_chars // 4   # rough 4-chars-per-token estimate


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class SemanticCache:
    """Reuse LLM answers for prompts that are semantically close to past ones.

    >>> c = SemanticCache(threshold=0.8)
    >>> c.set("What is the refund policy?", "30 days.")
    >>> c.lookup("Tell me the refund policy").response
    '30 days.'
    """

    def __init__(self, embedder=None, threshold: float = 0.83, max_size: int = 512,
                 ttl: Optional[float] = None) -> None:
        self.embedder = embedder or HashEmbedder()
        self.threshold = threshold
        self.max_size = max_size
        self.ttl = ttl
        self.stats = Stats()
        self._entries: List[Entry] = []
        self._exact: dict = {}

    # -- internals --------------------------------------------------------

    def _expired(self, e: Entry, now: float) -> bool:
        return self.ttl is not None and (now - e.created) > self.ttl

    def _purge_expired(self, now: float) -> None:
        if self.ttl is None:
            return
        alive = [e for e in self._entries if not self._expired(e, now)]
        if len(alive) != len(self._entries):
            self._entries = alive
            self._exact = {normalize(e.prompt): e for e in alive}

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self.max_size:
            victim = min(self._entries, key=lambda e: e.last_used)  # least recently used
            self._entries.remove(victim)
            self._exact.pop(normalize(victim.prompt), None)

    # -- public API -------------------------------------------------------

    def lookup(self, prompt: str) -> Optional[Hit]:
        now = time.time()
        self._purge_expired(now)

        exact = self._exact.get(normalize(prompt))
        if exact is not None:
            exact.uses += 1
            exact.last_used = now
            self.stats.hits += 1
            self.stats.saved_chars += len(exact.response)
            return Hit(exact.response, 1.0, exact.prompt, exact=True)

        if self._entries:
            qv = self.embedder.embed(prompt)
            best = max(self._entries, key=lambda e: cosine(qv, e.vector))
            score = cosine(qv, best.vector)
            if score >= self.threshold:
                best.uses += 1
                best.last_used = now
                self.stats.hits += 1
                self.stats.saved_chars += len(best.response)
                return Hit(best.response, round(score, 3), best.prompt, exact=False)

        self.stats.misses += 1
        return None

    def get(self, prompt: str) -> Optional[str]:
        hit = self.lookup(prompt)
        return hit.response if hit else None

    def set(self, prompt: str, response: str) -> None:
        now = time.time()
        entry = Entry(prompt, self.embedder.embed(prompt), response, now, now)
        self._entries.append(entry)
        self._exact[normalize(prompt)] = entry
        self._evict_if_needed()

    def wrap(self, fn: Callable[[str], str]) -> Callable[[str], str]:
        """Wrap an LLM-calling function so repeated/similar prompts skip the call."""

        def cached(prompt: str) -> str:
            hit = self.lookup(prompt)
            if hit is not None:
                return hit.response
            response = fn(prompt)
            self.set(prompt, response)
            return response

        return cached

    # -- persistence ------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize the cache (entries + config) to a plain dict."""
        return {
            "version": 1,
            "threshold": self.threshold,
            "max_size": self.max_size,
            "ttl": self.ttl,
            "entries": [
                {
                    "prompt": e.prompt,
                    "vector": e.vector,
                    "response": e.response,
                    "created": e.created,
                    "last_used": e.last_used,
                    "uses": e.uses,
                }
                for e in self._entries
            ],
        }

    def load_dict(self, data: dict) -> None:
        """Replace this cache's contents from a dict produced by to_dict()."""
        self._entries = []
        self._exact = {}
        for d in data.get("entries", []):
            entry = Entry(d["prompt"], d["vector"], d["response"],
                          d["created"], d.get("last_used", d["created"]), d.get("uses", 0))
            self._entries.append(entry)
            self._exact[normalize(entry.prompt)] = entry

    def save(self, path: str) -> None:
        """Persist the cache to a JSON file so it survives restarts."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def load(cls, path: str, embedder=None) -> "SemanticCache":
        """Load a cache previously written with save()."""
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        cache = cls(embedder=embedder, threshold=data.get("threshold", 0.83),
                    max_size=data.get("max_size", 512), ttl=data.get("ttl"))
        cache.load_dict(data)
        return cache

    def clear(self, reset_stats: bool = True) -> None:
        """Empty the cache. Keeps the config (threshold, ttl, max_size)."""
        self._entries = []
        self._exact = {}
        if reset_stats:
            self.stats = Stats()

    def __len__(self) -> int:
        return len(self._entries)
