from __future__ import annotations

import time

from lmbrake import HashEmbedder, SemanticCache, cosine, normalize


def test_embedder_deterministic_and_normalized():
    e = HashEmbedder()
    v1 = e.embed("refund policy")
    v2 = e.embed("refund policy")
    assert v1 == v2
    assert abs(sum(x * x for x in v1) - 1.0) < 1e-9


def test_similar_prompts_are_close():
    e = HashEmbedder()
    near = cosine(e.embed("What is your refund policy?"), e.embed("Tell me the refund policy"))
    far = cosine(e.embed("What is your refund policy?"), e.embed("Do you ship internationally?"))
    assert near > far
    assert near >= 0.83


def test_exact_hit():
    c = SemanticCache()
    c.set("What is the refund policy?", "30 days.")
    hit = c.lookup("what is the refund policy?")   # case-insensitive exact
    assert hit is not None and hit.exact and hit.response == "30 days."


def test_semantic_hit():
    c = SemanticCache(threshold=0.83)
    c.set("What is your refund policy?", "30 days.")
    hit = c.lookup("Tell me the refund policy")
    assert hit is not None and not hit.exact and hit.response == "30 days."


def test_miss_below_threshold():
    c = SemanticCache(threshold=0.83)
    c.set("What is your refund policy?", "30 days.")
    assert c.lookup("Do you ship internationally?") is None


def test_wrap_counts_real_calls():
    calls = {"n": 0}

    def llm(prompt: str) -> str:
        calls["n"] += 1
        return "answer about " + ("refund" if "refund" in prompt.lower() else "other")

    c = SemanticCache(threshold=0.83)
    cached = c.wrap(llm)
    cached("What is your refund policy?")
    cached("Tell me the refund policy")     # semantic hit -> no new call
    cached("What is your refund policy?")    # exact hit -> no new call
    assert calls["n"] == 1
    assert c.stats.hits == 2


def test_ttl_expiry():
    c = SemanticCache(ttl=0.05)
    c.set("hello world foo", "hi")
    assert c.get("hello world foo") == "hi"
    time.sleep(0.08)
    assert c.get("hello world foo") is None


def test_lru_eviction():
    c = SemanticCache(max_size=2)
    c.set("alpha one", "a")
    c.set("beta two", "b")
    c.lookup("alpha one")       # touch alpha so beta is least-recently-used
    c.set("gamma three", "c")   # over size -> evict LRU (beta)
    assert len(c) == 2
    assert c.get("beta two") is None
    assert c.get("alpha one") == "a"


def test_stats_hit_rate():
    c = SemanticCache()
    c.set("a b c", "x")
    c.lookup("a b c")       # hit
    c.lookup("z y w")       # miss
    assert c.stats.hits == 1 and c.stats.misses == 1
    assert abs(c.stats.hit_rate - 0.5) < 1e-9


def test_normalize():
    assert normalize("  Hello   WORLD ") == "hello world"


def test_persistence_roundtrip(tmp_path):
    c = SemanticCache(threshold=0.83)
    c.set("What is your refund policy?", "30 days.")
    c.set("What are your business hours?", "9 to 6.")
    path = str(tmp_path / "cache.json")
    c.save(path)

    loaded = SemanticCache.load(path)
    assert len(loaded) == 2
    assert loaded.get("What is your refund policy?") == "30 days."
    # semantic hit still works after reload
    assert loaded.lookup("Tell me the refund policy").response == "30 days."


def test_clear_empties_cache():
    c = SemanticCache()
    c.set("What is your refund policy?", "30 days.")
    assert len(c) == 1
    c.clear()
    assert len(c) == 0
    assert c.get("What is your refund policy?") is None
    assert c.stats.hits == 0 and c.stats.misses == 1
