# lmbrake

[![CI](https://github.com/DM-WebSoft-LLP/lmbrake/actions/workflows/ci.yml/badge.svg)](https://github.com/DM-WebSoft-LLP/lmbrake/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9--3.12-3776AB?style=flat&logo=python&logoColor=white)
![Zero deps](https://img.shields.io/badge/runtime%20deps-0-success?style=flat)
![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat)
![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat)

> An AI Pod by **DMAI**, the AI studio at DM WebSoft LLP.

**A semantic cache for LLM calls.** A plain key-value cache only helps when the exact same string comes back. Real traffic is full of *rephrasings* ("what is your refund policy?" / "tell me the refund policy" / "how do refunds work?") that a string cache misses and you pay for every time. lmbrake caches by **meaning**: a prompt close enough to one you have already answered is served from cache, so you skip the tokens, the cost, and the latency.

- 🧠 **Semantic matching** - returns a cached answer when a new prompt is similar enough, not just identical.
- 💸 **Measured savings** - a built-in hit-rate, calls-saved and token/cost estimate, so the ROI is visible.
- ⏱️ **TTL + LRU** - entries expire, and the cache evicts least-recently-used when it is full.
- ⚡ **Zero-key, zero-dependency** - pure Python standard library. Plug in a real sentence embedder for production-grade paraphrase matching; the interface is one method.

## Quickstart

```bash
pip install lmbrake
```

```python
from lmbrake import SemanticCache

cache = SemanticCache(threshold=0.83)
cached_llm = cache.wrap(call_your_llm)   # call_your_llm(prompt) -> str

cached_llm("What is your refund policy?")   # miss: real call, cached
cached_llm("Tell me the refund policy")     # hit: served from cache, no call
print(cache.stats.hit_rate)                 # -> 0.5
```

See it with no setup:

```bash
lmbrake demo
```
```
💸 MISS (LLM)  What is your refund policy?
✅ HIT ~1.0    Tell me the refund policy
✅ HIT ~1.0    What's the refund policy?
💸 MISS (LLM)  What are your business hours?
✅ HIT ~1.0    What are the business hours?
...
  real LLM calls   3
  cache hits       4   (57% hit rate)
```

## How it works

```
prompt ─▶ normalize ─▶ exact-match?  ──hit──▶ cached answer
                           │miss
                           ▼
                     embed ─▶ nearest cached prompt ─▶ cosine ≥ threshold? ──hit──▶ cached answer
                                                              │miss
                                                              ▼
                                                        call the LLM, cache it
```

Exact matches are O(1); everything else falls back to a nearest-neighbour search over the cached prompt vectors. Tune the trade-off with `threshold` (higher = stricter, fewer but safer hits).

## Production embedder

The bundled embedder is **lexical** (signed feature hashing): it catches rephrasings that share vocabulary, deterministically and offline, which is ideal for tests and a zero-setup demo. For true paraphrase matching ("how do refunds work?" matching "what is your refund policy?"), pass any object with `embed(text) -> list[float]`:

```python
SemanticCache(embedder=MySentenceEmbedder(), threshold=0.9)
```

sentence-transformers, OpenAI, Voyage, or your own service all drop in.

## Persistence

A warm cache is worth keeping across restarts. Save it to disk and load it back:

```python
cache.save("cache.json")
cache = SemanticCache.load("cache.json")   # entries, vectors and config restored
```

`to_dict()` / `load_dict()` are also exposed if you want to store the cache in a
database or key-value store instead of a file.

## Honest limits

A semantic cache trades a little accuracy for a lot of cost: too low a threshold serves a *near* answer as if it were exact. Set `threshold` conservatively for anything where a wrong-but-close answer matters, keep a short `ttl` for data that changes, and do not cache personalized or permission-scoped responses across users. The lexical default is a floor on quality, not a semantic model.


## The suite

Part of DM WebSoft's **production-safety pods for AI**:

| Pod | What it does |
|---|---|
| 📌 [GroundRAG](https://github.com/DM-WebSoft-LLP/groundrag) | Grounded, cited RAG that refuses when the answer is not in your documents |
| 🛡️ [Quarantyne](https://github.com/DM-WebSoft-LLP/quarantyne) | A prompt-injection firewall for untrusted content |
| 🧾 [MCP Shield](https://github.com/DM-WebSoft-LLP/mcp-shield) | A governance gateway for MCP servers |
| ⚡ [lmbrake](https://github.com/DM-WebSoft-LLP/lmbrake) | A semantic cache that cuts LLM cost and latency |
| 🔒 [piiguard](https://github.com/DM-WebSoft-LLP/piiguard) | Detect and redact PII before it reaches an LLM |
| ❓ [abstain](https://github.com/DM-WebSoft-LLP/abstain) | Detect hallucinations by self-consistency and abstain when unsure |

## Using lmbrake in your project? Add the badge

Paste this into your README so others can find it:

```markdown
[![Cached by lmbrake](https://img.shields.io/badge/cached%20by-lmbrake-6c7bff)](https://github.com/DM-WebSoft-LLP/lmbrake)
```

[![Cached by lmbrake](https://img.shields.io/badge/cached%20by-lmbrake-6c7bff)](https://github.com/DM-WebSoft-LLP/lmbrake)

## Built by DM WebSoft

**DM WebSoft** builds AI-native applications that are efficient and safe for production. 10+ years, 500+ projects.

📧 **bhargav@dmwebsoft.com** · 💬 **WhatsApp [+91 97128 00450](https://wa.me/919712800450)** · 🌐 [dmwebsoft.com](https://www.dmwebsoft.com)

## License

MIT © DM WebSoft LLP.
