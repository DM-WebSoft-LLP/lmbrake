"""Command line: `lmbrake demo`."""

from __future__ import annotations

import argparse
from typing import List

from .cache import SemanticCache

# Clusters of rephrasings plus one exact repeat, so you can see cache hits.
DEMO_PROMPTS: List[str] = [
    "What is your refund policy?",
    "Tell me the refund policy",
    "What's the refund policy?",
    "What are your business hours?",
    "What are the business hours?",
    "Do you ship internationally?",
    "What is your refund policy?",
]


class _FakeLLM:
    """Stands in for an expensive model call; counts how many really ran."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        p = prompt.lower()
        if "refund" in p:
            return "You can request a full refund within 30 days of purchase, no questions asked."
        if "hour" in p or "business" in p:
            return "We are open Monday to Friday, 9am to 6pm, and closed on public holidays."
        if "ship" in p:
            return "Yes, we ship internationally to over 40 countries with tracked delivery."
        return "Thanks for your question; a team member will follow up shortly."


def _demo() -> None:
    cache = SemanticCache(threshold=0.83)
    llm = _FakeLLM()

    print("lmbrake - semantic cache in front of an LLM\n" + "=" * 46)
    for prompt in DEMO_PROMPTS:
        hit = cache.lookup(prompt)   # exactly one lookup per prompt
        if hit is not None:
            kind = "HIT exact " if hit.exact else f"HIT ~{hit.score}"
            print(f"  ✅ {kind:10}  {prompt}")
        else:
            print(f"  💸 MISS (LLM)  {prompt}")
            cache.set(prompt, llm(prompt))   # pay for the call, then cache it

    s = cache.stats
    print("\nResult\n" + "-" * 46)
    print(f"  prompts served     {s.lookups}")
    print(f"  real LLM calls     {llm.calls}")
    print(f"  cache hits         {s.hits}   ({s.hit_rate * 100:.0f}% hit rate)")
    print(f"  calls saved        {s.hits}")
    print(f"  ~tokens saved      {s.saved_tokens}")
    saved_cost = s.saved_tokens / 1000 * 0.003
    print(f"  ~cost saved        ${saved_cost:.4f}   (illustrative @ $0.003 / 1k tokens)")
    print("\nAt scale, repeated and rephrased questions are a large share of traffic;")
    print("every hit above is an LLM call you did not pay for or wait on.")


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(prog="lmbrake", description="A semantic cache for LLM calls.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("demo", help="Run sample prompts and show the hit rate and savings.")
    parser.parse_args(argv)
    _demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
