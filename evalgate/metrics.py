"""Pure metric functions for retrieval and answer quality.

Every function here is deterministic and side-effect free so it can be
unit-tested in isolation and reused outside the runner.
"""

from __future__ import annotations

import math
from statistics import mean


def recall_at_k(retrieved: list[str], expected: list[str], k: int = 5) -> float:
    """Fraction of expected sources present in the top-k retrieved sources."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not expected:
        return 1.0
    hits = len(set(retrieved[:k]) & set(expected))
    return hits / len(set(expected))


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """1 / rank of the first expected source in retrieved (0 if none)."""
    expected_set = set(expected)
    for index, source in enumerate(retrieved, start=1):
        if source in expected_set:
            return 1.0 / index
    return 0.0


def mean_reciprocal_rank(rankings: list[tuple[list[str], list[str]]]) -> float:
    """Mean reciprocal rank over (retrieved, expected) pairs."""
    if not rankings:
        return 0.0
    return mean(reciprocal_rank(r, e) for r, e in rankings)


def citation_accuracy(
    cited: list[str],
    retrieved: list[str],
    expected: list[str] | None = None,
) -> float:
    """Fraction of cited sources that are grounded.

    A citation counts as grounded when it appears in the retrieved set
    (the system actually saw it) and, when ``expected`` is given, is also
    one of the expected sources. Returns 1.0 when nothing was cited and
    nothing was expected; 0.0 when nothing was cited but sources were
    expected.
    """
    if not cited:
        return 0.0 if expected else 1.0
    retrieved_set = set(retrieved)
    expected_set = set(expected) if expected is not None else None
    grounded = 0
    for source in cited:
        if source not in retrieved_set:
            continue
        if expected_set is not None and source not in expected_set:
            continue
        grounded += 1
    return grounded / len(cited)


def refusal_accuracy(outcomes: list[tuple[bool, bool]]) -> float:
    """Fraction of (should_refuse, refused) pairs that match."""
    if not outcomes:
        return 1.0
    return sum(1 for should, did in outcomes if should == did) / len(outcomes)


def answer_contains_score(answer: str, expected_fragments: list[str]) -> float:
    """Fraction of expected fragments present in the answer (case-insensitive)."""
    if not expected_fragments:
        return 1.0
    lowered = answer.lower()
    hits = sum(1 for frag in expected_fragments if frag.lower() in lowered)
    return hits / len(expected_fragments)


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile. ``p`` is in [0, 100]."""
    if not 0 <= p <= 100:
        raise ValueError("p must be between 0 and 100")
    if not values:
        return 0.0
    ordered = sorted(values)
    if p == 0:
        return ordered[0]
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[min(rank, len(ordered)) - 1]


def latency_percentiles(latencies_ms: list[float]) -> dict[str, float]:
    return {
        "latency_p50_ms": percentile(latencies_ms, 50),
        "latency_p95_ms": percentile(latencies_ms, 95),
        "latency_mean_ms": mean(latencies_ms) if latencies_ms else 0.0,
    }


def mean_cost(costs_usd: list[float]) -> float:
    return mean(costs_usd) if costs_usd else 0.0
