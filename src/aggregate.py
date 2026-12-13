"""Aggregation of sentence scores into a review score. PROTOCOL C, D, E2.

Order invariance is built in, not hoped for:
- Every function takes scores KEYED BY SENTENCE UID, never lists in reading order.
- Sums use ``math.fsum``, which returns the correctly rounded exact sum, so the result does not depend
  on summation order even in the last bit. (A plain ``sum`` or ``np.mean`` over a permuted list can
  differ in the last bit, which could flip a label sitting exactly at the threshold.)
- Ties in top-k are broken by the sentence's ORIGINAL uid, never by its current position.

Still open (docs/OPEN_QUESTIONS.md): how a sentence's classifier output becomes one score (Q9; config
proposes p_pos - p_neg), the review label rule and threshold (Q9), the verdict weight and the fallback
when the detector says none (Q11). These are parameters of the callers, not decided here.
"""
from __future__ import annotations

import math
from typing import Mapping


def _float_items(scores: Mapping[int, float]) -> dict[int, float]:
    if not scores:
        raise ValueError("no sentence scores")
    return {int(u): float(s) for u, s in scores.items()}


def equal_weight(scores: Mapping[int, float]) -> float:
    """Classical method (protocol C): mean of sentence scores, every sentence weight 1."""
    s = _float_items(scores)
    return math.fsum(s.values()) / len(s)


def weighted(scores: Mapping[int, float], weights: Mapping[int, float]) -> float:
    """sum_u w_u * s_u / sum_u w_u, with weights keyed by the same uids."""
    s, w = _float_items(scores), _float_items(weights)
    if s.keys() != w.keys():
        raise ValueError("scores and weights must cover the same sentence uids")
    total = math.fsum(w.values())
    if total == 0:
        raise ValueError("weights sum to zero")
    return math.fsum(w[u] * s[u] for u in s) / total


def softmax_by_uid(logits: Mapping[int, float]) -> dict[int, float]:
    """Order-invariant softmax over a review's sentences (detector scores -> probabilities)."""
    x = _float_items(logits)
    m = max(x.values())
    e = {u: math.exp(v - m) for u, v in x.items()}
    z = math.fsum(e.values())
    return {u: v / z for u, v in e.items()}


def top_k(scores: Mapping[int, float], k: int) -> list[int]:
    """uids of the k highest scores; ties broken by the smaller ORIGINAL uid (position-free)."""
    s = _float_items(scores)
    return [u for u, _ in sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def top1(scores: Mapping[int, float]) -> int:
    return top_k(scores, 1)[0]
