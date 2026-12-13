"""Checkers for the six protocol invariants (CLAUDE.md, tests/test_invariants.py).

Used by the tests on fixtures AND by the pipeline on real data. A violation is a bug, not a result:
each checker raises ``InvariantViolation`` with enough detail to find the offending review.

1. B     shuffle -> identical sentence scores and top-1          check_shuffle_invariance
2. C,E2  order-invariant aggregation: flip rate exactly 0.0       check_zero_flip
3. C     a move is a permutation of the stored list               check_permutation
4. A,B   product sets disjoint (weak pool, folds, train/val/test) check_product_disjoint
5. H     every text fits its model's window (own tokenizer)       check_token_fit / token_fit_report
6. F     no non-human label in a test set; provenance counts     check_provenance
"""
from __future__ import annotations

import random
import statistics
from collections import Counter
from typing import Callable, Iterable, Mapping, Sequence

from src.aggregate import top1
from src.data.segment import Review, move, shuffle

PROVENANCES = ("human", "weak_nlptown", "llm")


class InvariantViolation(AssertionError):
    pass


# 1 (B) ------------------------------------------------------------------------------------------

def check_shuffle_invariance(
    score_fn: Callable[[Review], Mapping[int, float]], review: Review, n_shuffles: int = 20, seed: int = 0
) -> None:
    """Every sentence score (bit-for-bit) and the top-1 sentence must survive any reordering."""
    base = dict(score_fn(review))
    base_top = top1(base)
    rng = random.Random(seed)
    for k in range(n_shuffles):
        shuffled = shuffle(review, rng)
        got = dict(score_fn(shuffled))
        if got != base:
            diffs = [(u, base.get(u), got.get(u)) for u in sorted(set(base) | set(got)) if base.get(u) != got.get(u)]
            raise InvariantViolation(
                f"[B] {review.review_id}: shuffle {k} changed {len(diffs)} sentence score(s), e.g. "
                f"uid {diffs[0][0]}: {diffs[0][1]!r} -> {diffs[0][2]!r}"
            )
        if top1(got) != base_top:
            raise InvariantViolation(f"[B] {review.review_id}: shuffle {k} changed top-1 {base_top} -> {top1(got)}")


# 2 (C, E2) --------------------------------------------------------------------------------------

def all_moves(review: Review, uids: Iterable[int]) -> Iterable[Review]:
    """Each given sentence moved to EVERY position (a superset of start/middle/end, whatever Q12 decides)."""
    for uid in uids:
        for to_index in range(review.n_sentences):
            yield move(review, uid, to_index)


def check_zero_flip(aggregate_fn: Callable[[Review], float], review: Review, conditions: Iterable[Review]) -> float:
    """The aggregate (hence any label derived from it) must be bit-identical under every condition.

    Returns the flip rate, which is 0.0 whenever this returns at all.
    """
    base = aggregate_fn(review)
    for cond in conditions:
        got = aggregate_fn(cond)
        if got != base:
            raise InvariantViolation(
                f"[C/E2] {review.review_id}: aggregate changed under movement "
                f"({base!r} -> {got!r}; order {cond.uids[:8]}...)"
            )
    return 0.0


# 3 (C) ------------------------------------------------------------------------------------------

def check_permutation(before: Review, after: Review) -> None:
    a = Counter((s.uid, s.text) for s in before.sentences)
    b = Counter((s.uid, s.text) for s in after.sentences)
    if a != b or before.n_sentences != after.n_sentences:
        raise InvariantViolation(
            f"[C] {before.review_id}: moved review is not a permutation of the original "
            f"(missing {list((a - b).elements())[:3]}, extra {list((b - a).elements())[:3]})"
        )
    if (before.review_id, before.parent_asin, before.rating, before.verdict_uid) != (
        after.review_id, after.parent_asin, after.rating, after.verdict_uid
    ):
        raise InvariantViolation(f"[C] {before.review_id}: a move changed review metadata or the verdict uid")


# 4 (A, B) ---------------------------------------------------------------------------------------

def check_product_disjoint(
    weak_products: Iterable[str],
    human_folds: Sequence[Iterable[str]],
    rounds: Sequence[Mapping[str, Iterable[str]]] = (),
) -> None:
    """weak pool ∩ every human fold = ∅; folds pairwise disjoint; within each CV round the named
    splits (train / val / test) are pairwise disjoint."""
    weak = set(weak_products)
    folds = [set(f) for f in human_folds]
    for i, f in enumerate(folds):
        leak = weak & f
        if leak:
            raise InvariantViolation(f"[A] products in both the weak pool and human fold {i}: {sorted(leak)[:5]}")
        for j in range(i + 1, len(folds)):
            both = f & folds[j]
            if both:
                raise InvariantViolation(f"[B] products in human folds {i} and {j}: {sorted(both)[:5]}")
    for r, splits in enumerate(rounds):
        named = {k: set(v) for k, v in splits.items()}
        keys = sorted(named)
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                both = named[keys[a]] & named[keys[b]]
                if both:
                    raise InvariantViolation(f"[B] round {r}: products in both {keys[a]} and {keys[b]}: {sorted(both)[:5]}")


# 5 (H) ------------------------------------------------------------------------------------------

def token_fit_report(items: Mapping[str, str], count_tokens: Callable[[str], int], window: int) -> dict:
    """Length audit for one model: max, mean, distribution summary, and which items exceed the window.

    ``count_tokens`` must use the model's OWN tokenizer and include its special tokens.
    """
    counts = {k: int(count_tokens(t)) for k, t in items.items()}
    values = sorted(counts.values())
    over = sorted(k for k, c in counts.items() if c > window)
    q = (lambda p: values[min(len(values) - 1, int(p * (len(values) - 1)))]) if values else (lambda p: None)
    return {
        "window": window,
        "n": len(values),
        "max": values[-1] if values else None,
        "mean": statistics.fmean(values) if values else None,
        "quantiles": {"p50": q(0.5), "p90": q(0.9), "p99": q(0.99)},
        "n_over_window": len(over),
        "over_window_ids": over,
    }


def check_token_fit(items: Mapping[str, str], count_tokens: Callable[[str], int], window: int, what: str = "item") -> dict:
    """Raise if anything that is about to be EVALUATED exceeds the window (exclusions happen before this)."""
    report = token_fit_report(items, count_tokens, window)
    if report["n_over_window"]:
        raise InvariantViolation(
            f"[H] {report['n_over_window']} {what}(s) exceed the {window}-token window, e.g. "
            f"{report['over_window_ids'][:5]} (max {report['max']})"
        )
    return report


# 6 (F) ------------------------------------------------------------------------------------------

def check_provenance(train_provenance: Sequence[str], test_provenance: Sequence[str], train_size: int) -> dict[str, int]:
    """Test labels must all be human. Returns the share of the training signal by source (protocol F)."""
    unknown = set(train_provenance) - set(PROVENANCES)
    if unknown:
        raise InvariantViolation(f"[F] unknown label provenance in training data: {sorted(unknown)}")
    bad = Counter(p for p in test_provenance if p != "human")
    if bad:
        raise InvariantViolation(f"[F] non-human labels in a test set: {dict(bad)}")
    counts = Counter(train_provenance)
    if sum(counts.values()) != train_size:
        raise InvariantViolation(
            f"[F] provenance counts sum to {sum(counts.values())}, training set has {train_size} items"
        )
    return {p: counts.get(p, 0) for p in PROVENANCES}
