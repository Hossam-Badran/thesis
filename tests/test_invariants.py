"""Machine-checkable invariants from docs/PROTOCOL.md, on small fixtures, no GPU. They run in scripts/smoke.sh.

1. B     Permuting sentence order leaves every sentence score and the top-1 sentence bit-identical.
2. C,E2  Equal-weight and verdict-weighted aggregation give an identical label under all seven
         movement conditions: flip rate exactly 0.0 (no tolerance).
3. C     The sentence list after a move is a permutation of the list before it (same multiset).
4. A,B   Product-ID intersection is empty: weak pool vs every human fold; train vs test in every fold.
5. H     Every review fits its model's context window under its own tokenizer; every sentence <= 512 for RoBERTa.
6. F     No LLM-produced label in any test fold; provenance counts sum to the training-set size.

Every invariant also has a NEGATIVE test: the checker must catch a deliberately broken implementation,
otherwise a passing test would prove nothing.

Movement conditions: "middle" is not defined yet (Q12), so moves go to EVERY position, which covers
start, middle and end whatever Q12 decides. The verdict and one non-verdict control sentence are moved.
"""
from __future__ import annotations

import functools
import json
import operator
import random
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

import src.data.segment as seg
from src.aggregate import equal_weight, softmax_by_uid, top1, top_k, weighted
from src.data.segment import Review, move, move_to, target_index
from src.invariants import (
    InvariantViolation,
    all_moves,
    check_permutation,
    check_product_disjoint,
    check_provenance,
    check_shuffle_invariance,
    check_token_fit,
    check_zero_flip,
)
from src.models.heads import VerdictScorer, score_sentences
from src.utils.seeding import seed_everything

FIXTURES = Path(__file__).parent / "fixtures" / "reviews.jsonl"
TINY = "hf-internal-testing/tiny-random-roberta"


@pytest.fixture(scope="module")
def reviews() -> list[Review]:
    return [Review.from_dict(json.loads(line)) for line in FIXTURES.read_text().splitlines()]


@pytest.fixture(scope="module")
def tiny():
    seed_everything(0)
    tok = AutoTokenizer.from_pretrained(TINY)
    model = VerdictScorer(TINY).eval()
    return model, tok


def _control_uid(review: Review, seed: int = 2026) -> int:
    rng = random.Random(f"{seed}:{review.review_id}")
    return rng.choice([u for u in review.uids if u != review.verdict_uid])


def _movers(review: Review) -> list[int]:
    return ([review.verdict_uid] if review.verdict_uid is not None else []) + [_control_uid(review)]


def _fake_sentiment(text: str) -> float:
    """Deterministic stand-in for a per-sentence classifier: depends on the text only."""
    return random.Random(text).uniform(-1, 1)


def test_fixtures_shape(reviews):
    assert len(reviews) == 50
    assert all(r.n_sentences >= 25 for r in reviews)
    assert any(r.verdict_uid is None for r in reviews)
    assert any(len({s.text for s in r.sentences}) < r.n_sentences for r in reviews)  # duplicates present
    assert len({r.parent_asin for r in reviews}) < len(reviews)  # products shared


# ---------- 1 (B) shuffle leak test ----------

def test_1_shuffle_invariance_real_scorer(reviews, tiny):
    model, tok = tiny

    def score(r: Review):
        # small batches -> several batches per review with different padding
        return score_sentences(model, tok, [(s.uid, s.text) for s in r.sentences], batch_size=4)

    for r in reviews[:8]:
        check_shuffle_invariance(score, r, n_shuffles=10, seed=1)


def test_1_scorer_reads_one_sentence_without_position(tiny):
    """A sentence's score must not depend on which other sentences are in the review."""
    model, tok = tiny
    alone = score_sentences(model, tok, [(7, "The story is great.")])
    crowd = score_sentences(model, tok, [(1, "Ok."), (7, "The story is great."), (3, "The controls are clunky and slow.")])
    assert alone[7] == pytest.approx(crowd[7], abs=1e-6)


def test_1_negative_position_leak_is_caught(reviews):
    def leaky(r: Review):
        return {s.uid: _fake_sentiment(s.text) + 1e-9 * i for i, s in enumerate(r.sentences)}

    with pytest.raises(InvariantViolation, match=r"\[B\]"):
        check_shuffle_invariance(leaky, reviews[0], n_shuffles=3)


def test_1_top1_ties_broken_by_original_uid():
    assert top1({5: 1.0, 2: 1.0, 9: 0.5}) == 2
    assert top_k({5: 1.0, 2: 1.0, 9: 0.5, 1: 0.7}, 3) == [2, 5, 1]


# ---------- 2 (C, E2) exactly-zero flip rate ----------

def _equal(r: Review) -> float:
    return equal_weight({s.uid: _fake_sentiment(s.text) for s in r.sentences})


def _verdict_weighted(r: Review) -> float:
    sentiment = {s.uid: _fake_sentiment(s.text) for s in r.sentences}
    detector_logits = {s.uid: 3 * _fake_sentiment("detector:" + s.text) for s in r.sentences}
    return weighted(sentiment, softmax_by_uid(detector_logits))


@pytest.mark.parametrize("agg", [_equal, _verdict_weighted], ids=["equal_weight", "verdict_weighted"])
def test_2_flip_rate_exactly_zero(reviews, agg):
    flips, total = 0, 0
    for r in reviews:
        base_label = agg(r) > 0.0  # any fixed threshold; the aggregate itself is asserted bit-identical
        flips += sum((agg(c) > 0.0) != base_label for c in all_moves(r, _movers(r)))
        total += 2 * r.n_sentences if r.verdict_uid is not None else r.n_sentences
        assert check_zero_flip(agg, r, all_moves(r, _movers(r))) == 0.0
    assert total > 0 and flips / total == 0.0


def test_2_real_scorer_pipeline_flip_rate_zero(reviews, tiny):
    """End to end with the real scorer: score each moved review afresh, aggregate, compare exactly."""
    model, tok = tiny

    def pipeline(r: Review) -> float:
        logits = score_sentences(model, tok, [(s.uid, s.text) for s in r.sentences], batch_size=8)
        sentiment = {u: float(torch.tanh(torch.tensor(v))) for u, v in logits.items()}
        return weighted(sentiment, softmax_by_uid(logits))

    for r in [x for x in reviews if x.verdict_uid is not None][:3]:
        conditions = [move_to(r, u, t) for u in _movers(r) for t in ("start", "end")]
        conditions += [move(r, u, r.n_sentences // 2) for u in _movers(r)]
        assert check_zero_flip(pipeline, r, conditions) == 0.0


def test_2_negative_position_dependent_aggregator_is_caught(reviews):
    def last_sentence(r: Review) -> float:  # protocol D baseline: position-dependent by design
        return _fake_sentiment(r.sentences[-1].text)

    r = next(x for x in reviews if x.verdict_uid is not None)
    with pytest.raises(InvariantViolation, match=r"\[C/E2\]"):
        check_zero_flip(last_sentence, r, all_moves(r, _movers(r)))


def test_2_fsum_order_invariance_where_plain_sum_fails():
    """Why aggregate.py uses math.fsum: naive left-to-right float addition (what np.mean / torch
    reductions do) depends on order. (Python 3.12's built-in sum() is compensated, so it is not the demo.)"""
    vals = {0: 1e16, 1: 1.0, 2: -1e16, 3: 1.0}
    naive = lambda xs: functools.reduce(operator.add, xs)
    assert naive([vals[0], vals[1], vals[2], vals[3]]) != naive([vals[0], vals[2], vals[1], vals[3]])
    assert equal_weight(vals) == equal_weight(dict(reversed(list(vals.items()))))


# ---------- 3 (C) moves are permutations, never re-segmentation ----------

def test_3_moves_are_permutations(reviews, monkeypatch):
    def forbidden(_text):
        raise AssertionError("the segmenter must never run during movement")

    monkeypatch.setattr(seg, "segment", forbidden)
    for r in reviews:
        for moved in all_moves(r, _movers(r)):
            check_permutation(r, moved)
        if r.verdict_uid is not None:
            assert move_to(r, r.verdict_uid, "start").verdict_index == 0
            assert move_to(r, r.verdict_uid, "end").verdict_index == r.n_sentences - 1


def test_3_middle_waits_for_q12():
    with pytest.raises(NotImplementedError, match="Q12"):
        target_index(30, "middle")


def test_3_negative_dropped_sentence_is_caught(reviews):
    r = reviews[0]
    broken = Review(r.review_id, r.parent_asin, r.rating, r.sentences[1:], r.verdict_uid, r.provenance)
    with pytest.raises(InvariantViolation, match=r"\[C\]"):
        check_permutation(r, broken)


def test_3_sentence_records(reviews):
    r = next(x for x in reviews if x.verdict_uid is not None)
    moved = move_to(r, r.verdict_uid, "start")
    rec = moved.sentence_records()
    assert rec[0]["is_verdict"] and rec[0]["uid"] == r.verdict_uid and rec[0]["verdict_index"] == 0
    assert [x["index"] for x in rec] == list(range(r.n_sentences))
    assert rec[-1]["rel_pos"] == (r.n_sentences - 1) / r.n_sentences
    assert {x["parent_asin"] for x in rec} == {r.parent_asin}


# ---------- 4 (A, B) product-grouped splits ----------

def _folds_and_rounds(reviews, n_folds=5):
    human = [r for r in reviews if r.provenance == "human"]
    products = sorted({r.parent_asin for r in human})
    folds = [set(products[i::n_folds]) for i in range(n_folds)]
    rounds = []
    for k in range(n_folds):
        train = set().union(*(folds[j] for j in range(n_folds) if j != k))
        val = set(sorted(train)[:2])  # inner product-grouped validation (N4)
        rounds.append({"train": train - val, "val": val, "test": folds[k]})
    weak = {r.parent_asin for r in reviews if r.provenance != "human"} - set(products)
    return weak, folds, rounds


def test_4_products_disjoint(reviews):
    weak, folds, rounds = _folds_and_rounds(reviews)
    check_product_disjoint(weak, folds, rounds)


def test_4_negative_leaks_are_caught(reviews):
    weak, folds, rounds = _folds_and_rounds(reviews)
    leaked = next(iter(folds[2]))
    with pytest.raises(InvariantViolation, match=r"\[A\]"):
        check_product_disjoint(weak | {leaked}, folds, rounds)
    bad_folds = [set(f) for f in folds]
    bad_folds[0].add(leaked)
    with pytest.raises(InvariantViolation, match=r"\[B\]"):
        check_product_disjoint(weak, bad_folds, rounds)
    bad_round = dict(rounds[0], val=rounds[0]["val"] | {next(iter(rounds[0]["test"]))})
    with pytest.raises(InvariantViolation, match=r"round 0"):
        check_product_disjoint(weak, folds, [bad_round])


# ---------- 5 (H) context windows ----------

def test_5_sentences_fit_512_with_special_tokens(reviews, tiny):
    _, tok = tiny
    items = {f"{r.review_id}:{s.uid}": s.text for r in reviews for s in r.sentences}
    report = check_token_fit(items, lambda t: len(tok(t)["input_ids"]), 512, what="sentence")
    assert report["n"] == sum(r.n_sentences for r in reviews) and report["max"] <= 512


def test_5_negative_over_window_is_caught(reviews, tiny):
    model, tok = tiny
    long_sentence = " ".join(["word"] * 600) + "."
    with pytest.raises(InvariantViolation, match=r"\[H\]"):
        check_token_fit({"x": long_sentence}, lambda t: len(tok(t)["input_ids"]), 512)
    with pytest.raises(ValueError, match="never silently truncated"):
        score_sentences(model, tok, [(0, long_sentence)])
    # whole reviews against a small window: the checker names the offenders
    texts = {r.review_id: " ".join(s.text for s in r.sentences) for r in reviews}
    with pytest.raises(InvariantViolation, match="exceed the 64-token window"):
        check_token_fit(texts, lambda t: len(tok(t)["input_ids"]), 64, what="review")


# ---------- 6 (F) label provenance ----------

def _split_by_fold(reviews):
    weak, folds, _ = _folds_and_rounds(reviews)
    test = [r for r in reviews if r.provenance == "human" and r.parent_asin in folds[0]]
    train = [r for r in reviews if r not in test and r.parent_asin not in folds[0]]
    return train, test


def test_6_provenance(reviews):
    train, test = _split_by_fold(reviews)
    counts = check_provenance([r.provenance for r in train], [r.provenance for r in test], len(train))
    assert sum(counts.values()) == len(train) and counts["llm"] > 0 and counts["weak_nlptown"] > 0


def test_6_negative_llm_label_in_test_is_caught(reviews):
    train, test = _split_by_fold(reviews)
    llm = next(r for r in reviews if r.provenance == "llm")
    with pytest.raises(InvariantViolation, match=r"non-human labels in a test set"):
        check_provenance([r.provenance for r in train], [r.provenance for r in test + [llm]], len(train))
    with pytest.raises(InvariantViolation, match="sum to"):
        check_provenance([r.provenance for r in train], [r.provenance for r in test], len(train) + 1)
