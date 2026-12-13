"""Step 4: segmentation, prepare (filters + counts + resume), reservation, weak pool, folds, weak-label
rule, dataset/collator, and the single entrypoint for data stages."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer

from src.data import corpus as corpus_mod
from src.data.corpus import PrepareError, make_review_id, write_parquet
from src.data.datasets import NONE_TARGET, ReviewDataset, SentenceCollator, reviews_from_frame, weak_reviews
from src.data.segment import move_to, normalise_for_dedup, segment
from src.data.splits import SplitError, assign_folds, cv_round, draw_weak_pool, inner_val_products, reserve
from src.data.weak_labels import WeakLabelError, choose_verdict, predicted_stars
from src.invariants import check_product_disjoint
from src.train import RunError, main
from src.utils import config as C

TINY = "hf-internal-testing/tiny-random-roberta"


# ---------------- segmentation (Q1) ----------------

def test_segment_br_and_newlines():
    assert segment("Great game.<br /><br />Bad ending. Still fun") == ["Great game.", "Bad ending.", "Still fun"]
    assert segment("no stop here<BR>next line<br/>third") == ["no stop here", "next line", "third"]
    assert segment("a line\r\nanother line\n\n  ") == ["a line", "another line"]
    assert segment("Mr. Smith bought it. It works!") == ["Mr. Smith bought it.", "It works!"]
    assert segment("   ") == []


def test_dedup_normalisation():
    assert normalise_for_dedup("Great  Game.<br />Really\tFUN ") == normalise_for_dedup("great game. really fun")


# ---------------- prepare (Q2, filters, counts, resume) ----------------

LONG = "One. Two. Three. Four."  # 4 sentences


def _rec(text, user, parent, ts, rating=5.0, title="t"):
    return {"rating": rating, "title": title, "text": text, "images": [], "asin": parent + "x", "parent_asin": parent,
            "user_id": user, "timestamp": ts, "helpful_vote": 1, "verified_purchase": True}


def _raw_lines():
    return [
        json.dumps(_rec(LONG + " Alpha.", "u1", "A", 100)),            # 0 text duplicate of line 1, later -> dropped
        json.dumps(_rec("one.  two. THREE. four. alpha.", "u2", "B", 50)),  # 1 kept (earliest of the pair)
        "{not json",                                                    # 2 parse error
        json.dumps(_rec("   ", "u9", "Z", 1)),                          # 3 empty text
        json.dumps(_rec(LONG + " Later.", "u3", "C", 10)),              # 4 same user+product as 5, later -> dropped
        json.dumps(_rec(LONG + " Earlier.", "u3", "C", 5, rating=2.0)),  # 5 kept
        json.dumps(_rec("Too short. Really.", "u4", "D", 7)),           # 6 below min_sentences -> dropped
        json.dumps(_rec("First<br />Second<br />Third", "u5", "E", 8, title="Best game ever!")),  # 7 kept, 3 sentences via <br>
    ]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("RUN_ROOT", str(tmp_path / "runs"))
    monkeypatch.delenv("LOCAL_RUN_ROOT", raising=False)
    raw = tmp_path / "data" / "raw" / "toy.jsonl"
    raw.parent.mkdir(parents=True)
    raw.write_text("\n".join(_raw_lines()) + "\n")
    return tmp_path


def _prepare_args(run="prep", *extra):
    sets = ["data.raw_file=data:raw/toy.jsonl", "data.processed_dir=data:processed/toy", "data.min_sentences=3",
            "prepare.workers=0", "prepare.shard_lines=3", f"data.max_sentence_tokens.tokenizer={TINY}", f"run_name={run}", *extra]
    return ["--config", "configs/prepare.yaml", *sum((["--set", s] for s in sets), [])]


def test_prepare_counts_and_corpus(env):
    counts = main(_prepare_args())
    assert counts == {
        "raw_lines": 8, "dropped_parse_errors": 1, "dropped_empty_text": 1, "after_nonempty": 6,
        "dropped_text_duplicates": 1, "after_text_dedup": 5,
        "dropped_user_product_repeats": 1, "after_user_product_dedup": 4,
        "dropped_below_3_sentences": 1, "after_min_3_sentences": 3,
        "dropped_sentence_over_512_tokens": 0, "final_reviews": 3, "final_products": 3,
        "final_by_rating": {"2": 1, "5": 2},
        "sentence_token_filter": {"tokenizer": TINY, "max_tokens": 512, "special_tokens_counted": True},
    }
    out = env / "data" / "processed" / "toy"
    corpus = pd.read_parquet(out / "corpus.parquet")
    assert corpus["raw_line"].tolist() == [1, 5, 7]
    assert str(corpus["timestamp"].dtype) == "int64" and str(corpus["helpful_vote"].dtype) == "int64"
    row = corpus.set_index("raw_line").loc[7]
    assert list(row["sentences"]) == ["First", "Second", "Third"]
    assert row["title"] == "Best game ever!" and "Best game ever!" not in list(row["sentences"])  # N1
    assert row["review_id"] == make_review_id("u5", "Ex", "E", 8)
    meta = corpus_mod.read_parquet_meta(out / "corpus.parquet")
    assert meta["segmenter"]["name"] == "pysbd" and meta["segmenter"]["version"] == "0.3.4"
    assert meta["title_is_model_input"] is False
    kvd = json.loads((out / "kept_vs_discarded.json").read_text())
    assert kvd["kept"]["n"] == 3 and kvd["discarded_below_3_sentences"]["n"] == 1
    # the run directory has the stage's run files and reports
    run_dir = env / "runs" / "prep"
    for name in ("config.yaml", "config_hash.txt", "git_sha.txt", "env.txt", "filter_counts.json"):
        assert (run_dir / name).exists()


def test_prepare_resumes_shards_and_refuses_other_config(env):
    main(_prepare_args())
    out = env / "data" / "processed" / "toy"
    shards = sorted((out / "segments").glob("shard_*.parquet"))
    assert len(shards) == 3  # 8 lines / 3 per shard
    mtimes = [p.stat().st_mtime_ns for p in shards]
    (out / "corpus.parquet").unlink()  # as if killed before assembly
    shards[-1].unlink()  # and before the last shard
    main(_prepare_args())
    assert [p.stat().st_mtime_ns for p in sorted((out / "segments").glob("shard_*.parquet"))][:2] == mtimes[:2]
    assert len(pd.read_parquet(out / "corpus.parquet")) == 3
    with pytest.raises(PrepareError, match="different data config"):
        main(_prepare_args("prep2", "data.min_sentences=2"))


def test_prepare_excludes_reviews_with_a_long_sentence(env):
    # "Earlier." etc. are 3-4 tokens with <s></s>; "Second"/"Third" are 3. Line 1's "alpha." pieces: 4 at most.
    counts = main(_prepare_args("p_tok", "data.max_sentence_tokens.max_tokens=3", "data.processed_dir=data:processed/tok"))
    out = env / "data" / "processed" / "tok"
    excluded = json.loads((out / "excluded_long_sentence.json").read_text())
    assert counts["dropped_sentence_over_3_tokens"] == len(excluded) > 0
    assert counts["final_reviews"] == counts["after_min_3_sentences"] - len(excluded)
    corpus = pd.read_parquet(out / "corpus.parquet")
    assert (corpus["max_sentence_tokens"] <= 3).all()
    assert not set(corpus["review_id"]) & {e["review_id"] for e in excluded}


def test_prepare_with_worker_pool(env):
    counts = main(_prepare_args("prep_pool", "prepare.workers=2"))
    assert counts["final_reviews"] == 3


def test_prepare_refuses_title_or_wrong_segmenter(env):
    with pytest.raises(PrepareError, match="N1"):
        main(_prepare_args("p3", "data.include_title=true"))
    with pytest.raises(PrepareError, match="Segmenter mismatch"):
        main(_prepare_args("p4", "data.segmenter.version=0.3.3"))


def test_entrypoint_resume_rules(env):
    main(_prepare_args())
    with pytest.raises(RunError, match="--resume never"):
        main(_prepare_args() + ["--resume", "never"])
    with pytest.raises(RunError, match="different config"):
        main(_prepare_args("prep", "prepare.task_reviews=7"))


# ---------------- reservation (Q3, N2) and weak pool ----------------

def _toy_corpus(n_products=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_products):
        for k in range(int(rng.integers(1, 4))):
            rows.append({"review_id": f"r{p:03d}_{k}", "parent_asin": f"P{p:03d}", "rating": float(rng.integers(1, 6)),
                         "n_sentences": 30, "sentences": [f"s{i}." for i in range(30)]})
    return pd.DataFrame(rows)


def test_reserve_one_per_product_equal_stars_interleaved():
    corpus = _toy_corpus()
    res = reserve(corpus, 20, [1, 2, 3, 4, 5], seed=2026)
    assert len(res) == 20 and res["parent_asin"].is_unique
    assert res["star_stratum"].value_counts().to_dict() == {s: 4 for s in range(1, 6)}
    assert (res["rating"].round().astype(int) == res["star_stratum"]).all()
    assert res["reserve_rank"].tolist() == list(range(20))
    for k in (1, 2, 3, 4):  # every prefix of 5k has k per star
        assert sorted(res.loc[res["reserve_rank"] < 5 * k, "star_stratum"].value_counts().tolist()) == [k] * 5
    again = reserve(corpus, 20, [1, 2, 3, 4, 5], seed=2026)
    assert again["review_id"].tolist() == res["review_id"].tolist()
    assert reserve(corpus, 20, [1, 2, 3, 4, 5], seed=1)["review_id"].tolist() != res["review_id"].tolist()


def test_reserve_errors():
    with pytest.raises(SplitError, match="divisible"):
        reserve(_toy_corpus(), 21, [1, 2, 3, 4, 5], seed=0)
    with pytest.raises(SplitError, match="unused products"):
        reserve(_toy_corpus(n_products=10), 50, [1, 2, 3, 4, 5], seed=0)


@pytest.mark.parametrize("sampling", ["uniform", "one_per_product", "stratified_rating"])
def test_weak_pool_disjoint_from_reserve(sampling):
    corpus = _toy_corpus(200)
    res = reserve(corpus, 20, [1, 2, 3, 4, 5], seed=2026)
    eligible = corpus[~corpus["parent_asin"].isin(set(res["parent_asin"]))]
    pool, report = draw_weak_pool(eligible, 50, sampling, seed=3)
    assert len(pool) == 50 and report["drawn"] == 50
    check_product_disjoint(set(pool["parent_asin"]), [set(res["parent_asin"])])
    if sampling == "one_per_product":
        assert pool["parent_asin"].is_unique
    if sampling == "stratified_rating":
        assert pool["rating"].value_counts().tolist() == [10] * 5 and report["total_shortfall"] == 0


def test_stratified_weak_pool_takes_short_star_whole_and_reports():
    corpus = _toy_corpus(300)
    few_ones = corpus[corpus["rating"] != 1.0].copy()
    few_ones = pd.concat([few_ones, corpus[corpus["rating"] == 1.0].head(4)])
    pool, report = draw_weak_pool(few_ones, 50, "stratified_rating", seed=3)
    assert report["per_star"]["1"] == {"target": 10, "available": 4, "drawn": 4, "shortfall": 6}
    assert report["total_shortfall"] == 6 and len(pool) == 44 == report["drawn"]


def test_reserve_split_stage_end_to_end(env):
    cfg = C.load_config("configs/reserve_split.yaml", ["run_name=x", "data.processed_dir=data:processed/toy"])
    out = env / "data" / "processed" / "toy"
    out.mkdir(parents=True)
    write_parquet(_toy_corpus(200), out / "corpus.parquet", {"data": corpus_mod._data_view(cfg)})
    args = ["--config", "configs/reserve_split.yaml", "--set", "run_name=res", "--set", "data.processed_dir=data:processed/toy",
            "--set", "reserve.n_reviews=20"]
    manifest = main(args + ["--set", "weak_pool.sampling=null"])
    assert manifest["weak_pool"] is None  # not drawn while sampling is unset
    assert not (out / "weak_pool.parquet").exists()
    assert manifest["reserve"]["by_star"] == {str(s): 4 for s in range(1, 6)}
    manifest = main(args + ["--set", "weak_pool.sampling=uniform", "--set", "weak_pool.n_reviews=30", "--force-resume"])
    assert manifest["weak_pool"]["n_reviews"] == 30 and manifest["weak_pool"]["sampling"] == "uniform"
    pool, res = pd.read_parquet(out / "weak_pool.parquet"), pd.read_parquet(out / "human_reserve.parquet")
    assert not set(pool["parent_asin"]) & set(res["parent_asin"])
    with pytest.raises(SplitError, match="different reserve parameters"):
        main(args[:-1] + ["reserve.n_reviews=25", "--force-resume"])


# ---------------- folds and inner validation (N3, N4, N11) ----------------

def test_folds_require_open_choices():
    with pytest.raises(SplitError, match="N3"):
        assign_folds(["a", "b"], 2, 0, None)
    with pytest.raises(SplitError, match="N11"):
        inner_val_products(["a", "b"], None, 0)


@pytest.mark.parametrize("strategy", ["group_kfold", "stratified_group_kfold"])
def test_folds_and_rounds_product_disjoint(strategy):
    products = [f"P{i:03d}" for i in range(100)]
    strata = {p: i % 5 for i, p in enumerate(products)}
    fold_of = assign_folds(products, 5, seed=7, strategy=strategy, strata=strata)
    sizes = np.bincount(list(fold_of.values()))
    assert sizes.tolist() == [20] * 5
    if strategy == "stratified_group_kfold":
        for f in range(5):
            assert sorted(strata[p] for p, k in fold_of.items() if k == f) == sorted(list(range(5)) * 4)
    folds = [{p for p, k in fold_of.items() if k == f} for f in range(5)]
    rounds = [cv_round(fold_of, k, 0.2, seed=1) for k in range(5)]
    check_product_disjoint(set(), folds, rounds)
    for k, r in enumerate(rounds):
        assert r["test"] == folds[k] and len(r["val"]) == 16 and not r["val"] & r["test"]


# ---------------- weak-label rule (Q4, Q5) ----------------

PROBS = np.array([
    [0.0, 0.0, 0.1, 0.2, 0.7],   # EV 4.6, argmax 5
    [0.0, 0.0, 0.0, 0.1, 0.9],   # EV 4.9, argmax 5 (more confident)
    [0.6, 0.4, 0.0, 0.0, 0.0],   # EV 1.4, argmax 1
])


def test_predicted_stars():
    assert predicted_stars(PROBS, "expected_value") == pytest.approx([4.6, 4.9, 1.4])
    assert predicted_stars(PROBS, "argmax").tolist() == [5, 5, 1]


def test_choose_verdict_rules():
    keep = "keep_all"
    assert choose_verdict(PROBS, 5, {"stars": "expected_value", "tie_break": "more_confident", "drop": keep})[0] == 1
    assert choose_verdict(PROBS, 5, {"stars": "argmax", "tie_break": "more_confident", "drop": keep})[0] == 1
    assert choose_verdict(PROBS, 5, {"stars": "argmax", "tie_break": "lowest_uid", "drop": keep})[0] == 0
    uid, info = choose_verdict(PROBS, 3, {"stars": "expected_value", "tie_break": "lowest_uid", "drop": {"max_distance": 1.0}})
    assert uid is None and info["dropped"]
    with pytest.raises(WeakLabelError, match="Q4"):
        choose_verdict(PROBS, 5, {"stars": None, "tie_break": None, "drop": None})


def test_weak_reviews_apply_rule_and_provenance():
    pool = pd.DataFrame([{"review_id": "w1", "parent_asin": "P1", "rating": 5.0, "n_sentences": 3, "sentences": ["a", "b", "c"]},
                         {"review_id": "w2", "parent_asin": "P2", "rating": 3.0, "n_sentences": 3, "sentences": ["d", "e", "f"]}])
    rule = {"stars": "expected_value", "tie_break": "more_confident", "drop": {"max_distance": 1.0}}
    reviews, counts = weak_reviews(pool, {"w1": PROBS, "w2": PROBS}, rule)
    assert counts == {"kept": 1, "dropped": 1}
    assert reviews[0].verdict_uid == 1 and reviews[0].provenance == "weak_nlptown"


# ---------------- dataset and collator ----------------

def test_dataset_and_collator():
    df = pd.DataFrame([{"review_id": "a", "parent_asin": "P", "rating": 4.0, "sentences": ["Good game.", "Ok.", "Bad menus here."]},
                       {"review_id": "b", "parent_asin": "Q", "rating": 1.0, "sentences": ["No.", "Never again."]}])
    reviews = reviews_from_frame(df, {"a": 2, "b": None}, provenance="human")
    moved = [move_to(reviews[0], 2, "start"), reviews[1]]
    ds = ReviewDataset(moved)
    assert ds[0]["target"] == 0 and ds[0]["uids"] == [2, 0, 1] and ds[1]["target"] == NONE_TARGET
    batch = SentenceCollator(AutoTokenizer.from_pretrained(TINY))([ds[0], ds[1]])
    assert batch["input_ids"].shape[0] == 5
    assert batch["n_sentences"].tolist() == [3, 2] and batch["targets"].tolist() == [0, -1]
    assert batch["provenance"] == ["human", "human"]
    with pytest.raises(ValueError, match="protocol H"):
        SentenceCollator(AutoTokenizer.from_pretrained(TINY), max_tokens=3)([ds[0]])
