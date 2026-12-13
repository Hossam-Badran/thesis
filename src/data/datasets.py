"""torch Dataset + collator: one item = one review = its list of sentences + verdict target. PROTOCOL A, B.

Target = CURRENT index of the verdict sentence, or -1 for "none". How "none" reviews enter the
stage-B loss is open question Q8, so the dataset keeps them and the training code decides.
Every item carries its label provenance (human / weak_nlptown / llm) for protocol F.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.segment import Review
from src.data.weak_labels import choose_verdict

NONE_TARGET = -1


def reviews_from_frame(df: pd.DataFrame, verdicts: Mapping[str, int | None] | None = None,
                       provenance: str | None = None) -> list[Review]:
    """Rows with ``review_id, parent_asin, rating, sentences`` -> Reviews (uid = original position)."""
    out = []
    for row in df.itertuples(index=False):
        d = {"review_id": row.review_id, "parent_asin": row.parent_asin, "rating": row.rating,
             "sentences": list(row.sentences), "provenance": provenance,
             "verdict_index": (verdicts or {}).get(row.review_id)}
        out.append(Review.from_dict(d))
    return out


def weak_reviews(pool: pd.DataFrame, star_probs: Mapping[str, np.ndarray], rule: Mapping[str, Any]) -> tuple[list[Review], dict]:
    """Apply the weak-label rule (Q4, Q5) to the scored weak pool. Dropped reviews are counted, not kept."""
    verdicts: dict[str, int] = {}
    dropped = 0
    for rid, n, rating in zip(pool["review_id"], pool["n_sentences"], pool["rating"]):
        probs = star_probs[rid]
        if len(probs) != n:
            raise ValueError(f"{rid}: {len(probs)} scored sentences, corpus has {n}")
        uid, _ = choose_verdict(probs, rating, rule)
        if uid is None:
            dropped += 1
        else:
            verdicts[rid] = uid
    kept = pool[pool["review_id"].isin(verdicts.keys())]
    return reviews_from_frame(kept, verdicts, provenance="weak_nlptown"), {"kept": len(verdicts), "dropped": dropped}


class ReviewDataset(Dataset):
    def __init__(self, reviews: Sequence[Review]):
        self.reviews = list(reviews)

    def __len__(self) -> int:
        return len(self.reviews)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = self.reviews[i]
        v = r.verdict_index
        return {
            "review_id": r.review_id,
            "texts": [s.text for s in r.sentences],
            "uids": r.uids,
            "target": NONE_TARGET if v is None else v,
            "provenance": r.provenance,
        }


class SentenceCollator:
    """Flatten the sentences of a batch of reviews into one tokenised batch.

    Returns input_ids/attention_mask (total_sentences, L), ``n_sentences`` per review, ``targets``
    (index within each review, -1 = none). Sentences longer than ``max_tokens`` are an error, never
    truncated (protocol H).
    """

    def __init__(self, tokenizer, max_tokens: int = 512):
        self.tok = tokenizer
        self.max_tokens = max_tokens

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        texts = [t for item in batch for t in item["texts"]]
        enc = self.tok(texts, padding=True, truncation=False, return_tensors="pt")
        if enc["input_ids"].shape[1] > self.max_tokens:
            raise ValueError(f"a sentence has {enc['input_ids'].shape[1]} tokens > {self.max_tokens} (protocol H)")
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "n_sentences": torch.tensor([len(item["texts"]) for item in batch], dtype=torch.long),
            "targets": torch.tensor([item["target"] for item in batch], dtype=torch.long),
            "review_ids": [item["review_id"] for item in batch],
            "uids": [item["uids"] for item in batch],
            "provenance": [item["provenance"] for item in batch],
        }
