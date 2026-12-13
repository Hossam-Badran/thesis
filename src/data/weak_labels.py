"""Weak verdict labels: the sentence whose predicted stars are closest to the review's stars. PROTOCOL A.

Two parts:
1. Stage ``weak_label``: the nlptown labeller scores every sentence of the weak pool and the FULL
   distribution p(1..5 stars) is stored (``weak_labels/shard_*.parquet``, resumable). No rule is
   applied here.
2. ``choose_verdict``: turns a review's distributions into a pseudo verdict. Its options are the open
   questions Q4 (expected value vs argmax; tie-break) and Q5 (drop reviews with no clear match); every
   option must be set explicitly in the config (``data.weak_label_rule``), so the rule can be changed
   later without re-scoring.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.corpus import write_parquet
from src.utils import paths
from src.utils.io import atomic_write_text

STAR_RULES = ("expected_value", "argmax")
TIE_BREAKS = ("more_confident", "lowest_uid")


class WeakLabelError(RuntimeError):
    pass


# ---------------- the rule (Q4, Q5) ----------------

def predicted_stars(probs: np.ndarray, rule: str) -> np.ndarray:
    """probs: (n_sentences, 5) for stars 1..5."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 5:
        raise WeakLabelError(f"expected (n, 5) star probabilities, got {probs.shape}")
    if rule == "expected_value":
        return probs @ np.arange(1, 6, dtype=np.float64)
    if rule == "argmax":
        return probs.argmax(axis=1).astype(np.float64) + 1
    raise WeakLabelError(f"unknown star rule {rule!r}; options {STAR_RULES}")


def check_rule(rule: Mapping[str, Any] | None) -> dict:
    """``{stars, tie_break, drop}``; all three must be set (Q4, Q5)."""
    rule = dict(rule or {})
    missing = [k for k in ("stars", "tie_break", "drop") if rule.get(k) is None]
    if missing:
        raise WeakLabelError(
            f"data.weak_label_rule is missing {missing}: open questions Q4 (stars: {STAR_RULES}; "
            f"tie_break: {TIE_BREAKS}) and Q5 (drop: keep_all or {{max_distance: x}})."
        )
    if rule["stars"] not in STAR_RULES or rule["tie_break"] not in TIE_BREAKS:
        raise WeakLabelError(f"invalid weak_label_rule {rule}")
    drop = rule["drop"]
    if not (drop == "keep_all" or (isinstance(drop, dict) and set(drop) == {"max_distance"})):
        raise WeakLabelError(f"weak_label_rule.drop must be keep_all or {{max_distance: x}}, got {drop!r}")
    return rule


def choose_verdict(probs: np.ndarray, review_stars: float, rule: Mapping[str, Any]) -> tuple[int | None, dict]:
    """Return (uid of the pseudo verdict or None if dropped, diagnostics). uids = row order = original order."""
    rule = check_rule(rule)
    probs = np.asarray(probs, dtype=np.float64)
    dist = np.abs(predicted_stars(probs, rule["stars"]) - float(review_stars))
    best = float(dist.min())
    candidates = np.flatnonzero(dist == best)
    if rule["tie_break"] == "more_confident" and len(candidates) > 1:
        conf = probs[candidates].max(axis=1)
        candidates = candidates[conf == conf.max()]
    uid = int(candidates.min())  # last resort, and the whole rule for lowest_uid
    info = {"min_distance": best, "n_tied": int((dist == best).sum())}
    drop = rule["drop"]
    if isinstance(drop, dict) and best > float(drop["max_distance"]):
        return None, info | {"dropped": True}
    return uid, info | {"dropped": False}


# ---------------- scoring stage ----------------

class StarScorer:
    """nlptown (or any 5-label classifier): sentence -> p(1..5 stars). Canonical batching, no truncation."""

    def __init__(self, model_name: str, device: str | None = None, max_tokens: int = 512, expected_labels: int = 5):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        if self.model.config.num_labels != expected_labels:
            raise WeakLabelError(f"{model_name} has {self.model.config.num_labels} labels, expected {expected_labels}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(self.device)
        self.max_tokens = max_tokens

    def __call__(self, sentences: Sequence[str], batch_size: int = 128) -> np.ndarray:
        order = sorted(range(len(sentences)), key=lambda i: (len(sentences[i]), sentences[i], i))
        out = np.empty((len(sentences), self.model.config.num_labels), dtype=np.float32)
        with self.torch.no_grad():
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                enc = self.tok([sentences[i] for i in idx], padding=True, truncation=False, return_tensors="pt")
                if enc["input_ids"].shape[1] > self.max_tokens:
                    raise WeakLabelError(f"a sentence has {enc['input_ids'].shape[1]} tokens > {self.max_tokens} "
                                         "(never silently truncated; see open question N13)")
                logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.float()
                out[idx] = self.torch.softmax(logits, dim=-1).cpu().numpy()
        return out


def run_weak_label(cfg: dict, ctx: Any = None) -> dict:
    out_dir = paths.resolve(cfg["data"]["processed_dir"])
    pool_path = out_dir / "weak_pool.parquet"
    if not pool_path.exists():
        raise WeakLabelError(f"No weak pool at {pool_path}: run reserve_split with weak_pool.sampling set (N12).")
    wcfg = cfg["weak_label"]
    pool = pd.read_parquet(pool_path, columns=["review_id", "sentences"])
    shard_dir = out_dir / "weak_labels"
    shard_dir.mkdir(parents=True, exist_ok=True)
    meta_path = shard_dir / "labeller.json"
    params = {"model": wcfg["model"], "max_tokens": wcfg["max_tokens"], "shard_reviews": wcfg["shard_reviews"]}
    if meta_path.exists() and json.loads(meta_path.read_text())["params"] != params:
        raise WeakLabelError(f"{shard_dir} was scored with different settings; use a new processed_dir or remove it.")
    atomic_write_text(meta_path, json.dumps({"params": params, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))

    scorer = None
    size = int(wcfg["shard_reviews"])
    n_shards = (len(pool) + size - 1) // size
    for k in range(n_shards):
        path = shard_dir / f"shard_{k:05d}.parquet"
        if path.exists():
            continue
        scorer = scorer or StarScorer(wcfg["model"], max_tokens=int(wcfg["max_tokens"]))
        part = pool.iloc[k * size:(k + 1) * size]
        flat = [s for sents in part["sentences"] for s in sents]
        probs = scorer(flat, batch_size=int(wcfg["batch_size"]))
        bounds = np.cumsum([0] + [len(s) for s in part["sentences"]])
        rows = [{"review_id": rid, "star_probs": probs[bounds[i]:bounds[i + 1]].tolist()}
                for i, rid in enumerate(part["review_id"])]
        write_parquet(pd.DataFrame(rows), path)
        print(f"[weak_label] shard {k + 1}/{n_shards}", flush=True)
    summary = {"n_reviews": int(len(pool)), "n_shards": n_shards, "model": wcfg["model"]}
    if ctx is not None:
        ctx.write_json("weak_label_summary.json", summary)
    return summary


def load_star_probs(cfg: dict) -> dict[str, np.ndarray]:
    shard_dir = paths.resolve(cfg["data"]["processed_dir"]) / "weak_labels"
    out: dict[str, np.ndarray] = {}
    for path in sorted(shard_dir.glob("shard_*.parquet")):
        for rid, probs in pd.read_parquet(path).itertuples(index=False):
            out[rid] = np.array([np.asarray(p, dtype=np.float64) for p in probs])
    return out
