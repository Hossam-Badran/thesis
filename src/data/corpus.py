"""Stage ``prepare``: raw Video_Games jsonl -> de-duplicated, segmented corpus of long reviews. PROTOCOL A, H.

Filters, in this order, with the count after each (``filter_counts.json``):
  1. unparseable JSON lines
  2. empty text
  3. exact text duplicates after lowercasing + whitespace normalisation, keep the earliest by
     timestamp (ties: earliest raw line)                                    -- decided Q2
  4. repeat reviews by the same user_id on the same parent_asin, keep the earliest  -- decided Q2
  5. fewer than ``data.min_sentences`` sentences (pySBD, <br> -> newline, newlines are boundaries) -- Q1
  6. a sentence longer than ``data.max_sentence_tokens.max_tokens`` under its tokenizer (SiEBERT,
     special tokens counted); excluded review ids go to excluded_long_sentence.json -- decided N13
The title is never segmented or counted; it is stored as metadata only (decided N1).

Pass 1 (``scan.parquet``) reads every line once and keeps only numbers and 64-bit hashes, so the
de-duplication is global and cheap. Pass 2 segments the de-duplicated reviews in parallel, in shards
of raw lines (``segments/shard_*.parquet``); a finished shard is never redone. The final corpus,
``kept_vs_discarded.json`` (protocol H) and a per-sentence token audit are assembled at the end.

Everything lands in ``data.processed_dir``. Its ``prepare_manifest.json`` records the data config;
re-running with a different data config into the same directory is refused.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd

from src.data.segment import normalise_for_dedup, segment, segmenter_info
from src.utils import config as C
from src.utils import paths
from src.utils.io import atomic_write, atomic_write_text

PREPARE_DATA_KEYS = ("raw_file", "min_sentences", "segmenter", "include_title", "dedup", "review_id", "max_sentence_tokens")
DEDUP_RULES = ["text_lower_ws_keep_earliest", "user_product_keep_earliest"]
META_FIELDS = ("parent_asin", "asin", "user_id", "timestamp", "rating", "title", "helpful_vote", "verified_purchase")


class PrepareError(RuntimeError):
    pass


# ---------------- small helpers ----------------

def make_review_id(user_id: str, asin: str, parent_asin: str, timestamp: int) -> str:
    """N5 proposal (still open): sha1(user_id|asin|parent_asin|timestamp)[:16]."""
    return hashlib.sha1(f"{user_id}|{asin}|{parent_asin}|{int(timestamp)}".encode()).hexdigest()[:16]


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


def write_parquet(df: pd.DataFrame, path: Path, metadata: dict | None = None) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(df, preserve_index=False)
    if metadata:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"thesis": json.dumps(metadata).encode()})
    atomic_write(path, lambda tmp: pq.write_table(table, tmp))


def read_parquet_meta(path: Path) -> dict:
    import pyarrow.parquet as pq

    raw = (pq.read_schema(path).metadata or {}).get(b"thesis")
    return json.loads(raw) if raw else {}


def _data_view(cfg: dict) -> dict:
    data = cfg["data"]
    return {k: data.get(k) for k in PREPARE_DATA_KEYS}


def check_config(cfg: dict) -> None:
    data = cfg["data"]
    if data.get("include_title"):
        raise PrepareError("data.include_title must be false (decided N1: the title is metadata only).")
    if list(data.get("dedup") or []) != DEDUP_RULES:
        raise PrepareError(f"data.dedup must be {DEDUP_RULES} (decided Q2).")
    if data.get("review_id") != "sha1_user_asin_parent_ts":
        raise PrepareError("data.review_id: only sha1_user_asin_parent_ts is implemented.")
    tok_cfg = data.get("max_sentence_tokens") or {}
    if not tok_cfg.get("tokenizer") or not tok_cfg.get("max_tokens"):
        raise PrepareError("data.max_sentence_tokens needs a tokenizer and max_tokens (decided N13).")
    seg_cfg = data.get("segmenter") or {}
    info = segmenter_info()
    if seg_cfg.get("name") != info["name"] or str(seg_cfg.get("version")) != info["version"]:
        raise PrepareError(
            f"Segmenter mismatch: config wants {seg_cfg}, installed is {info['name']} {info['version']}. "
            "Install the pinned version (requirements.txt)."
        )


def _guard_manifest(out_dir: Path, cfg: dict) -> None:
    """Refuse to mix two data configs in one processed_dir."""
    manifest = out_dir / "prepare_manifest.json"
    view = _data_view(cfg)
    if manifest.exists():
        old = json.loads(manifest.read_text())["data"]
        if old != view:
            changes = C.diff({"data": old}, {"data": view}, excluded=())
            raise PrepareError(
                f"{out_dir} was prepared with a different data config:\n  " + "\n  ".join(changes)
                + "\nUse a new data.processed_dir (e.g. ..._v2)."
            )
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(manifest, json.dumps({"data": view, "segmenter": segmenter_info(),
                                            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2))


# ---------------- pass 1: scan ----------------

def scan(raw_path: Path) -> tuple[pd.DataFrame, dict]:
    """One row per parseable line with non-empty text: numbers and hashes only."""
    cols: dict[str, list] = {k: [] for k in ("raw_line", "timestamp", "rating", "text_hash", "up_hash",
                                             "n_chars", "helpful_vote", "verified_purchase")}
    sha = hashlib.sha256()
    n_lines = parse_errors = empty = 0
    with open(raw_path, "rb") as f:
        for line_no, raw in enumerate(f):
            sha.update(raw)
            n_lines += 1
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                parse_errors += 1
                continue
            text = d.get("text") or ""
            if not text.strip():
                empty += 1
                continue
            cols["raw_line"].append(line_no)
            cols["timestamp"].append(int(d.get("timestamp") or 0))
            cols["rating"].append(float(d.get("rating") or 0))
            cols["text_hash"].append(h64(normalise_for_dedup(text)))
            cols["up_hash"].append(h64(f"{d.get('user_id')}|{d.get('parent_asin')}"))
            cols["n_chars"].append(len(text))
            cols["helpful_vote"].append(int(d.get("helpful_vote") or 0))
            cols["verified_purchase"].append(bool(d.get("verified_purchase")))
    df = pd.DataFrame(cols)
    info = {"raw_lines": n_lines, "parse_errors": parse_errors, "empty_text": empty,
            "raw_sha256": sha.hexdigest(), "raw_bytes": raw_path.stat().st_size}
    return df, info


def dedup(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Q2: text duplicates first, then user+product repeats; earliest (timestamp, raw_line) wins."""
    ordered = df.sort_values(["timestamp", "raw_line"], kind="mergesort")
    after_text = ordered.drop_duplicates("text_hash", keep="first")
    after_up = after_text.drop_duplicates("up_hash", keep="first")
    counts = {
        "dropped_text_duplicates": len(ordered) - len(after_text),
        "after_text_dedup": len(after_text),
        "dropped_user_product_repeats": len(after_text) - len(after_up),
        "after_user_product_dedup": len(after_up),
    }
    return after_up.sort_values("raw_line"), counts


# ---------------- pass 2: segmentation ----------------

def _seg_worker(task: tuple[int, list[tuple[int, bytes]]]) -> list[dict[str, Any]]:
    min_sentences, items = task
    out = []
    for line_no, raw in items:
        d = json.loads(raw)
        sents = segment(d["text"])
        rec: dict[str, Any] = {"raw_line": line_no, "n_sentences": len(sents)}
        if len(sents) >= min_sentences:
            rec.update({k: d.get(k) for k in META_FIELDS})
            rec["sentences"] = sents
        out.append(rec)
    return out


def _iter_shards(raw_path: Path, keep: np.ndarray, shard_lines: int) -> Iterator[tuple[int, list[tuple[int, bytes]]]]:
    """Yield (shard index, [(line_no, raw bytes) of kept lines]) for consecutive ranges of raw lines."""
    shard, items = 0, []
    with open(raw_path, "rb") as f:
        for line_no, raw in enumerate(f):
            if line_no // shard_lines != shard:
                yield shard, items
                shard, items = line_no // shard_lines, []
            if line_no < len(keep) and keep[line_no]:
                items.append((line_no, raw))
    yield shard, items


def _shard_df(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=["raw_line", "n_sentences", *META_FIELDS, "sentences"])
    for col in ("title", "parent_asin", "asin", "user_id"):
        df[col] = df[col].astype("object")
    # short reviews carry no metadata (nulls): keep integer columns integer, not float
    for col in ("timestamp", "helpful_vote"):
        df[col] = df[col].astype("Int64")
    df["verified_purchase"] = df["verified_purchase"].astype("boolean")
    df["rating"] = df["rating"].astype("Float64")
    return df


def segment_shards(raw_path: Path, kept_lines: Iterable[int], n_raw_lines: int, out_dir: Path, cfg: dict) -> list[Path]:
    pcfg = cfg.get("prepare", {}) or {}
    shard_lines = int(pcfg.get("shard_lines", 200_000))
    task_reviews = int(pcfg.get("task_reviews", 500))
    workers = pcfg.get("workers")
    workers = max(1, (os.cpu_count() or 2) - 1) if workers is None else int(workers)
    min_sentences = int(cfg["data"]["min_sentences"])

    keep = np.zeros(n_raw_lines, dtype=bool)
    keep[np.fromiter(kept_lines, dtype=np.int64)] = True
    shard_dir = out_dir / "segments"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (n_raw_lines + shard_lines - 1) // shard_lines
    done = {p.name for p in shard_dir.glob("shard_*.parquet")}
    pool = mp.get_context("spawn").Pool(workers) if workers > 0 else None
    try:
        for shard, items in _iter_shards(raw_path, keep, shard_lines):
            name = f"shard_{shard:05d}.parquet"
            if name in done:
                continue
            tasks = [(min_sentences, items[i:i + task_reviews]) for i in range(0, len(items), task_reviews)]
            results = pool.map(_seg_worker, tasks) if pool else [_seg_worker(t) for t in tasks]
            write_parquet(_shard_df([r for chunk in results for r in chunk]), shard_dir / name)
            print(f"[prepare] segmented shard {shard + 1}/{n_shards} ({len(items)} reviews)", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    return sorted(shard_dir.glob("shard_*.parquet"))


# ---------------- assembly ----------------

def token_audit(sentences: pd.Series, tokenizer_name: str, batch: int = 50_000) -> np.ndarray:
    """Max tokens (incl. special tokens) of any sentence, per review, under ``tokenizer_name``."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    flat = [s for sents in sentences for s in sents]
    owner = np.repeat(np.arange(len(sentences)), [len(s) for s in sentences])
    lengths = np.empty(len(flat), dtype=np.int64)
    for i in range(0, len(flat), batch):
        enc = tok(flat[i:i + batch], add_special_tokens=True, truncation=False)["input_ids"]
        lengths[i:i + batch] = [len(x) for x in enc]
    out = np.zeros(len(sentences), dtype=np.int64)
    np.maximum.at(out, owner, lengths)
    return out


def _group_stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n": 0}
    years = pd.to_datetime(df["timestamp"], unit="ms").dt.year
    rating_share = df["rating"].round().astype(int).value_counts(normalize=True).sort_index()
    return {
        "n": int(len(df)),
        "rating_mean": float(df["rating"].mean()),
        "rating_share": {str(k): round(float(v), 4) for k, v in rating_share.items()},
        "n_chars_mean": float(df["n_chars"].mean()),
        "n_chars_median": float(df["n_chars"].median()),
        "helpful_vote_mean": float(df["helpful_vote"].mean()),
        "helpful_vote_share_nonzero": float((df["helpful_vote"] > 0).mean()),
        "verified_share": float(df["verified_purchase"].mean()),
        "year_median": float(years.median()),
        "year_range": [int(years.min()), int(years.max())],
    }


def run_prepare(cfg: dict, ctx: Any = None) -> dict:
    check_config(cfg)
    raw_path = paths.resolve(cfg["data"]["raw_file"])
    out_dir = paths.resolve(cfg["data"]["processed_dir"])
    if not raw_path.exists():
        raise PrepareError(f"Raw file not found: {raw_path}")
    _guard_manifest(out_dir, cfg)
    min_sentences = int(cfg["data"]["min_sentences"])

    scan_path = out_dir / "scan.parquet"
    if scan_path.exists():
        scanned, scan_info = pd.read_parquet(scan_path), read_parquet_meta(scan_path)
        print(f"[prepare] reusing {scan_path}")
    else:
        t0 = time.time()
        scanned, scan_info = scan(raw_path)
        write_parquet(scanned, scan_path, scan_info)
        print(f"[prepare] scanned {scan_info['raw_lines']} lines in {time.time() - t0:.0f}s", flush=True)

    deduped, dedup_counts = dedup(scanned)
    shards = segment_shards(raw_path, deduped["raw_line"].tolist(), scan_info["raw_lines"], out_dir, cfg)
    seg = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    n_by_line = seg.set_index("raw_line")["n_sentences"]
    missing = set(deduped["raw_line"]) - set(n_by_line.index)
    if missing:
        raise PrepareError(f"{len(missing)} de-duplicated reviews have no segmentation result (corrupt shard?)")

    long_reviews = seg[seg["n_sentences"] >= min_sentences].copy()
    long_reviews = long_reviews.astype({"timestamp": "int64", "helpful_vote": "int64", "verified_purchase": bool, "rating": "float64"})
    long_reviews["review_id"] = [make_review_id(u, a, p, t) for u, a, p, t in
                                 zip(long_reviews["user_id"], long_reviews["asin"], long_reviews["parent_asin"], long_reviews["timestamp"])]
    if long_reviews["review_id"].duplicated().any():
        raise PrepareError("review_id collision in the corpus")
    tok_cfg = cfg["data"]["max_sentence_tokens"]
    max_tokens = int(tok_cfg["max_tokens"])
    long_reviews["max_sentence_tokens"] = token_audit(long_reviews["sentences"], tok_cfg["tokenizer"])
    too_long = long_reviews["max_sentence_tokens"] > max_tokens
    excluded = long_reviews.loc[too_long, ["review_id", "raw_line", "parent_asin", "rating", "n_sentences", "max_sentence_tokens"]]
    corpus = long_reviews[~too_long].sort_values("raw_line")[
        ["review_id", "raw_line", "parent_asin", "asin", "user_id", "timestamp", "rating", "title", "helpful_vote",
         "verified_purchase", "n_sentences", "sentences", "max_sentence_tokens"]]

    counts = {
        "raw_lines": scan_info["raw_lines"],
        "dropped_parse_errors": scan_info["parse_errors"],
        "dropped_empty_text": scan_info["empty_text"],
        "after_nonempty": int(len(scanned)),
        **dedup_counts,
        f"dropped_below_{min_sentences}_sentences": int(len(deduped) - len(long_reviews)),
        f"after_min_{min_sentences}_sentences": int(len(long_reviews)),
        f"dropped_sentence_over_{max_tokens}_tokens": int(too_long.sum()),
        "final_reviews": int(len(corpus)),
        "final_products": int(corpus["parent_asin"].nunique()),
        "final_by_rating": {str(int(k)): int(v) for k, v in corpus["rating"].value_counts().sort_index().items()},
    }
    counts["sentence_token_filter"] = {"tokenizer": tok_cfg["tokenizer"], "max_tokens": max_tokens, "special_tokens_counted": True}

    deduped = deduped.assign(n_sentences=deduped["raw_line"].map(n_by_line).astype(int))
    kept_mask = deduped["raw_line"].isin(set(corpus["raw_line"]))
    short_mask = deduped["n_sentences"] < min_sentences
    comparison = {
        "kept": _group_stats(deduped[kept_mask]),
        f"discarded_below_{min_sentences}_sentences": _group_stats(deduped[short_mask]),
        f"discarded_sentence_over_{max_tokens}_tokens": _group_stats(deduped[~kept_mask & ~short_mask]),
        "kept_n_sentences": {q: float(corpus["n_sentences"].quantile(float(q))) for q in ("0.5", "0.9", "0.99")}
        | {"max": int(corpus["n_sentences"].max()) if len(corpus) else 0},
    }
    meta = {"segmenter": segmenter_info(), "data": _data_view(cfg), "raw_sha256": scan_info["raw_sha256"],
            "raw_bytes": scan_info["raw_bytes"], "counts": counts, "title_is_model_input": False,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_parquet(corpus, out_dir / "corpus.parquet", meta)
    atomic_write_text(out_dir / "corpus_meta.json", json.dumps(meta, indent=2))
    atomic_write_text(out_dir / "filter_counts.json", json.dumps(counts, indent=2))
    atomic_write_text(out_dir / "kept_vs_discarded.json", json.dumps(comparison, indent=2))
    atomic_write_text(out_dir / "excluded_long_sentence.json", excluded.to_json(orient="records", indent=2))
    if ctx is not None:
        ctx.write_json("filter_counts.json", counts)
        ctx.write_json("kept_vs_discarded.json", comparison)
    print(json.dumps(counts, indent=2))
    return counts


def load_corpus(cfg: dict) -> pd.DataFrame:
    path = paths.resolve(cfg["data"]["processed_dir"]) / "corpus.parquet"
    if not path.exists():
        raise PrepareError(f"No corpus at {path}: run the prepare stage first.")
    meta = read_parquet_meta(path)
    if meta.get("data") != _data_view(cfg):
        raise PrepareError(f"{path} was built with a different data config; check data.processed_dir.")
    return pd.read_parquet(path)
