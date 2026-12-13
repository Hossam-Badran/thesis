"""Product-grouped splits. PROTOCOL A, B, G.

Stage ``reserve_split`` (decided 2026-12-14, Q3 and N2):
  - reserve ``reserve.n_reviews`` (~1,100) long reviews for annotation, at most ONE per product,
    an EQUAL number per star rating 1-5, with a fixed seed;
  - ``reserve_rank`` interleaves the stars (rank = position_within_star * 5 + star_slot), so every
    prefix of 5k reviews holds exactly k per star: the 500 are ranks 0-499, an expansion the next ranks;
  - EVERY review of a reserved product is excluded from the weak pool (protocol A);
  - the weak pool is drawn from the remaining products only once ``weak_pool.sampling`` is set (N12).

Folds (stage B) and the inner validation split (decided N4: carved from the 4 training folds, product
grouped) are assigned per product. Decided N3: sklearn StratifiedGroupKFold by stars, grouped by
parent_asin. Decided N11: inner validation = 15% of training-fold products (stage B), 5% of weak-pool
products (stage A). The pilot 50 and the ~200 extension are reserve_rank 0-49 and 0-199 (N3).
"""
from __future__ import annotations

import json
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.corpus import load_corpus, read_parquet_meta, write_parquet
from src.invariants import check_product_disjoint
from src.utils import config as C
from src.utils import paths
from src.utils.io import atomic_write_text


class SplitError(RuntimeError):
    pass


# ---------------- reservation ----------------

def reserve(corpus: pd.DataFrame, n_reviews: int, ratings: Sequence[int], seed: int, group_key: str = "parent_asin") -> pd.DataFrame:
    """One review per product, n_reviews / len(ratings) per star, deterministic given (corpus, seed)."""
    ratings = [int(r) for r in ratings]
    if n_reviews % len(ratings):
        raise SplitError(f"reserve.n_reviews={n_reviews} must be divisible by {len(ratings)} star levels")
    per_star = n_reviews // len(ratings)
    rng = np.random.default_rng(seed)
    df = corpus.assign(_star=corpus["rating"].round().astype(int))
    df = df[df["_star"].isin(ratings)].sort_values([group_key, "review_id"], kind="mergesort")
    products_by_star = {s: sorted(df.loc[df["_star"] == s, group_key].unique()) for s in ratings}
    # scarcest star first, so a product that several stars could use goes where it is needed most
    order = sorted(ratings, key=lambda s: (len(products_by_star[s]), s))
    used: set[str] = set()
    picked = []
    for star in order:
        available = [p for p in products_by_star[star] if p not in used]
        if len(available) < per_star:
            raise SplitError(f"only {len(available)} unused products have a {star}-star long review; need {per_star}")
        chosen = rng.choice(np.array(available, dtype=object), size=per_star, replace=False)
        for position, product in enumerate(chosen):
            candidates = df[(df[group_key] == product) & (df["_star"] == star)]
            row = candidates.iloc[int(rng.integers(len(candidates)))]
            picked.append({"review_id": row["review_id"], "star_stratum": star, "position_in_star": position})
        used.update(chosen.tolist())
    slot = {s: i for i, s in enumerate(ratings)}
    out = pd.DataFrame(picked)
    out["reserve_rank"] = out["position_in_star"] * len(ratings) + out["star_stratum"].map(slot)
    out = out.merge(corpus, on="review_id", how="left").sort_values("reserve_rank").drop(columns=["position_in_star"])
    assert out[group_key].is_unique and len(out) == n_reviews
    return out.reset_index(drop=True)


def draw_weak_pool(eligible: pd.DataFrame, n_reviews: int, sampling: str, seed: int,
                   group_key: str = "parent_asin") -> tuple[pd.DataFrame, dict]:
    """Draw the weak pool. Decided N12: ``stratified_rating`` (n/5 per star; a star level that runs short
    is taken whole and its shortfall reported, not made up from other stars). Returns (pool, report)."""
    rng = np.random.default_rng(seed)
    report: dict[str, Any] = {"sampling": sampling, "requested": int(n_reviews)}
    eligible = eligible.sort_values("review_id", kind="mergesort").reset_index(drop=True)
    if sampling == "uniform":
        idx = rng.choice(len(eligible), size=min(n_reviews, len(eligible)), replace=False)
    elif sampling == "one_per_product":
        firsts = eligible.groupby(group_key, sort=True).apply(lambda g: g.index[int(rng.integers(len(g)))], include_groups=False)
        idx = rng.choice(firsts.to_numpy(), size=min(n_reviews, len(firsts)), replace=False)
    elif sampling == "stratified_rating":
        if n_reviews % 5:
            raise SplitError(f"weak_pool.n_reviews={n_reviews} must be divisible by 5 for stratified_rating")
        stars = eligible["rating"].round().astype(int)
        per = n_reviews // 5
        parts, per_star = [], {}
        for s in range(1, 6):
            members = np.flatnonzero(stars == s)
            take = min(per, len(members))
            parts.append(rng.choice(members, size=take, replace=False))
            per_star[str(s)] = {"target": per, "available": int(len(members)), "drawn": int(take), "shortfall": int(per - take)}
        idx = np.concatenate(parts)
        report["per_star"] = per_star
        report["total_shortfall"] = int(sum(v["shortfall"] for v in per_star.values()))
    else:
        raise SplitError(f"unknown weak_pool.sampling {sampling!r}")
    if sampling != "stratified_rating" and len(idx) < n_reviews:
        raise SplitError(f"weak pool: only {len(idx)} reviews available for {n_reviews} requested ({sampling})")
    report["drawn"] = int(len(idx))
    return eligible.iloc[np.sort(idx)].reset_index(drop=True), report


def run_reserve_split(cfg: dict, ctx: Any = None) -> dict:
    group_key = cfg["data"]["group_key"]
    out_dir = paths.resolve(cfg["data"]["processed_dir"])
    corpus = load_corpus(cfg)
    rcfg, wcfg = cfg["reserve"], cfg["weak_pool"]
    if int(rcfg.get("per_product", 1)) != 1:
        raise SplitError("reserve.per_product must be 1 (decided Q3/N2)")

    reserve_path = out_dir / "human_reserve.parquet"
    params = {"reserve": rcfg, "group_key": group_key}
    if reserve_path.exists():
        if read_parquet_meta(reserve_path).get("params") != params:
            raise SplitError(f"{reserve_path} exists with different reserve parameters; refusing to overwrite. "
                             "Annotation may already have started from it.")
        reserved = pd.read_parquet(reserve_path)
        print(f"[reserve_split] reusing {reserve_path}")
    else:
        reserved = reserve(corpus, int(rcfg["n_reviews"]), rcfg["ratings"], int(rcfg["seed"]), group_key)
        write_parquet(reserved, reserve_path, {"params": params, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")})

    reserved_products = set(reserved[group_key])
    eligible = corpus[~corpus[group_key].isin(reserved_products)]
    manifest: dict[str, Any] = {
        "reserve": {"n_reviews": len(reserved), "n_products": len(reserved_products), "seed": rcfg["seed"],
                    "by_star": {str(k): int(v) for k, v in reserved["star_stratum"].value_counts().sort_index().items()},
                    "first_500_by_star": {str(k): int(v) for k, v in
                                          reserved.loc[reserved["reserve_rank"] < 500, "star_stratum"].value_counts().sort_index().items()}},
        "weak_eligible": {"n_reviews": int(len(eligible)), "n_products": int(eligible[group_key].nunique()),
                          "excluded_reviews_of_reserved_products": int(len(corpus) - len(eligible))},
        "weak_pool": None,
    }
    if wcfg.get("sampling") is None:
        print("[reserve_split] weak_pool.sampling is not set (open question N12): the weak pool is NOT drawn yet.")
    else:
        pool, pool_report = draw_weak_pool(eligible, int(wcfg["n_reviews"]), wcfg["sampling"], int(wcfg["seed"]), group_key)
        check_product_disjoint(set(pool[group_key]), [reserved_products])
        write_parquet(pool, out_dir / "weak_pool.parquet", {"params": {"weak_pool": wcfg, "group_key": group_key}})
        manifest["weak_pool"] = {"n_reviews": int(len(pool)), "n_products": int(pool[group_key].nunique()),
                                 "seed": wcfg["seed"], **pool_report}
    check_product_disjoint(set(eligible[group_key]), [reserved_products])
    manifest["products"] = {"reserved": sorted(reserved_products)}
    atomic_write_text(out_dir / "split_manifest.json", json.dumps(manifest, indent=2))
    summary = {k: v for k, v in manifest.items() if k != "products"}
    if ctx is not None:
        ctx.write_json("split_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return manifest


# ---------------- folds and inner validation (stage B) ----------------

FOLD_STRATEGIES = ("group_kfold", "stratified_group_kfold")


def assign_folds(products: Sequence[str], n_folds: int, seed: int, strategy: str | None,
                 strata: Mapping[str, Any] | None = None) -> dict[str, int]:
    """product -> fold. ``strategy`` is open question N3, so None is refused."""
    if strategy is None:
        raise SplitError("data.fold_strategy is not set: open question N3 (group_kfold or stratified_group_kfold).")
    uniq = sorted(set(products))
    if len(uniq) < n_folds:
        raise SplitError(f"{len(uniq)} products cannot fill {n_folds} folds")
    rng = np.random.default_rng(seed)
    if strategy == "group_kfold":
        order = rng.permutation(len(uniq))
        return {uniq[j]: int(i % n_folds) for i, j in enumerate(order)}
    if strategy == "stratified_group_kfold":
        from sklearn.model_selection import StratifiedGroupKFold

        if strata is None:
            raise SplitError("stratified_group_kfold needs a stratum per product")
        y = np.array([str(strata[p]) for p in uniq])
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        out: dict[str, int] = {}
        for fold, (_, test_idx) in enumerate(splitter.split(np.zeros(len(uniq)), y, groups=np.array(uniq))):
            for i in test_idx:
                out[uniq[i]] = fold
        return out
    raise SplitError(f"unknown fold strategy {strategy!r}; options {FOLD_STRATEGIES}")


def inner_val_products(train_products: Sequence[str], fraction: float | None, seed: int) -> set[str]:
    """Decided N4: product-grouped validation carved from the training folds. Size is open (N11)."""
    if fraction is None:
        raise SplitError("data.inner_val.fraction is not set: open question N11.")
    if not 0 < fraction < 1:
        raise SplitError(f"inner_val.fraction must be in (0, 1), got {fraction}")
    uniq = sorted(set(train_products))
    n_val = max(1, int(round(fraction * len(uniq))))
    rng = np.random.default_rng(seed)
    return {uniq[i] for i in rng.choice(len(uniq), size=n_val, replace=False)}


def cv_round(fold_of: Mapping[str, int], test_fold: int, val_fraction: float | None, seed: int) -> dict[str, set[str]]:
    """Products of one CV round: train / val (inner, from the training folds) / test (held-out fold)."""
    test = {p for p, f in fold_of.items() if f == test_fold}
    rest = sorted(p for p, f in fold_of.items() if f != test_fold)
    val = inner_val_products(rest, val_fraction, seed + test_fold)
    split = {"train": set(rest) - val, "val": val, "test": test}
    check_product_disjoint(set(), [split["test"]], [split])
    return split
