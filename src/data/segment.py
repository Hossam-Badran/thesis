"""Review -> sentences, the per-sentence record, and the movement operation. PROTOCOL A, C, E.

A review is segmented ONCE (``segment``) and stored as a list of sentences. Each sentence keeps a
``uid`` = its index in the original review, which never changes. Its *current* ``index`` changes
when sentences are moved. Movement operates on the stored list only and never re-runs the splitter
(protocol C), so segmentation cannot cause a spurious flip.
"""
from __future__ import annotations

import functools
import importlib.metadata
import random
import re
import warnings
from dataclasses import dataclass, replace
from typing import Any, Iterable

# ---------------- segmentation (decided 2026-12-14, Q1) ----------------
# pySBD, English, clean=False (the text is not rewritten). Before segmenting, <br> tags become
# newlines, and every newline is a hard sentence boundary: each line is segmented on its own.
# Every returned sentence is stripped; empty pieces are dropped.

SEGMENTER_NAME = "pysbd"
SEGMENTER_LANGUAGE = "en"
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_NEWLINES = re.compile(r"\r\n|\r|\n")


@functools.lru_cache(maxsize=1)
def _segmenter():
    with warnings.catch_warnings():  # pySBD 0.3.4 has invalid escape sequences (harmless SyntaxWarnings on 3.12)
        warnings.simplefilter("ignore", SyntaxWarning)
        import pysbd
    return pysbd.Segmenter(language=SEGMENTER_LANGUAGE, clean=False)


def segmenter_info() -> dict[str, Any]:
    """Written into the corpus metadata, so every corpus records exactly how it was split."""
    return {
        "name": SEGMENTER_NAME,
        "version": importlib.metadata.version("pysbd"),
        "language": SEGMENTER_LANGUAGE,
        "clean": False,
        "br_to_newline": True,
        "newline_is_boundary": True,
        "strip_and_drop_empty": True,
    }


def br_to_newline(text: str) -> str:
    return _BR.sub("\n", text)


def segment(text: str) -> list[str]:
    """Split a review TEXT (never the title, decided N1) into sentences with the study's one segmenter."""
    out: list[str] = []
    for line in _NEWLINES.split(br_to_newline(text)):
        if not line.strip():
            continue
        for piece in _segmenter().segment(line):
            piece = piece.strip()
            if piece:
                out.append(piece)
    return out


def normalise_for_dedup(text: str) -> str:
    """Q2: lowercase + whitespace normalisation (runs of whitespace -> one space, stripped).
    <br> tags count as whitespace here, so the same text with and without <br> is a duplicate."""
    return " ".join(br_to_newline(text).lower().split())


@dataclass(frozen=True)
class Sentence:
    uid: int  # index in the ORIGINAL review; stable under movement
    text: str


@dataclass(frozen=True)
class Review:
    review_id: str
    parent_asin: str
    rating: float
    sentences: tuple[Sentence, ...]
    verdict_uid: int | None  # None = annotated "none"
    provenance: str | None = None  # source of the verdict label: human / weak_nlptown / llm

    # ---- construction ----
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Review":
        """From a stored record whose ``sentences`` are in ORIGINAL order (uid = position)."""
        v = d.get("verdict_index")
        if v is not None and not isinstance(v, str) and v != v:  # NaN from a parquet/CSV column
            v = None
        return cls(
            review_id=str(d["review_id"]),
            parent_asin=str(d["parent_asin"]),
            rating=d["rating"],
            sentences=tuple(Sentence(i, t) for i, t in enumerate(d["sentences"])),
            verdict_uid=None if v is None or v == "none" else int(v),
            provenance=d.get("provenance"),
        )

    # ---- views ----
    @property
    def n_sentences(self) -> int:
        return len(self.sentences)

    @property
    def uids(self) -> list[int]:
        return [s.uid for s in self.sentences]

    def index_of(self, uid: int) -> int:
        for i, s in enumerate(self.sentences):
            if s.uid == uid:
                return i
        raise KeyError(f"{self.review_id}: no sentence with uid {uid}")

    @property
    def verdict_index(self) -> int | None:
        """CURRENT position of the verdict sentence (None for 'none')."""
        return None if self.verdict_uid is None else self.index_of(self.verdict_uid)

    def sentence_records(self) -> list[dict[str, Any]]:
        """One record per sentence with everything the analyses slice on."""
        n = self.n_sentences
        v_idx = self.verdict_index
        return [
            {
                "review_id": self.review_id,
                "parent_asin": self.parent_asin,
                "rating": self.rating,
                "uid": s.uid,
                "index": i,
                "rel_pos": i / n,
                "n_sentences": n,
                "text": s.text,
                "is_verdict": s.uid == self.verdict_uid,
                "verdict_index": v_idx if v_idx is not None else "none",
                "verdict_uid": self.verdict_uid if self.verdict_uid is not None else "none",
            }
            for i, s in enumerate(self.sentences)
        ]


# ---------------- movement (protocol C/E): permutations of the stored list only ----------------

def move(review: Review, uid: int, to_index: int) -> Review:
    """Move the sentence ``uid`` so that it ends up at position ``to_index`` (0..n-1) of the new list.

    Everything else keeps its relative order. The splitter is never called.
    """
    n = review.n_sentences
    if not 0 <= to_index < n:
        raise IndexError(f"to_index {to_index} out of range for {n} sentences")
    sents = list(review.sentences)
    s = sents.pop(review.index_of(uid))
    sents.insert(to_index, s)
    return replace(review, sentences=tuple(sents))


def target_index(n: int, target: str, middle_rule: str | None = None) -> int:
    """Final position for the movement targets of protocol E."""
    if target == "start":
        return 0
    if target == "end":
        return n - 1
    if target == "middle":
        raise NotImplementedError(
            "Middle index for even/odd sentence counts not decided: docs/OPEN_QUESTIONS.md Q12."
        )
    raise ValueError(f"unknown movement target {target!r}")


def move_to(review: Review, uid: int, target: str, middle_rule: str | None = None) -> Review:
    return move(review, uid, target_index(review.n_sentences, target, middle_rule))


def permute(review: Review, order: Iterable[int]) -> Review:
    """Reorder by a list of CURRENT indices (used by the protocol B shuffle test)."""
    order = list(order)
    if sorted(order) != list(range(review.n_sentences)):
        raise ValueError("order must be a permutation of range(n_sentences)")
    return replace(review, sentences=tuple(review.sentences[i] for i in order))


def shuffle(review: Review, rng: random.Random) -> Review:
    order = list(range(review.n_sentences))
    rng.shuffle(order)
    return permute(review, order)
