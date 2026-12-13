"""Verdict scorer: one scalar per sentence, read ONE sentence at a time, no review position. PROTOCOL A, B.

Decided 2026-12-13 (N6): SiEBERT's 2-class sentiment head is dropped. ``AutoModel`` loads only the
RoBERTa encoder from the checkpoint, and a fresh linear layer on the ``<s>`` vector gives the score.
The review-level distribution is the softmax of the scores over the review's sentences.

``score_sentences`` is the ONLY inference path. It batches the sentences in a canonical order that
does not depend on their order in the review (length, then text, then uid). Batching in reading
order would change the padded batch shapes when sentences move, and on a GPU different shapes can
change results in the last bits. That would break the bit-identical shuffle test of protocol B.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from transformers import AutoModel


class VerdictScorer(nn.Module):
    def __init__(self, backbone: str):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(backbone, add_pooling_layer=False)
        except TypeError:  # architectures without a pooler argument
            self.encoder = AutoModel.from_pretrained(backbone)
        self.scorer = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(n_sentences, seq_len) -> (n_sentences,) scores. Rows are independent sentences."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.scorer(hidden[:, 0]).squeeze(-1)


def canonical_order(sentences: Sequence[tuple[int, str]]) -> list[tuple[int, str]]:
    return sorted(sentences, key=lambda us: (len(us[1]), us[1], us[0]))


@torch.no_grad()
def score_sentences(
    model: VerdictScorer,
    tokenizer,
    sentences: Sequence[tuple[int, str]],
    batch_size: int = 64,
    max_tokens: int = 512,
    device: torch.device | str | None = None,
) -> dict[int, float]:
    """Score (uid, text) pairs. Returns {uid: score}. Independent of the order of ``sentences``."""
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    out: dict[int, float] = {}
    ordered = canonical_order(sentences)
    try:
        for start in range(0, len(ordered), batch_size):
            chunk = ordered[start:start + batch_size]
            enc = tokenizer([t for _, t in chunk], padding=True, truncation=False, return_tensors="pt")
            too_long = int(enc["input_ids"].shape[1])
            if too_long > max_tokens:
                raise ValueError(
                    f"A sentence has {too_long} tokens > {max_tokens} (protocol H: every sentence must fit; "
                    "it is never silently truncated)."
                )
            scores = model(enc["input_ids"].to(device), enc["attention_mask"].to(device)).float().cpu()
            for (uid, _), s in zip(chunk, scores.tolist()):
                out[int(uid)] = s
    finally:
        model.train(was_training)
    return out
