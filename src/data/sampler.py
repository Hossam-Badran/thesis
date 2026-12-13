"""Resumable sampler: one fixed permutation per (seed, epoch), plus a saved position inside it.

The position is advanced by the TRAINING LOOP (``advance(n)`` after each micro-batch it has actually
trained on), not by iteration. A DataLoader prefetches ahead of training, so the number of indices
handed out is not the number of examples trained on. On resume, iteration restarts from the saved
position, so no example is repeated or skipped.

Two rules for an exact resume (both enforced by tests/test_checkpoint.py):
1. Building a DataLoader iterator draws a seed from the GLOBAL torch RNG unless the loader has its own
   generator. Always pass ``generator=loader_generator(seed)``, so loaders never shift dropout masks.
2. If the sampler is exhausted (the checkpoint fell on an epoch end), move to the next epoch before
   building a loader, so a resumed run does not create an extra empty iterator.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Sampler


class ResumableSampler(Sampler[int]):
    def __init__(self, n: int, seed: int, shuffle: bool = True):
        self.n = int(n)
        self.seed = int(seed)
        self.shuffle = shuffle
        self.epoch = 0
        self.position = 0

    def permutation(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.n)
        return np.random.default_rng([self.seed, epoch]).permutation(self.n)

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            self.epoch, self.position = int(epoch), 0

    def advance(self, n_examples: int) -> None:
        self.position = min(self.n, self.position + int(n_examples))

    @property
    def exhausted(self) -> bool:
        return self.position >= self.n

    def __iter__(self) -> Iterator[int]:
        perm = self.permutation(self.epoch)
        return iter(perm[self.position:].tolist())

    def __len__(self) -> int:
        return self.n - self.position

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "position": self.position, "seed": self.seed, "n": self.n, "shuffle": self.shuffle}

    def load_state_dict(self, state: dict) -> None:
        if state["n"] != self.n or state["seed"] != self.seed or state.get("shuffle", True) != self.shuffle:
            raise ValueError(
                f"Sampler mismatch on resume: saved n={state['n']} seed={state['seed']}, "
                f"now n={self.n} seed={self.seed}. The dataset or seed changed."
            )
        self.epoch, self.position = int(state["epoch"]), int(state["position"])


def loader_generator(seed: int) -> torch.Generator:
    """A private generator for DataLoader, so creating iterators never consumes the global torch RNG."""
    return torch.Generator().manual_seed(int(seed))
