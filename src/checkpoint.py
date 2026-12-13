"""Checkpoints that actually resume.

Contents (``build_state``): model, optimizer, scheduler, AMP scaler, global_step, epoch, samples_seen,
sampler position, python/numpy/torch(/cuda/mps) RNG states, resolved config + its hash, best metric,
W&B id, git sha, time.

Files in ``<root>/<run_name>/``:
    step_00001200.pt   full state; the newest ``checkpoint.keep_last_k`` are kept
    last.pt            full state of the newest save (hard link to the step file where possible)
    best.pt            model weights + metadata only (used for init_from and evaluation)

Every file is written atomically (``.tmp`` then ``os.replace``), first under LOCAL_RUN_ROOT, then
copied to RUN_ROOT (Drive on Colab). On the laptop the two are the same and nothing is copied.

``--resume auto``: resume from the newest ``last.pt`` found locally or on Drive (by global_step).
``--resume never``: refuse if the run already has a checkpoint, so a run is never silently restarted.
A config-hash mismatch refuses to resume unless ``force=True`` (``--force-resume``).
"""
from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from src.utils import config as config_lib
from src.utils import paths
from src.utils.io import atomic_write, tmp_path
from src.utils.logging import git_sha
from src.utils.seeding import get_rng_state, set_rng_state

FORMAT_VERSION = 1
LAST, BEST = "last.pt", "best.pt"
_STEP_RE = re.compile(r"^step_(\d{8})\.pt$")


class CheckpointError(RuntimeError):
    pass


class ConfigMismatchError(CheckpointError):
    pass


def step_name(step: int) -> str:
    return f"step_{step:08d}.pt"


def _torch_save_atomic(obj: Any, path: Path) -> None:
    atomic_write(path, lambda tmp: torch.save(obj, tmp))


def _link_or_copy_atomic(src: Path, dst: Path) -> None:
    """Make ``dst`` a copy of ``src`` atomically; hard link when the filesystem allows it (no extra bytes)."""
    tmp = tmp_path(dst)
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:  # e.g. Google Drive FUSE has no hard links
        shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def load_file(path: str | Path, mmap: bool = False) -> dict:
    # weights_only=False: our checkpoints hold RNG states and optimizer objects. Only ever load our own files.
    return torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)


def peek_step(path: Path) -> int | None:
    """global_step of a checkpoint without reading its tensors; None if unreadable."""
    try:
        return int(load_file(path, mmap=True)["global_step"])
    except Exception:
        return None


class CheckpointManager:
    def __init__(self, cfg: dict, local_root: Path | None = None, remote_root: Path | None = None):
        run_name = cfg.get("run_name")
        if not run_name:
            raise CheckpointError("run_name is required (--set run_name=...)")
        self.cfg = cfg
        self.cfg_hash = config_lib.config_hash(cfg)
        self.local_dir = Path(local_root or paths.local_run_root()) / run_name
        self.remote_dir = Path(remote_root or paths.run_root()) / run_name
        ck = cfg.get("checkpoint", {}) or {}
        self.keep_last_k = int(ck.get("keep_last_k", 3))
        self.best_metric = ck.get("best_metric")
        self.best_mode = ck.get("best_mode", "max")
        if self.best_mode not in ("max", "min"):
            raise CheckpointError(f"checkpoint.best_mode must be max or min, got {self.best_mode!r}")
        self.best: dict | None = None  # {"metric", "value", "step"}
        self.local_dir.mkdir(parents=True, exist_ok=True)

    @property
    def distinct_remote(self) -> bool:
        return self.remote_dir.resolve() != self.local_dir.resolve()

    def _dirs(self) -> list[Path]:
        return [self.local_dir, self.remote_dir] if self.distinct_remote else [self.local_dir]

    # ---------------- building and saving ----------------

    def build_state(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scheduler: Any = None,
        scaler: Any = None,
        global_step: int,
        epoch: int,
        samples_seen: int,
        sampler_state: dict | None,
        wandb_id: str | None = None,
    ) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "global_step": int(global_step),
            "epoch": int(epoch),
            "samples_seen": int(samples_seen),
            "sampler": sampler_state,
            "rng": get_rng_state(),
            "config": self.cfg,
            "config_hash": self.cfg_hash,
            "best": self.best,
            "wandb_id": wandb_id,
            "git_sha": git_sha(),
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def is_improvement(self, value: float) -> bool:
        if self.best is None:
            return True
        return value > self.best["value"] if self.best_mode == "max" else value < self.best["value"]

    def save(self, state: dict, metrics: dict[str, float] | None = None, logger: Any = None) -> bool:
        """Write step file + last.pt (+ best.pt if the configured metric improved), locally then to Drive.

        Returns True if best.pt was updated. ``logger.sync()`` (if given) runs after the checkpoint,
        so the metrics on Drive never run ahead of the checkpoint they belong to.
        """
        step = int(state["global_step"])
        improved = False
        if metrics and self.best_metric in metrics and self.is_improvement(float(metrics[self.best_metric])):
            self.best = {"metric": self.best_metric, "value": float(metrics[self.best_metric]), "step": step}
            improved = True
        state["best"] = self.best

        name = step_name(step)
        local_step = self.local_dir / name
        _torch_save_atomic(state, local_step)
        _link_or_copy_atomic(local_step, self.local_dir / LAST)
        if improved:
            _torch_save_atomic(self._best_payload(state), self.local_dir / BEST)
        self._prune(self.local_dir)

        if self.distinct_remote:
            self.remote_dir.mkdir(parents=True, exist_ok=True)
            remote_step = self.remote_dir / name
            atomic_write(remote_step, lambda tmp: shutil.copyfile(local_step, tmp))
            _link_or_copy_atomic(remote_step, self.remote_dir / LAST)
            if improved:
                atomic_write(self.remote_dir / BEST, lambda tmp: shutil.copyfile(self.local_dir / BEST, tmp))
            self._prune(self.remote_dir)

        if logger is not None:
            logger.sync()
        return improved

    @staticmethod
    def _best_payload(state: dict) -> dict:
        keep = ("format_version", "model", "global_step", "epoch", "samples_seen", "config", "config_hash", "best", "git_sha", "saved_at")
        return {k: state[k] for k in keep}

    def _prune(self, directory: Path) -> None:
        steps = sorted(p for p in directory.iterdir() if _STEP_RE.match(p.name))
        for old in steps[: max(0, len(steps) - self.keep_last_k)]:
            old.unlink(missing_ok=True)
        for stale in directory.glob("*.tmp"):  # leftovers of a write killed mid-way
            stale.unlink(missing_ok=True)

    # ---------------- resuming ----------------

    def existing(self) -> list[Path]:
        return [d / LAST for d in self._dirs() if (d / LAST).exists()]

    def find_resume(self) -> Path | None:
        """Newest readable checkpoint across local and Drive. Falls back to step files if last.pt is unreadable."""
        candidates: list[tuple[int, int, Path]] = []
        for rank, directory in enumerate(self._dirs()):  # rank: prefer local on equal steps
            if not directory.exists():
                continue
            files = [directory / LAST] + sorted((p for p in directory.iterdir() if _STEP_RE.match(p.name)), reverse=True)
            for f in files:
                if f.exists():
                    s = peek_step(f)
                    if s is not None:
                        candidates.append((s, -rank, f))
                        break
        if not candidates:
            return None
        return max(candidates)[2]

    def check_config(self, state: dict, force: bool = False) -> None:
        if state.get("config_hash") == self.cfg_hash:
            return
        changes = config_lib.diff(state.get("config", {}), self.cfg)
        msg = (
            f"Config changed since this run was checkpointed (hash {state.get('config_hash')} -> {self.cfg_hash}).\n  "
            + "\n  ".join(changes or ["(no visible key difference; hash rule changed?)"])
            + "\nUse a new run_name, or --force-resume if you really mean to continue with the new config."
        )
        if not force:
            raise ConfigMismatchError(msg)
        print("WARNING (--force-resume): " + msg)

    def resume(self, mode: str = "auto", force: bool = False) -> dict | None:
        """Return the state to resume from, or None to start fresh. Never silently restarts a run."""
        if mode == "never":
            found = self.existing()
            if found:
                raise CheckpointError(
                    f"--resume never, but this run already has a checkpoint: {found[0]}. "
                    "Use --resume auto to continue it, or choose a new run_name."
                )
            return None
        if mode != "auto":
            raise CheckpointError(f"--resume must be auto or never, got {mode!r}")
        path = self.find_resume()
        if path is None:
            if self.existing():
                raise CheckpointError(f"Checkpoints exist in {self._dirs()} but none is readable; refusing to restart from step 0.")
            return None
        state = load_file(path)
        if state.get("format_version") != FORMAT_VERSION:
            raise CheckpointError(f"{path}: checkpoint format {state.get('format_version')} != {FORMAT_VERSION}")
        self.check_config(state, force=force)
        self.best = state.get("best")
        state["_resumed_from"] = str(path)
        return state


def restore(
    state: dict,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    sampler: Any = None,
    restore_rng: bool = True,
) -> None:
    """Load everything from a full checkpoint into live objects. Call after they are constructed."""
    model.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    if sampler is not None and state.get("sampler") is not None:
        sampler.load_state_dict(state["sampler"])
    if restore_rng:
        set_rng_state(state["rng"])


def load_model_weights(spec: str | Path, model: torch.nn.Module, strict: bool = True) -> dict:
    """``model.init_from``: load only the model weights from a checkpoint (``run:<name>/best.pt`` etc.).

    Returns the checkpoint metadata (without tensors), to be recorded by the caller.
    """
    path = paths.resolve(spec)
    if not path.exists():
        raise CheckpointError(f"init_from checkpoint not found: {path}")
    state = load_file(path)
    model.load_state_dict(state["model"], strict=strict)
    return {k: state.get(k) for k in ("global_step", "config_hash", "best", "git_sha", "saved_at")} | {"path": str(path)}
