"""Per-run logging: metrics.jsonl, config.yaml, config_hash.txt, git_sha.txt, env.txt; optional W&B.

Files are written in the run's LOCAL directory (fast disk) and copied to the run directory under
RUN_ROOT (Drive on Colab) by ``sync()``, which the checkpoint manager calls at every save.
On resume, ``truncate_after(step)`` drops metric lines logged after the checkpoint being resumed,
so a killed-and-resumed run has the same metrics.jsonl as an uninterrupted one.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.utils import config as config_lib
from src.utils import paths
from src.utils.io import atomic_copy, atomic_write_text

METRICS = "metrics.jsonl"
TEXT_FILES = ("config.yaml", "config_hash.txt", "git_sha.txt", "env.txt", METRICS)


def git_sha(repo: Path = paths.REPO_ROOT) -> str:
    """``<sha>`` or ``<sha>-dirty``; ``unknown`` outside a git checkout."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def env_report() -> str:
    lines = [
        f"date: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}",
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.platform()}",
        f"colab: {paths.on_colab()}",
    ]
    try:
        import torch

        lines.append(f"torch: {torch.__version__}")
        lines.append(f"cuda: {torch.version.cuda} available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            lines.append(f"gpu: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}")
        lines.append(f"mps: {torch.backends.mps.is_available()}")
    except ImportError:
        lines.append("torch: not installed")
    lines.append("packages:")
    dists = sorted((d.metadata["Name"] or "?", d.version) for d in importlib.metadata.distributions())
    lines.extend(f"  {name}=={version}" for name, version in dists)
    return "\n".join(lines) + "\n"


class RunLogger:
    def __init__(self, local_dir: Path, remote_dir: Path | None = None):
        self.local_dir = Path(local_dir)
        self.remote_dir = Path(remote_dir) if remote_dir is not None else None
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.local_dir / METRICS
        self._wandb = None

    @property
    def _distinct_remote(self) -> bool:
        return self.remote_dir is not None and self.remote_dir.resolve() != self.local_dir.resolve()

    def write_run_files(self, cfg: dict) -> None:
        atomic_write_text(self.local_dir / "config.yaml", config_lib.dump(cfg))
        atomic_write_text(self.local_dir / "config_hash.txt", config_lib.config_hash(cfg) + "\n")
        atomic_write_text(self.local_dir / "git_sha.txt", git_sha() + "\n")
        atomic_write_text(self.local_dir / "env.txt", env_report())
        self.sync()

    def log(self, step: int, epoch: int, split: str, metrics: dict[str, Any]) -> None:
        record = {"step": step, "epoch": epoch, "split": split, "time": time.time(), **metrics}
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, default=float) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if self._wandb is not None:
            self._wandb.log({f"{split}/{k}": v for k, v in metrics.items()}, step=step)

    def read_metrics(self) -> list[dict]:
        if not self.metrics_path.exists():
            return []
        out = []
        with open(self.metrics_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:  # a line cut off by a crash
                        break
        return out

    def restore_from_remote(self) -> None:
        """After a Colab restart the local dir is empty: bring back the Drive copies of the text files."""
        if not self._distinct_remote:
            return
        for name in TEXT_FILES:
            src = self.remote_dir / name
            if src.exists() and not (self.local_dir / name).exists():
                atomic_copy(src, self.local_dir / name)

    def truncate_after(self, step: int) -> None:
        """Keep only metric records with ``step <= step`` (those covered by the resumed checkpoint)."""
        kept = [r for r in self.read_metrics() if r.get("step", 0) <= step]
        atomic_write_text(self.metrics_path, "".join(json.dumps(r, sort_keys=True, default=float) + "\n" for r in kept))

    def sync(self) -> None:
        if not self._distinct_remote:
            return
        for name in TEXT_FILES:
            src = self.local_dir / name
            if src.exists():
                atomic_copy(src, self.remote_dir / name)

    def init_wandb(self, cfg: dict, run_id: str | None) -> str | None:
        """Start or resume a W&B run (``resume='allow'`` with a fixed id). Returns the id to store in checkpoints."""
        if not config_lib.get(cfg, "logging.wandb", False):
            return None
        import wandb

        run = wandb.init(
            project=cfg.get("project"),
            name=cfg.get("run_name"),
            id=run_id or wandb.util.generate_id(),
            resume="allow",
            config=cfg,
            dir=str(self.local_dir),
        )
        self._wandb = run
        return run.id

    def close(self) -> None:
        self.sync()
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None
