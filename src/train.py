"""ONE entrypoint for every stage:

    python -m src.train --config configs/<name>.yaml [--set key=value ...] [--resume auto|never] [--force-resume]

The config field ``stage`` selects what runs (registry ``STAGES``; a new experiment is a new YAML,
never an ``if`` here). For every stage: base.yaml <- named config <- --set, resolved config written to
RUN_ROOT/<run_name>/ with config_hash.txt, git_sha.txt, env.txt.

``--resume auto`` (default) continues an existing run; ``--resume never`` refuses if the run exists.
Re-running a run name with a different (hashed) config is refused unless ``--force-resume``.
Training stages also resume from their checkpoints (src/checkpoint.py); data stages resume shard by shard.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

from src.utils import config as C
from src.utils import paths
from src.utils.io import atomic_write_text
from src.utils.logging import RunLogger

STAGES: dict[str, str] = {
    "prepare": "src.data.corpus:run_prepare",
    "reserve_split": "src.data.splits:run_reserve_split",
    "weak_label": "src.data.weak_labels:run_weak_label",
    # step 6: "weak_pretrain", "human_finetune"; step 7: "predict", "experiment"; annotation stages later
}


class RunError(RuntimeError):
    pass


class RunContext:
    """What a stage gets besides its config: run directories, logger, resume flags."""

    def __init__(self, cfg: dict, resume: str, force_resume: bool):
        self.cfg = cfg
        self.resume = resume
        self.force_resume = force_resume
        self.run_dir = paths.run_root() / cfg["run_name"]
        self.local_dir = paths.local_run_root() / cfg["run_name"]
        self.logger = RunLogger(self.local_dir, self.run_dir)

    def check_existing(self) -> None:
        hash_file = self.run_dir / "config_hash.txt"
        if not hash_file.exists():
            return
        if self.resume == "never":
            raise RunError(f"--resume never, but run {self.cfg['run_name']!r} already exists at {self.run_dir}. "
                           "Use --resume auto to continue it, or choose a new run_name.")
        old_hash, new_hash = hash_file.read_text().strip(), C.config_hash(self.cfg)
        if old_hash != new_hash:
            old_cfg_path = self.run_dir / "config.yaml"
            changes = C.diff(C.load_yaml(old_cfg_path), self.cfg) if old_cfg_path.exists() else []
            msg = (f"Run {self.cfg['run_name']!r} exists with a different config ({old_hash} -> {new_hash}):\n  "
                   + "\n  ".join(changes or ["?"]))
            if not self.force_resume:
                raise RunError(msg + "\nUse a new run_name, or --force-resume.")
            print("WARNING (--force-resume): " + msg)

    def write_json(self, name: str, obj: Any) -> Path:
        path = self.local_dir / name
        atomic_write_text(path, json.dumps(obj, indent=2, default=str))
        if self.run_dir.resolve() != self.local_dir.resolve():
            atomic_write_text(self.run_dir / name, path.read_text())
        return path


def resolve_stage(name: str) -> Callable[[dict, RunContext], Any]:
    if name not in STAGES:
        raise RunError(f"Unknown or not yet implemented stage {name!r}. Implemented: {sorted(STAGES)}")
    module, func = STAGES[name].split(":")
    return getattr(importlib.import_module(module), func)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m src.train", description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True, help="configs/<name>.yaml (merged over configs/base.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value (repeatable); +KEY=VALUE adds a new key")
    p.add_argument("--resume", choices=["auto", "never"], default="auto")
    p.add_argument("--force-resume", action="store_true", help="continue a run even though its config changed")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> Any:
    args = parse_args(argv)
    cfg = C.load_config(args.config, args.set)
    cfg["resume"] = args.resume
    C.require(cfg, "run_name", "stage")
    stage = resolve_stage(cfg["stage"])
    ctx = RunContext(cfg, args.resume, args.force_resume)
    ctx.check_existing()
    ctx.logger.restore_from_remote()
    ctx.logger.write_run_files(cfg)
    print(f"[src.train] stage={cfg['stage']} run={cfg['run_name']} hash={C.config_hash(cfg)} run_dir={ctx.run_dir}", flush=True)
    try:
        return stage(cfg, ctx)
    finally:
        ctx.logger.close()


if __name__ == "__main__":
    try:
        main()
    except (RunError, C.ConfigError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
