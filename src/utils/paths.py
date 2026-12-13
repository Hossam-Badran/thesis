"""DATA_ROOT / RUN_ROOT / LOCAL_RUN_ROOT / REPO_ROOT resolution. The only place absolute paths live.

Colab (``/content/drive`` exists or ``COLAB_RELEASE_TAG`` is set):
    DATA_ROOT      = /content/drive/MyDrive/thesis/data
    RUN_ROOT       = /content/drive/MyDrive/thesis/runs   (Drive: survives session death)
    LOCAL_RUN_ROOT = /content/runs_local                  (fast local disk: written first)
Laptop:
    DATA_ROOT = ~/thesis-data, RUN_ROOT = LOCAL_RUN_ROOT = ~/runs
Each is overridable by the env var of the same name. Values are read at call time, so tests can
monkeypatch the environment.

Paths inside configs use an explicit root prefix, so a relative path is never ambiguous:
    run:weak_v1/best.pt                 -> RUN_ROOT/weak_v1/best.pt
    data:raw/Video_Games.jsonl          -> DATA_ROOT/raw/Video_Games.jsonl
    repo:data/annotation/annotations.csv -> REPO_ROOT/data/annotation/annotations.csv
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_COLAB_DRIVE = Path("/content/drive")
_COLAB_THESIS = _COLAB_DRIVE / "MyDrive" / "thesis"
_COLAB_LOCAL_RUNS = Path("/content/runs_local")


def on_colab() -> bool:
    return _COLAB_DRIVE.exists() or "COLAB_RELEASE_TAG" in os.environ


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else None


def data_root() -> Path:
    return _env_path("DATA_ROOT") or (_COLAB_THESIS / "data" if on_colab() else Path.home() / "thesis-data")


def run_root() -> Path:
    return _env_path("RUN_ROOT") or (_COLAB_THESIS / "runs" if on_colab() else Path.home() / "runs")


def local_run_root() -> Path:
    """Where checkpoints are written first. Equals run_root() on the laptop."""
    explicit = _env_path("LOCAL_RUN_ROOT")
    if explicit:
        return explicit
    if on_colab() and _env_path("RUN_ROOT") is None:
        return _COLAB_LOCAL_RUNS
    return run_root()


def roots() -> dict[str, Path]:
    return {
        "DATA_ROOT": data_root(),
        "RUN_ROOT": run_root(),
        "LOCAL_RUN_ROOT": local_run_root(),
        "REPO_ROOT": REPO_ROOT,
    }


_PREFIXES = {"run": run_root, "data": data_root, "repo": lambda: REPO_ROOT}


def resolve(spec: str | os.PathLike) -> Path:
    """Resolve a config path spec (``run:``, ``data:`` or ``repo:`` prefix) to an absolute path.

    An absolute path (e.g. passed by hand with --set) is returned unchanged. A bare relative path is
    refused, because it would mean different things on the laptop and on Colab.
    """
    s = str(spec)
    prefix, sep, rest = s.partition(":")
    if sep and prefix in _PREFIXES:
        return (_PREFIXES[prefix]() / rest).resolve()
    p = Path(s).expanduser()
    if p.is_absolute():
        return p
    raise ValueError(
        f"Ambiguous relative path {s!r}: prefix it with one of "
        f"{', '.join(k + ':' for k in _PREFIXES)} (see src/utils/paths.py)."
    )


def __getattr__(name: str) -> Path:  # module-level DATA_ROOT, RUN_ROOT, LOCAL_RUN_ROOT, evaluated lazily
    getters = {"DATA_ROOT": data_root, "RUN_ROOT": run_root, "LOCAL_RUN_ROOT": local_run_root}
    if name in getters:
        return getters[name]()
    raise AttributeError(name)
