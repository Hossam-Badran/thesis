"""Config loading: configs/base.yaml <- named config <- --set overrides -> resolved dict + hash.

- ``--set a.b.c=value``: the value is parsed as YAML (``1e-4``, ``true``, ``null``, ``[1, 2]``).
  The key must already exist in the merged config, so a typo fails loudly. Prefix the key with ``+``
  (``--set +a.b.new=1``) to add a key on purpose.
- ``${DATA_ROOT}``, ``${RUN_ROOT}``, ``${LOCAL_RUN_ROOT}``, ``${REPO_ROOT}`` in string values are
  replaced by src/utils/paths.py. Any other ``${...}`` is an error.
- ``config_hash`` covers everything that can change a result. It leaves out the keys in
  ``HASH_EXCLUDE`` (paths differ between laptop and Colab; logging, resume mode, run name and
  checkpoint cadence do not change what is learned).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.utils import paths

BASE_CONFIG = paths.REPO_ROOT / "configs" / "base.yaml"

HASH_EXCLUDE: tuple[str, ...] = (
    "run_name",
    "paths",
    "resume",
    "logging",
    "checkpoint.keep_last_k",
    "checkpoint.save_every_steps",
)

_VAR = re.compile(r"\$\{([^}]*)\}")


class ConfigError(ValueError):
    pass


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads ``1e-4`` (no dot) as a float. Plain PyYAML follows YAML 1.1 and
    returns the string ``'1e-4'``, which would silently break ``--set optim.lr=1e-4``."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:\d[\d_]*)?\.?\d*[eE][-+]?\d+$"),
    list("-+0123456789."),
)


def parse_yaml(text: str):
    return yaml.load(text, Loader=_Loader)


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = parse_yaml(f.read()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``. Mappings merge; everything else replaces."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def get(cfg: dict, dotted: str, default: Any = KeyError) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is KeyError:
                raise KeyError(dotted)
            return default
        node = node[part]
    return node


def _has(cfg: dict, dotted: str) -> bool:
    try:
        get(cfg, dotted)
        return True
    except KeyError:
        return False


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        if not isinstance(child, dict):
            raise ConfigError(f"--set {dotted}: {part!r} is not a mapping")
        node = child
    node[parts[-1]] = value


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ConfigError(f"--set expects key=value, got {item!r}")
        add = key.startswith("+")
        key = key.lstrip("+")
        if not add and not _has(cfg, key):
            raise ConfigError(
                f"--set {key}: no such key in the config (typo?). Use --set +{key}=... to add a new key."
            )
        set_dotted(cfg, key, parse_yaml(raw) if raw != "" else None)
    return cfg


def interpolate(value: Any, variables: dict[str, Path] | None = None) -> Any:
    variables = variables if variables is not None else paths.roots()

    def sub(match: re.Match) -> str:
        name = match.group(1)
        if name not in variables:
            raise ConfigError(f"Unknown variable ${{{name}}}; allowed: {sorted(variables)}")
        return str(variables[name])

    if isinstance(value, str):
        return _VAR.sub(sub, value)
    if isinstance(value, dict):
        return {k: interpolate(v, variables) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate(v, variables) for v in value]
    return value


def _resolve_config_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    repo_relative = paths.REPO_ROOT / p
    if repo_relative.exists():
        return repo_relative
    raise ConfigError(f"Config not found: {path}")


def load_config(config_path: str | Path, overrides: Iterable[str] = (), base_path: str | Path | None = BASE_CONFIG) -> dict:
    """Merge base <- named config <- overrides, then interpolate root variables."""
    named_path = _resolve_config_path(config_path)
    cfg: dict = {}
    if base_path is not None and Path(base_path).resolve() != named_path.resolve():
        cfg = load_yaml(base_path)
    cfg = deep_merge(cfg, load_yaml(named_path))
    cfg = apply_overrides(cfg, overrides)
    cfg = interpolate(cfg)
    cfg.setdefault("meta", {})["config_file"] = str(named_path.resolve().relative_to(paths.REPO_ROOT)) \
        if named_path.resolve().is_relative_to(paths.REPO_ROOT) else str(named_path)
    return cfg


def require(cfg: dict, *keys: str) -> None:
    """Fail unless every dotted key is present and not null (used for values still TO CONFIRM)."""
    missing = [k for k in keys if get(cfg, k, None) is None]
    if missing:
        raise ConfigError(
            "Required config values are missing or null (see docs/OPEN_QUESTIONS.md): " + ", ".join(missing)
        )


def _strip(cfg: dict, excluded: Iterable[str]) -> dict:
    out = copy.deepcopy(cfg)
    out.pop("meta", None)
    for dotted in excluded:
        parts = dotted.split(".")
        node = out
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    return out


def canonical_json(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(cfg: dict, excluded: Iterable[str] = HASH_EXCLUDE) -> str:
    return hashlib.sha256(canonical_json(_strip(cfg, excluded)).encode()).hexdigest()[:16]


def flatten(cfg: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def diff(a: dict, b: dict, excluded: Iterable[str] = HASH_EXCLUDE) -> list[str]:
    """Human-readable list of hashed keys that differ between two configs."""
    fa, fb = flatten(_strip(a, excluded)), flatten(_strip(b, excluded))
    lines = []
    for key in sorted(set(fa) | set(fb)):
        va, vb = fa.get(key, "<absent>"), fb.get(key, "<absent>")
        if va != vb:
            lines.append(f"{key}: {va!r} -> {vb!r}")
    return lines


def dump(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
