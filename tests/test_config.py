"""Step 1: paths, config merge/overrides/hash, seeding, logging."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.utils import config as C
from src.utils import paths, seeding
from src.utils.io import atomic_write, atomic_write_text
from src.utils.logging import RunLogger


# ---------- paths ----------

def test_laptop_defaults(monkeypatch):
    for var in ("DATA_ROOT", "RUN_ROOT", "LOCAL_RUN_ROOT", "COLAB_RELEASE_TAG"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(paths, "on_colab", lambda: False)
    assert paths.data_root() == Path.home() / "thesis-data"
    assert paths.run_root() == Path.home() / "runs"
    assert paths.local_run_root() == paths.run_root()


def test_colab_defaults(monkeypatch):
    for var in ("DATA_ROOT", "RUN_ROOT", "LOCAL_RUN_ROOT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "x")
    assert paths.data_root() == Path("/content/drive/MyDrive/thesis/data")
    assert paths.run_root() == Path("/content/drive/MyDrive/thesis/runs")
    assert paths.local_run_root() == Path("/content/runs_local")


def test_env_overrides_and_module_attrs(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "d"))
    monkeypatch.setenv("RUN_ROOT", str(tmp_path / "r"))
    monkeypatch.delenv("LOCAL_RUN_ROOT", raising=False)
    assert paths.DATA_ROOT == (tmp_path / "d").resolve()
    assert paths.RUN_ROOT == (tmp_path / "r").resolve()
    assert paths.LOCAL_RUN_ROOT == paths.RUN_ROOT  # env RUN_ROOT given: no separate local root


def test_resolve_prefixes(monkeypatch, tmp_path):
    monkeypatch.setenv("RUN_ROOT", str(tmp_path / "r"))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "d"))
    assert paths.resolve("run:weak_v1/best.pt") == (tmp_path / "r" / "weak_v1" / "best.pt").resolve()
    assert paths.resolve("data:raw/x.jsonl") == (tmp_path / "d" / "raw" / "x.jsonl").resolve()
    assert paths.resolve("repo:configs/base.yaml") == paths.REPO_ROOT / "configs" / "base.yaml"
    assert paths.resolve(tmp_path / "abs") == tmp_path / "abs"
    with pytest.raises(ValueError, match="Ambiguous"):
        paths.resolve("runs/weak_v1/best.pt")


# ---------- config ----------

def _write(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture
def cfg_files(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("RUN_ROOT", str(tmp_path / "runs"))
    base = _write(tmp_path / "base.yaml", {
        "run_name": None, "seed": 1,
        "paths": {"data_root": "${DATA_ROOT}", "run_root": "${RUN_ROOT}"},
        "optim": {"lr": 1.0e-3, "epochs": 1},
        "checkpoint": {"save_every_steps": 10, "keep_last_k": 2},
        "logging": {"wandb": False},
    })
    named = _write(tmp_path / "named.yaml", {"stage": "weak_pretrain", "optim": {"lr": 2.0e-5}})
    return base, named, tmp_path


def test_merge_order(cfg_files):
    base, named, tmp = cfg_files
    cfg = C.load_config(named, ["optim.epochs=3", "run_name=r1"], base_path=base)
    assert cfg["optim"] == {"lr": 2.0e-5, "epochs": 3}  # named overrides base; --set overrides named
    assert cfg["stage"] == "weak_pretrain" and cfg["seed"] == 1 and cfg["run_name"] == "r1"
    assert cfg["paths"]["data_root"] == str((tmp / "data").resolve())


def test_set_values_are_yaml_typed(cfg_files):
    base, named, _ = cfg_files
    cfg = C.load_config(named, ["optim.lr=1e-4", "+data.flags=[1, 2]", "+data.x=null", "+data.on=true"], base_path=base)
    assert cfg["optim"]["lr"] == pytest.approx(1e-4) and isinstance(cfg["optim"]["lr"], float)
    assert cfg["data"] == {"flags": [1, 2], "x": None, "on": True}


def test_set_unknown_key_is_an_error(cfg_files):
    base, named, _ = cfg_files
    with pytest.raises(C.ConfigError, match="no such key"):
        C.load_config(named, ["optim.learning_rate=1"], base_path=base)
    with pytest.raises(C.ConfigError, match="key=value"):
        C.load_config(named, ["optim.lr"], base_path=base)


def test_unknown_variable_is_an_error(cfg_files, tmp_path):
    base, _, _ = cfg_files
    bad = _write(tmp_path / "bad.yaml", {"x": "${HOME}/y"})
    with pytest.raises(C.ConfigError, match="Unknown variable"):
        C.load_config(bad, [], base_path=base)


def test_hash_ignores_paths_logging_cadence_but_not_hyperparams(cfg_files, monkeypatch, tmp_path):
    base, named, _ = cfg_files
    h = C.config_hash(C.load_config(named, ["run_name=a"], base_path=base))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "elsewhere"))  # e.g. laptop vs Colab
    same = C.load_config(named, ["run_name=b", "checkpoint.save_every_steps=99", "logging.wandb=true"], base_path=base)
    assert C.config_hash(same) == h
    changed = C.load_config(named, ["optim.lr=0.5"], base_path=base)
    assert C.config_hash(changed) != h
    assert C.diff(same, changed) == ["optim.lr: 2e-05 -> 0.5"]


def test_require(cfg_files):
    base, named, _ = cfg_files
    cfg = C.load_config(named, [], base_path=base)
    C.require(cfg, "optim.lr")
    with pytest.raises(C.ConfigError, match="run_name"):
        C.require(cfg, "run_name", "optim.lr")


@pytest.mark.parametrize("name", sorted(p.name for p in (paths.REPO_ROOT / "configs").glob("*.yaml")))
def test_repo_configs_load(name):
    cfg = C.load_config(paths.REPO_ROOT / "configs" / name, ["run_name=t"])
    assert len(C.config_hash(cfg)) == 16


# ---------- io ----------

def test_atomic_write_keeps_old_file_on_failure(tmp_path):
    target = tmp_path / "f.txt"
    atomic_write_text(target, "old")

    def failing_writer(tmp: Path):
        tmp.write_text("partial")
        raise RuntimeError("killed mid-write")

    with pytest.raises(RuntimeError):
        atomic_write(target, failing_writer)
    assert target.read_text() == "old"
    assert not (tmp_path / "f.txt.tmp").exists()


# ---------- seeding ----------

def _draw():
    return random.random(), np.random.rand(), torch.rand(1).item()


def test_rng_state_roundtrip():
    seeding.seed_everything(123)
    _draw()
    state = seeding.get_rng_state()
    first = _draw()
    seeding.seed_everything(999)
    seeding.set_rng_state(state)
    assert _draw() == first


def test_seed_reproducible():
    seeding.seed_everything(7)
    a = _draw()
    seeding.seed_everything(7)
    assert _draw() == a


# ---------- logging ----------

def test_logger_writes_files_syncs_and_truncates(tmp_path):
    local, remote = tmp_path / "local" / "r", tmp_path / "remote" / "r"
    log = RunLogger(local, remote)
    log.write_run_files({"run_name": "r", "seed": 1})
    for name in ("config.yaml", "config_hash.txt", "git_sha.txt", "env.txt"):
        assert (local / name).exists() and (remote / name).exists()
    for step in range(1, 6):
        log.log(step, 0, "train", {"loss": 1.0 / step})
    log.sync()
    assert len((remote / "metrics.jsonl").read_text().splitlines()) == 5

    log.truncate_after(3)  # resuming from a step-3 checkpoint
    assert [r["step"] for r in log.read_metrics()] == [1, 2, 3]

    # Colab restart: local dir is gone, the remote copy comes back
    fresh = RunLogger(tmp_path / "local2" / "r", remote)
    fresh.restore_from_remote()
    assert [r["step"] for r in fresh.read_metrics()] == [1, 2, 3, 4, 5]


def test_logger_ignores_torn_last_line(tmp_path):
    log = RunLogger(tmp_path)
    log.log(1, 0, "train", {"loss": 1.0})
    with open(log.metrics_path, "a") as f:
        f.write('{"step": 2, "lo')  # crash mid-line
    assert [r["step"] for r in log.read_metrics()] == [1]
    assert json.loads(log.metrics_path.read_text().splitlines()[0])["loss"] == 1.0
