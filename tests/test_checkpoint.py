"""Step 2: checkpoint contract (atomic writes, last/best/keep-k, local->Drive, resume, hash refusal)
and an exact kill-and-resume round trip on a tiny model."""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import src.checkpoint as ck
from src.checkpoint import CheckpointError, CheckpointManager, ConfigMismatchError, restore
from src.data.sampler import ResumableSampler, loader_generator
from src.utils import seeding


def _cfg(run_name="r", **over):
    cfg = {
        "run_name": run_name,
        "seed": 3,
        "optim": {"lr": 0.05},
        "checkpoint": {"keep_last_k": 2, "best_metric": "val/acc", "best_mode": "max", "save_every_steps": 5},
        "paths": {"run_root": "/somewhere"},
    }
    for k, v in over.items():
        cfg[k] = v
    return cfg


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.3), nn.Linear(8, 1))

    def forward(self, x):
        return self.net(x)


def _objects(seed: int):
    seeding.seed_everything(seed)
    model = Tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + 0.1 * s))
    scaler = torch.amp.GradScaler("cuda", enabled=False)  # same object type as on the T4, disabled on CPU
    return model, opt, sched, scaler


def _manager(tmp_path, cfg=None, distinct=True):
    cfg = cfg or _cfg()
    local = tmp_path / "local"
    remote = tmp_path / "drive" if distinct else local
    return CheckpointManager(cfg, local_root=local, remote_root=remote)


def _save(mgr, model, opt, sched, scaler, step, metric=None, sampler_state=None):
    state = mgr.build_state(model=model, optimizer=opt, scheduler=sched, scaler=scaler,
                            global_step=step, epoch=0, samples_seen=step * 2, sampler_state=sampler_state)
    return mgr.save(state, metrics={"val/acc": metric} if metric is not None else None)


# ---------------- files ----------------

def test_files_last_best_keep_k_and_drive_copy(tmp_path):
    mgr = _manager(tmp_path)
    model, opt, sched, scaler = _objects(0)
    assert _save(mgr, model, opt, sched, scaler, 5, metric=0.5) is True
    assert _save(mgr, model, opt, sched, scaler, 10, metric=0.4) is False
    assert _save(mgr, model, opt, sched, scaler, 15, metric=0.7) is True
    for d in (mgr.local_dir, mgr.remote_dir):
        names = sorted(p.name for p in d.iterdir())
        assert names == ["best.pt", "last.pt", "step_00000010.pt", "step_00000015.pt"], names
        assert ck.load_file(d / "last.pt")["global_step"] == 15
        best = ck.load_file(d / "best.pt")
        assert best["global_step"] == 15 and best["best"]["value"] == 0.7
        assert "optimizer" not in best  # weights + metadata only
    full = ck.load_file(mgr.remote_dir / "last.pt")
    for key in ("model", "optimizer", "scheduler", "scaler", "global_step", "epoch", "samples_seen",
                "sampler", "rng", "config", "config_hash", "best", "wandb_id", "git_sha"):
        assert key in full


def test_best_mode_min(tmp_path):
    mgr = _manager(tmp_path, _cfg(checkpoint={"keep_last_k": 3, "best_metric": "val/loss", "best_mode": "min"}))
    model, opt, sched, scaler = _objects(0)
    for step, loss in [(1, 0.9), (2, 1.2), (3, 0.3)]:
        state = mgr.build_state(model=model, optimizer=opt, scheduler=sched, scaler=scaler,
                                global_step=step, epoch=0, samples_seen=0, sampler_state=None)
        mgr.save(state, metrics={"val/loss": loss})
    assert mgr.best == {"metric": "val/loss", "value": 0.3, "step": 3}


def test_crash_during_save_leaves_previous_checkpoint_intact(tmp_path, monkeypatch):
    mgr = _manager(tmp_path)
    model, opt, sched, scaler = _objects(0)
    _save(mgr, model, opt, sched, scaler, 5)
    real_save = torch.save

    def dying_save(obj, f, *a, **k):
        Path(f).write_bytes(b"half a checkpoint")
        raise KeyboardInterrupt("session died")

    monkeypatch.setattr(torch, "save", dying_save)
    with pytest.raises(KeyboardInterrupt):
        _save(mgr, model, opt, sched, scaler, 10)
    monkeypatch.setattr(torch, "save", real_save)
    assert ck.load_file(mgr.local_dir / "last.pt")["global_step"] == 5
    assert not list(mgr.local_dir.glob("*.tmp"))
    assert mgr.resume()["global_step"] == 5


# ---------------- resume rules ----------------

def test_resume_auto_fresh_then_continue(tmp_path):
    mgr = _manager(tmp_path)
    assert mgr.resume("auto") is None
    model, opt, sched, scaler = _objects(0)
    _save(mgr, model, opt, sched, scaler, 5, metric=0.6)
    again = _manager(tmp_path)  # a new process
    state = again.resume("auto")
    assert state["global_step"] == 5
    assert again.best["value"] == 0.6  # best tracking survives the restart


def test_resume_never_refuses_existing_run(tmp_path):
    mgr = _manager(tmp_path)
    model, opt, sched, scaler = _objects(0)
    _save(mgr, model, opt, sched, scaler, 5)
    with pytest.raises(CheckpointError, match="already has a checkpoint"):
        _manager(tmp_path).resume("never")


def test_resume_prefers_drive_after_colab_restart(tmp_path):
    mgr = _manager(tmp_path)
    model, opt, sched, scaler = _objects(0)
    _save(mgr, model, opt, sched, scaler, 5)
    _save(mgr, model, opt, sched, scaler, 10)
    shutil.rmtree(mgr.local_dir)  # local scratch disk is wiped by the restart
    state = _manager(tmp_path).resume("auto")
    assert state["global_step"] == 10 and "drive" in state["_resumed_from"]


def test_resume_takes_newest_of_local_and_drive(tmp_path):
    mgr = _manager(tmp_path)
    model, opt, sched, scaler = _objects(0)
    _save(mgr, model, opt, sched, scaler, 5)
    # simulate: step 10 reached local disk, session died before the Drive copy
    state = mgr.build_state(model=model, optimizer=opt, scheduler=sched, scaler=scaler,
                            global_step=10, epoch=0, samples_seen=20, sampler_state=None)
    ck._torch_save_atomic(state, mgr.local_dir / "last.pt")
    assert _manager(tmp_path).resume()["global_step"] == 10


def test_unreadable_last_falls_back_to_step_file(tmp_path):
    mgr = _manager(tmp_path, distinct=False)
    model, opt, sched, scaler = _objects(0)
    _save(mgr, model, opt, sched, scaler, 5)
    (mgr.local_dir / "last.pt").unlink()
    (mgr.local_dir / "last.pt").write_bytes(b"garbage")
    assert _manager(tmp_path, distinct=False).resume()["global_step"] == 5


def test_config_hash_mismatch_refused_unless_forced(tmp_path):
    mgr = _manager(tmp_path)
    model, opt, sched, scaler = _objects(0)
    _save(mgr, model, opt, sched, scaler, 5)
    changed = _cfg(optim={"lr": 0.5})
    with pytest.raises(ConfigMismatchError, match=r"optim\.lr: 0\.05 -> 0\.5"):
        _manager(tmp_path, changed).resume()
    assert _manager(tmp_path, changed).resume(force=True)["global_step"] == 5
    # changes that do not affect results (paths, cadence) are not a mismatch
    moved = _cfg(paths={"run_root": "/content/drive/x"}, checkpoint={"keep_last_k": 9, "best_metric": "val/acc",
                                                                      "best_mode": "max", "save_every_steps": 50})
    assert _manager(tmp_path, moved).resume()["global_step"] == 5


def test_init_from_loads_weights_only(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN_ROOT", str(tmp_path / "local"))
    mgr = _manager(tmp_path, distinct=False)
    model, opt, sched, scaler = _objects(0)
    _save(mgr, model, opt, sched, scaler, 5, metric=0.9)
    other = Tiny()
    meta = ck.load_model_weights("run:r/best.pt", other)
    assert meta["global_step"] == 5
    for a, b in zip(model.parameters(), other.parameters()):
        assert torch.equal(a, b)


# ---------------- exact kill-and-resume ----------------

def _data():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(40, 4, generator=g)
    return TensorDataset(x, x.sum(1, keepdim=True))


def _train(total_steps, mgr=None, stop_after=None, resume_state=None, init_seed=0):
    """Mini training loop with the same structure as src/train.py: sampler advanced by trained examples."""
    model, opt, sched, scaler = _objects(init_seed)
    ds = _data()
    sampler = ResumableSampler(len(ds), seed=3)
    step, epoch = 0, 0
    if resume_state is not None:
        restore(resume_state, model=model, optimizer=opt, scheduler=sched, scaler=scaler, sampler=sampler)
        step, epoch = resume_state["global_step"], resume_state["epoch"]
    losses = []
    while step < total_steps:
        if sampler.exhausted:  # finish the epoch BEFORE building a loader (see src/data/sampler.py)
            epoch += 1
        sampler.set_epoch(epoch)
        for x, y in DataLoader(ds, batch_size=4, sampler=sampler, generator=loader_generator(3)):
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            sampler.advance(len(x))
            step += 1
            losses.append(loss.item())
            if mgr is not None and step % 5 == 0:
                state = mgr.build_state(model=model, optimizer=opt, scheduler=sched, scaler=scaler,
                                        global_step=step, epoch=epoch, samples_seen=0,
                                        sampler_state=sampler.state_dict())
                mgr.save(state)
            if step == stop_after:
                return model, losses  # "killed": nothing after this survives except files
            if step >= total_steps:
                break
    return model, losses


def test_kill_and_resume_is_bit_exact(tmp_path):
    # 25 steps cross an epoch boundary (40 examples / batch 4 = 10 steps per epoch)
    ref_model, ref_losses = _train(25)

    mgr = _manager(tmp_path)
    _, first_losses = _train(25, mgr=mgr, stop_after=13)  # dies 3 steps after the step-10 checkpoint
    state = _manager(tmp_path).resume("auto")
    assert state["global_step"] == 10
    # new process, different init seed: everything must come from the checkpoint
    resumed_model, resumed_losses = _train(25, resume_state=state, init_seed=999)

    assert first_losses[:10] + resumed_losses == ref_losses
    for a, b in zip(ref_model.state_dict().values(), resumed_model.state_dict().values()):
        assert torch.equal(a, b)


def test_sampler_resume_no_repeat_no_skip():
    s = ResumableSampler(10, seed=1)
    first = list(s)[:4]
    s.advance(4)
    saved = copy.deepcopy(s.state_dict())
    t = ResumableSampler(10, seed=1)
    t.load_state_dict(saved)
    assert first + list(t) == s.permutation(0).tolist()
    with pytest.raises(ValueError, match="mismatch"):
        ResumableSampler(11, seed=1).load_state_dict(saved)
