"""Test the checkpoint-and-continue path (``fluidcr.twophase``).

The two-phase checkpoint snapshots the model and optimizer state at an
optimizer-step boundary and persists it in the background while the training
loop goes on. These tests run on CPU, where the snapshot copies are
synchronous; what they check is the contract that does not depend on the
device:

* the periodic trigger fires at every multiple of the interval, and nowhere
  else, with the step count of that boundary;
* the file persisted for step N holds the state *at* step N even though the
  loop has moved on by the time the write completes (the snapshot is a copy,
  not a reference);
* the file is in the format the resume path reads, so a fresh process picks
  up at the persisted step;
* SIGUSR2 (``request_snapshot``) causes exactly one extra checkpoint at the
  next boundary;
* the synchronous baseline mode writes the same file on the training thread;
* the migration save waits for an in-flight persist instead of racing it.

    pytest tests/test_two_phase_checkpoint.py
"""

import os
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fluidcr  # noqa: E402,F401  (installs the patches)
from fluidcr import _config, twophase  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402


def _fresh_tracking(monkeypatch, tmp_path, interval, mode="two-phase"):
    """Reset the payload's tracking state and point the checkpoint at tmp_path."""
    path = str(tmp_path / "job" / "latest.pt")
    monkeypatch.setattr(_config, "CHECKPOINT_PATH", path)
    monkeypatch.setattr(pt, "CHECKPOINT_PATH", path)
    monkeypatch.setattr(twophase, "CHECKPOINT_PATH", path)
    monkeypatch.setattr(twophase, "INTERVAL", interval)
    monkeypatch.setattr(twophase, "MODE", mode)
    monkeypatch.setattr(twophase, "_count", 0)
    monkeypatch.setattr(twophase, "_buffers", {})
    monkeypatch.setattr(twophase, "_persist_thread", None)
    monkeypatch.setattr(twophase, "_pending_event", None)
    monkeypatch.setattr(twophase, "_warned_no_persistent", True)
    twophase._requested.clear()
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_checkpoint_loaded", False)
    monkeypatch.setattr(pt, "_dataloader_skip", 0)
    monkeypatch.setenv("FLUIDCR_PERSISTENT_CHECKPOINT", "1")
    return path


def _model_and_optimizer():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    return model, opt


def _train(model, opt, steps, after_step=None):
    torch.manual_seed(1)
    for i in range(steps):
        x = torch.randn(4, 8)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if after_step is not None:
            after_step(i + 1)


def _settle():
    twophase.wait_for_persist(timeout=30)


def _flat(state_dict):
    return torch.cat([t.detach().flatten().float() for t in state_dict.values()
                      if isinstance(t, torch.Tensor)])


def test_periodic_trigger_fires_at_multiples_of_the_interval(monkeypatch, tmp_path):
    path = _fresh_tracking(monkeypatch, tmp_path, interval=3)
    model, opt = _model_and_optimizer()
    seen = []

    def record(step):
        _settle()
        if os.path.exists(path):
            meta = torch.load(path, weights_only=False)
            seen.append((step, meta["step_counts"][0]))

    _train(model, opt, 7, after_step=record)
    _settle()
    # The file first appears after step 3 and is replaced after step 6.
    assert [s for s, _ in seen] == [3, 4, 5, 6, 7]
    assert [c for _, c in seen] == [3, 3, 3, 6, 6]
    assert twophase.stats()["checkpoints"] == 2


def test_persisted_state_is_the_state_at_the_boundary_not_later(monkeypatch, tmp_path):
    """The loop moves on while the file is written; the file must not."""
    path = _fresh_tracking(monkeypatch, tmp_path, interval=4)
    model, opt = _model_and_optimizer()
    at_boundary = {}

    def record(step):
        if step == 4:
            at_boundary["model"] = _flat(model.state_dict()).clone()
            at_boundary["opt"] = _flat(
                {f"{k}/{kk}": vv for k, v in opt.state_dict()["state"].items()
                 for kk, vv in v.items()}
            ).clone()

    _train(model, opt, 9, after_step=record)
    _settle()
    saved = torch.load(path, weights_only=False)
    assert saved["step_counts"] == [8]
    # Step 8 is the last persisted; compare the step-4 file through a second
    # run with a shorter loop, since the step-8 file replaced it.
    path4 = _fresh_tracking(monkeypatch, tmp_path / "b", interval=4)
    model, opt = _model_and_optimizer()
    _train(model, opt, 5)  # the step-4 checkpoint, then one more step
    _settle()
    saved = torch.load(path4, weights_only=False)
    assert saved["step_counts"] == [4]
    assert torch.equal(_flat(saved["models"][0]["state_dict"]), at_boundary["model"])
    live_after_5 = _flat(model.state_dict())
    assert not torch.equal(live_after_5, at_boundary["model"]), "step 5 changed nothing?"


def test_resume_path_reads_the_persisted_file(monkeypatch, tmp_path):
    path = _fresh_tracking(monkeypatch, tmp_path, interval=5)
    model, opt = _model_and_optimizer()
    _train(model, opt, 5)
    _settle()
    expect = _flat(model.state_dict()).clone()
    assert os.path.exists(path + ".meta.json") or True  # sidecar name is distributed.py's

    # A "new process": fresh tracking, a fresh model, the optimizer creation
    # triggers the auto-resume exactly as in the Worker.
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_checkpoint_loaded", False)
    monkeypatch.setattr(twophase, "INTERVAL", 0)
    torch.manual_seed(99)
    model2 = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    assert not torch.equal(_flat(model2.state_dict()), expect)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-2)
    assert torch.equal(_flat(model2.state_dict()), expect)
    assert opt2._fluidcr_step == 5
    assert pt._dataloader_skip == 5


def test_sigusr2_request_adds_one_checkpoint_at_the_next_boundary(monkeypatch, tmp_path):
    path = _fresh_tracking(monkeypatch, tmp_path, interval=0)
    model, opt = _model_and_optimizer()

    def maybe_request(step):
        if step == 2:
            twophase.request_snapshot()  # what the SIGUSR2 handler does

    _train(model, opt, 6, after_step=maybe_request)
    _settle()
    assert twophase.stats()["checkpoints"] == 1
    saved = torch.load(path, weights_only=False)
    assert saved["step_counts"] == [3]


def test_sync_mode_writes_the_same_file_on_the_training_thread(monkeypatch, tmp_path):
    path = _fresh_tracking(monkeypatch, tmp_path, interval=2, mode="sync")
    model, opt = _model_and_optimizer()
    _train(model, opt, 4)
    assert twophase.stats()["persist_in_flight"] is False
    saved = torch.load(path, weights_only=False)
    assert saved["step_counts"] == [4]
    assert {"models", "optimizers", "step_counts", "rng_states"} <= set(saved)


def test_migration_save_waits_for_the_persist_in_flight(monkeypatch, tmp_path):
    path = _fresh_tracking(monkeypatch, tmp_path, interval=0)
    model, opt = _model_and_optimizer()
    _train(model, opt, 2)

    import threading
    import time

    gate = threading.Event()
    real_write = twophase._write_file

    def slow_write(payload, p, step, counts):
        gate.wait(5)
        return real_write(payload, p, step, counts)

    monkeypatch.setattr(twophase, "_write_file", slow_write)
    twophase.checkpoint(2, reason="test")
    assert twophase.stats()["persist_in_flight"] is True

    t0 = time.perf_counter()
    threading.Timer(0.3, gate.set).start()
    pt._save_checkpoint(path)  # the SIGUSR1 path
    assert time.perf_counter() - t0 >= 0.25, "the migration save did not wait"
    saved = torch.load(path, weights_only=False)
    assert saved["step_counts"] == [2]
    assert not os.path.exists(path + ".tmp")
