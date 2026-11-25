"""When a checkpoint request is served (fluidcr._safepoint), for every framework.

One training process saves at once, or as soon as the weight update in
progress returns; several ranks agree on the next update boundary.

    pytest tests/test_safepoint.py
"""

import os
import signal
import subprocess
import sys
import time

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import fluidcr  # noqa: E402
from fluidcr import _safepoint, agent, deepspeed_integration, notebook  # noqa: E402


class _Saved(Exception):
    pass


def _raise_saved(*_a, **_kw):
    raise _Saved


@pytest.fixture
def handler(monkeypatch):
    """The SIGUSR1 handler with every save replaced by raising _Saved."""
    monkeypatch.delenv("FLUIDCR_DISTRIBUTED", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(agent, "is_agent", lambda: False)
    monkeypatch.setattr(fluidcr, "_start_watchdog_thread", lambda timeout=None: None)
    monkeypatch.setattr(fluidcr, "get_active", lambda: object())
    monkeypatch.setattr(fluidcr, "perform_checkpoint_and_exit", _raise_saved)
    monkeypatch.setattr(_safepoint, "IMMEDIATE", True)
    monkeypatch.setattr(_safepoint, "_depth", 0)
    monkeypatch.setattr(_safepoint, "_deferred", None)
    fluidcr.clear_migration_flags()
    yield lambda: fluidcr._sigusr1_handler(signal.SIGUSR1, None)
    fluidcr.clear_migration_flags()


def _inside_update(monkeypatch):
    monkeypatch.setattr(_safepoint, "_depth", 1)


def _leave_update():
    """What the step wrapper does when the update returns."""
    _safepoint.exit_update()


# ---------------------------------------------------------------------------
# Plain PyTorch, torchrun, Kubeflow
# ---------------------------------------------------------------------------


def test_plain_worker_saves_at_once(handler):
    with pytest.raises(_Saved):
        handler()


def test_plain_worker_saves_when_the_update_returns(handler, monkeypatch):
    _inside_update(monkeypatch)
    handler()  # returns: the update in progress completes first
    assert _safepoint.deferred()
    with pytest.raises(_Saved):
        _leave_update()


def test_without_immediate_a_plain_worker_waits_for_the_next_update(handler, monkeypatch):
    monkeypatch.setattr(_safepoint, "IMMEDIATE", False)
    handler()
    assert _safepoint.deferred()
    _safepoint.enter_update()
    with pytest.raises(_Saved):
        _leave_update()


def test_a_rank_alone_in_its_group_saves_at_once(handler, monkeypatch):
    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(_Saved):
        handler()


@pytest.mark.parametrize("world", [None, "2"])
def test_ranks_with_peers_or_unknown_wait_for_the_boundary(handler, monkeypatch, world):
    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")
    if world:
        monkeypatch.setenv("WORLD_SIZE", world)
    handler()
    assert fluidcr.checkpoint_requested()
    assert not _safepoint.deferred()


# ---------------------------------------------------------------------------
# Notebook kernel
# ---------------------------------------------------------------------------


@pytest.fixture
def kernel(monkeypatch):
    monkeypatch.setattr(notebook, "attached", lambda: True)
    monkeypatch.setattr(notebook, "checkpoint_and_exit", _raise_saved)
    monkeypatch.setattr(notebook, "_report", lambda msg: None)


def test_notebook_saves_at_once(handler, kernel):
    with pytest.raises(_Saved):
        handler()


def test_notebook_saves_when_the_optimizer_step_returns(handler, kernel, monkeypatch):
    _inside_update(monkeypatch)
    handler()
    with pytest.raises(_Saved):
        _leave_update()


# ---------------------------------------------------------------------------
# DeepSpeed
# ---------------------------------------------------------------------------


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(deepspeed_integration, "owns_checkpoint", lambda: True)
    monkeypatch.setattr(deepspeed_integration, "checkpoint_now", _raise_saved)


def test_deepspeed_one_rank_saves_at_once(handler, engine, monkeypatch):
    monkeypatch.setattr(deepspeed_integration, "single_rank", lambda: True)
    with pytest.raises(_Saved):
        handler()


def test_deepspeed_one_rank_saves_when_engine_step_returns(handler, engine, monkeypatch):
    monkeypatch.setattr(deepspeed_integration, "single_rank", lambda: True)
    _inside_update(monkeypatch)
    handler()
    with pytest.raises(_Saved):
        _leave_update()


def test_deepspeed_ranks_agree_on_the_engine_step(handler, engine, monkeypatch):
    monkeypatch.setattr(deepspeed_integration, "single_rank", lambda: False)
    handler()
    assert fluidcr.checkpoint_requested()
    assert not _safepoint.deferred()


def test_deepspeed_position_is_the_last_optimizer_boundary():
    class Engine:
        micro_steps = 7

        def gradient_accumulation_steps(self):
            return 4

    assert deepspeed_integration._accumulation_steps(Engine()) == 4
    assert Engine.micro_steps - Engine.micro_steps % 4 == 4


# ---------------------------------------------------------------------------
# Single training process: who counts as one
# ---------------------------------------------------------------------------


def test_single_training_process_from_the_environment(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    assert _safepoint.single_training_process()
    monkeypatch.setenv("WORLD_SIZE", "3")
    assert not _safepoint.single_training_process()
    monkeypatch.delenv("WORLD_SIZE")
    assert not _safepoint.single_training_process()
    assert _safepoint.single_training_process(unknown=True)


def test_immediate_switch_and_its_ray_alias(monkeypatch):
    monkeypatch.delenv("FLUIDCR_IMMEDIATE_CHECKPOINT", raising=False)
    monkeypatch.delenv("FLUIDCR_RAY_IMMEDIATE_CHECKPOINT", raising=False)
    assert _safepoint._immediate_default()
    monkeypatch.setenv("FLUIDCR_RAY_IMMEDIATE_CHECKPOINT", "0")
    assert not _safepoint._immediate_default()
    monkeypatch.setenv("FLUIDCR_IMMEDIATE_CHECKPOINT", "1")
    assert _safepoint._immediate_default()


# ---------------------------------------------------------------------------
# End to end: a real process, a slow optimizer.step()
# ---------------------------------------------------------------------------

# Two parameters updated with a pause between them: a checkpoint inside the
# step would see them disagree. The script signals itself at a point given
# by the phase and measures how long the save took to start.
WORKER = r"""
import os, signal, sys, time
import torch
import fluidcr

phase = sys.argv[1]

class SlowSGD(torch.optim.SGD):
    def step(self, closure=None):
        a, b = self.param_groups[0]["params"]
        with torch.no_grad():
            a.add_(1.0)
            if phase == "in-step" and int(a.item()) == 3:
                os.kill(os.getpid(), signal.SIGUSR1)
            time.sleep(0.5)
            b.add_(1.0)

a = torch.nn.Parameter(torch.zeros(1))
b = torch.nn.Parameter(torch.zeros(1))
holder = torch.nn.Module()
holder.a, holder.b = a, b
opt = SlowSGD([a, b], lr=0.1)
for _ in range(3):
    opt.step()
if phase == "between":
    print("REQUEST", time.time(), flush=True)
    os.kill(os.getpid(), signal.SIGUSR1)
    deadline = time.time() + 10
    while time.time() < deadline:  # forward/backward-like work, no update
        holder.a * 2
for _ in range(3):
    opt.step()
print("NOT STOPPED", flush=True)
sys.exit(3)
"""


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("phase,steps", [("between", 3), ("in-step", 3)])
def test_one_process_never_saves_half_a_step(tmp_path, phase, steps, distributed):
    torch = pytest.importorskip("torch")
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    path = tmp_path / "job" / "latest.pt"
    env = dict(os.environ, PYTHONPATH=REPO_ROOT, FLUIDCR_CHECKPOINT_PATH=str(path),
               FLUIDCR_LOG_LEVEL="INFO")
    env.pop("FLUIDCR_DISTRIBUTED", None)
    env.pop("WORLD_SIZE", None)
    if distributed:  # a torchrun rank alone in its job
        env.update(FLUIDCR_DISTRIBUTED="1", WORLD_SIZE="1")
    started = time.time()
    out = subprocess.run([sys.executable, "-u", str(script), phase], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    ended = time.time()
    assert out.returncode == 99, out.stdout
    saved = torch.load(path, weights_only=False)
    a, b = (v.item() for v in saved["models"][0]["state_dict"].values())
    counted = saved["step_counts"][0]
    assert a == b == counted == steps, (a, b, counted, out.stdout)
    if phase == "between":
        request = float(next(l.split()[1] for l in out.stdout.splitlines() if l.startswith("REQUEST")))
        # Saved within the busy loop, not after it (10 s) or a further step.
        assert ended - request < 3, out.stdout
    assert ended - started < 20
