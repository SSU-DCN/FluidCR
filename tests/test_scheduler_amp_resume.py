"""LR scheduler and AMP GradScaler state across a checkpoint/restore.

A migration target is a brand-new process: it rebuilds the scheduler and the
scaler from the training script, so whatever they had learned is gone unless
the checkpoint carries it. These tests pin that the checkpoint does.

Needs a real torch (no GPU):

    pytest tests/test_scheduler_amp_resume.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

import fluidcr  # noqa: E402,F401  (installs the torch patches, as in a real run)
from fluidcr.backends import pytorch as pt  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    """Each test tracks only the objects it builds itself."""
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [], raising=False)
    monkeypatch.setattr(pt, "_tracked_scalers", [], raising=False)
    monkeypatch.setattr(pt, "_pending_scheduler_states", None, raising=False)
    monkeypatch.setattr(pt, "_pending_scaler_states", None, raising=False)
    monkeypatch.setattr(pt, "_steps_per_epoch", None)
    monkeypatch.setattr(pt, "_saved_epoch", 0)
    monkeypatch.setattr(pt, "_dataloader_skip", 0)
    monkeypatch.setattr(pt, "_checkpoint_loaded", False)
    yield


def warmup_then_decay(step):
    """The shape every HF schedule has: linear warmup, then linear decay."""
    if step < 10:
        return step / 10.0
    return max(0.0, (40 - step) / 30.0)


def build(lr=0.1):
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_then_decay)
    return model, opt, sched


def test_checkpoint_payload_carries_lr_scheduler_state():
    _model, opt, sched = build()
    for _ in range(25):
        opt.step()
        sched.step()

    payload = pt._checkpoint_payload()

    assert payload["lr_schedulers"][0]["state_dict"]["last_epoch"] == 25


def test_restore_puts_the_scheduler_back_on_its_schedule():
    """A scheduler built after a restore continues the saved schedule, not a fresh one."""
    _model, opt, sched = build()
    for _ in range(25):
        opt.step()
        sched.step()
    lr_before = sched.get_last_lr()[0]
    payload = pt._checkpoint_payload()

    # The migration target rebuilds in the script's order: model, optimizer --
    # which is where FluidCR applies the checkpoint -- and only then the scheduler.
    import weakref

    model2 = torch.nn.Linear(4, 4)
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.1)
    pt._tracked_models = [weakref.ref(model2)]
    pt._tracked_optimizers = [weakref.ref(opt2)]
    pt._tracked_schedulers = []
    pt._apply_checkpoint_payload(payload)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, warmup_then_decay)

    assert sched2.last_epoch == 25
    assert sched2.get_last_lr()[0] == pytest.approx(lr_before)
    assert opt2.param_groups[0]["lr"] == pytest.approx(lr_before)


def scaler_settled_at(scale):
    """A GradScaler that has been through a real fp16 step and landed on *scale*."""
    scaler = torch.amp.GradScaler("cuda")
    model = torch.nn.Linear(4, 4).cuda()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(torch.randn(2, 4, device="cuda")).sum()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update(scale)
    # The caller keeps every object alive: FluidCR tracks them by weak reference,
    # so a scaler nobody holds is correctly absent from the checkpoint.
    return scaler, model, opt


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GradScaler needs a GPU")
def test_checkpoint_payload_carries_grad_scaler_state():
    _live = scaler_settled_at(1024.0)

    payload = pt._checkpoint_payload()

    assert payload["grad_scalers"][0]["state_dict"]["scale"] == 1024.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GradScaler needs a GPU")
def test_restore_puts_the_grad_scaler_back_at_its_learned_scale():
    """fp16 takes many steps to find its scale; a restore must not reset it."""
    _live = scaler_settled_at(1024.0)
    payload = pt._checkpoint_payload()
    fresh_scale = torch.amp.GradScaler("cuda").get_scale()

    pt._tracked_scalers = []
    pt._apply_checkpoint_payload(payload)
    restored = torch.amp.GradScaler("cuda")  # noqa: F841 -- adopts the parked state

    assert restored.get_scale() == 1024.0
    assert restored.get_scale() != fresh_scale


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GradScaler needs a GPU")
def test_a_scaler_built_before_the_checkpoint_is_read_still_gets_its_scale():
    """accelerate builds the scaler in Trainer.__init__, before the optimizer exists.

    FluidCR reads the checkpoint from Optimizer.__init__, so by then the scaler
    is already there and has nothing parked waiting for it.
    """
    _live = scaler_settled_at(1024.0)
    payload = pt._checkpoint_payload()

    pt._tracked_scalers = []
    early = torch.amp.GradScaler("cuda")
    pt._apply_checkpoint_payload(payload)

    assert early.get_scale() == 1024.0
