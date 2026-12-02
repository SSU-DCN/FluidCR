"""A checkpoint is never taken while a step is half-recorded.

FluidCR's safepoint covers the inside of optimizer.step(). The counters that
say where the run is are advanced after that call returns -- the LR scheduler,
then TrainerState.global_step -- so a request arriving in between is saved with
an optimizer that has taken N steps next to a scheduler that has taken N-1.
Measured on a small CPU model, a randomly timed SIGUSR1 landed in that window
5 times in 26.

    pytest tests/test_checkpoint_lands_at_a_complete_step.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import fluidcr  # noqa: E402,F401
from fluidcr import _safepoint  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402


class Blocks(torch.utils.data.Dataset):
    def __init__(self, n=64, seq=8, vocab=64):
        g = torch.Generator().manual_seed(0)
        self.data = torch.randint(0, vocab, (n, seq), generator=g)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, i):
        ids = self.data[i]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}


class Watcher(transformers.TrainerCallback):
    """Records whether a checkpoint would be allowed at each point of a step."""

    def __init__(self):
        self.at_optimizer_step = []
        self.at_step_end = []
        self.between_steps = []

    def on_optimizer_step(self, args, state, control, **kw):
        self.at_optimizer_step.append(_safepoint.in_update())
        return control

    def on_step_end(self, args, state, control, **kw):
        self.at_step_end.append(_safepoint.in_update())
        return control

    def on_pre_optimizer_step(self, args, state, control, **kw):
        self.between_steps.append(_safepoint.in_update())
        return control


def train(tmp_path, watcher, steps=4):
    config = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
    )
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"), per_device_train_batch_size=2,
        max_steps=steps, logging_steps=1000, save_strategy="no", report_to=[],
        use_cpu=True, disable_tqdm=True,
    )
    transformers.Trainer(
        model=transformers.AutoModelForCausalLM.from_config(config),
        args=args, train_dataset=Blocks(), callbacks=[watcher],
    ).train()


def test_a_request_between_the_optimizer_and_the_scheduler_waits(tmp_path):
    watcher = Watcher()

    train(tmp_path, watcher)

    assert all(watcher.at_optimizer_step), (
        "a checkpoint taken here saves an optimizer ahead of its scheduler"
    )


def test_the_step_is_released_once_it_is_fully_recorded(tmp_path):
    watcher = Watcher()

    train(tmp_path, watcher)

    assert not any(watcher.between_steps[1:]), (
        "the hold must end with the step, or a checkpoint can never be served"
    )


def test_the_hold_does_not_outlive_training(tmp_path):
    train(tmp_path, Watcher())

    assert not _safepoint.in_update()


@pytest.fixture
def plain_loop(monkeypatch):
    """The shape a hand-written loop has: opt.step() then sched.step()."""
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(_safepoint, "_depth", 0)
    monkeypatch.setattr(_safepoint, "_deferred", None)
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    return model, opt, sched


def test_a_plain_loop_holds_the_step_until_its_scheduler_has_stepped(plain_loop):
    _model, opt, sched = plain_loop

    opt.step()
    in_gap = _safepoint.in_update()
    sched.step()

    assert in_gap, "the scheduler is one behind the optimizer here"
    assert not _safepoint.in_update()


def test_a_loop_with_no_scheduler_is_never_held(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(_safepoint, "_depth", 0)
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    opt.step()

    assert not _safepoint.in_update()


def test_a_scheduler_that_does_not_step_every_update_does_not_hold_forever(plain_loop):
    """A per-epoch scheduler would otherwise block every checkpoint of the epoch."""
    _model, opt, _sched = plain_loop

    opt.step()
    opt.step()

    assert not _safepoint.in_update()


def test_the_update_depth_comes_back_to_zero_and_never_below(plain_loop):
    """Below zero, in_update() reads False while a step is running.

    A checkpoint served then would land in the middle of the weight update,
    which is the one thing the safepoint exists to prevent.
    """
    _model, opt, sched = plain_loop

    for _ in range(3):
        opt.step()
        sched.step()
    with_scheduler = _safepoint._depth

    for _ in range(3):
        opt.step()  # the scheduler stops following
    without_scheduler = _safepoint._depth

    assert with_scheduler == 0
    assert without_scheduler == 0
