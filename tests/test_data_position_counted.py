"""Where the run is in its data is measured, not inferred from the step count.

The saved position used to be optimizer_steps * gradient_accumulation_steps.
That assumes every optimizer step consumed exactly that many batches, which is
false twice over: fp16 skips a step whenever the loss scaler overflows, and the
last accumulation window of an epoch is short. Either way the resumed run
rewinds too far and trains on batches it already saw.

    pytest tests/test_data_position_counted.py
"""

import os
import sys
import weakref

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

import fluidcr  # noqa: E402,F401
from fluidcr.backends import pytorch as pt  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(pt, "_tracked_scalers", [])
    monkeypatch.setattr(pt, "_dataloader_skip", 0)
    monkeypatch.setattr(pt, "_saved_epoch", 0)
    monkeypatch.setattr(pt, "_steps_per_epoch", 10)
    monkeypatch.setattr(pt, "_gradient_accumulation_steps", 2)
    monkeypatch.setattr(pt, "_batches_consumed", 0, raising=False)
    monkeypatch.setattr(pt, "_batches_at_last_update", None, raising=False)
    monkeypatch.setattr(pt, "_collect_rng_states", lambda: {})
    yield


def training_setup():
    """A 10-batch epoch and an optimizer FluidCR tracks."""
    loader = torch.utils.data.DataLoader(list(range(20)), batch_size=2)
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    pt._tracked_models = [weakref.ref(model)]
    pt._tracked_optimizers = [weakref.ref(opt)]
    return loader, model, opt


def test_the_saved_position_is_the_batch_count_at_the_last_update():
    loader, _model, opt = training_setup()
    batches = iter(loader)

    for _ in range(8):
        next(batches)
    opt.step()  # one optimizer step, but eight batches went into it

    payload = pt._checkpoint_payload()

    assert payload["step_in_epoch"] == 8


def test_batches_consumed_after_the_last_update_are_not_counted():
    """A checkpoint rewinds to the last completed update, so its batches replay."""
    loader, _model, opt = training_setup()
    batches = iter(loader)

    for _ in range(4):
        next(batches)
    opt.step()
    next(batches)  # mid-accumulation when the checkpoint lands

    payload = pt._checkpoint_payload()

    assert payload["step_in_epoch"] == 4


def test_a_lookahead_wrapper_does_not_inflate_the_count():
    """accelerate's DataLoaderShard holds one batch back to spot the epoch end.

    Counting the loader it wraps therefore runs one batch ahead of what the
    training loop has actually been handed.
    """
    accelerate_loader = pytest.importorskip("accelerate.data_loader")
    _loader, _model, opt = training_setup()
    shard = accelerate_loader.DataLoaderShard(list(range(20)), batch_size=2)

    batches = iter(shard)
    for _ in range(4):
        next(batches)
    opt.step()

    payload = pt._checkpoint_payload()

    assert payload["step_in_epoch"] == 4


def test_counting_does_not_hide_the_dataloader_iterators_own_attributes():
    """Counting wraps the iterator, so it has to stay the iterator it wrapped.

    FluidCR's own child-cleanup path reads ``_workers`` off a DataLoader
    iterator, and so does anything else that reaches into one.
    """
    loader = torch.utils.data.DataLoader(list(range(20)), batch_size=2)

    batches = iter(loader)

    assert batches._index_sampler is loader._index_sampler
    assert len(list(batches)) == 10


def test_a_second_checkpoint_after_a_restore_keeps_the_epoch():
    """Migrations repeat: the position after one restore must survive the next save.

    The count is the run's total, so a restore into epoch 2 has to seed it with
    every batch of the epochs already done, not only those of the current one.
    """
    pt.apply_resume_position({"epoch": 2, "step_in_epoch": 3, "steps_per_epoch": 10})
    loader, _model, opt = training_setup()
    batches = iter(loader)  # skips the 3 batches of epoch 2 already done

    next(batches)
    opt.step()

    payload = pt._checkpoint_payload()

    assert (payload["epoch"], payload["step_in_epoch"]) == (2, 4)


def test_enumerate_over_a_lookahead_wrapper_counts_what_was_handed_out():
    """enumerate() does not go through FluidCR's iter() proxy.

    The skip still lands, because the loader underneath is patched and the
    wrapper's one-batch lag cancels it out. The count does not: it is taken
    from the loader underneath, which runs a batch ahead of the training loop.
    """
    accelerate_loader = pytest.importorskip("accelerate.data_loader")
    _loader, _model, opt = training_setup()
    shard = accelerate_loader.DataLoaderShard(list(range(20)), batch_size=2)

    handed_out = 0
    for _i, _batch in enumerate(shard):
        handed_out += 1
        if handed_out == 4:
            break
    opt.step()

    assert pt._batches_at_last_update == handed_out
