"""Batches already skipped by the framework must not be skipped again.

A script that uses both FluidCR and the Trainer's own resume_from_checkpoint
gets two skips on the same loader: transformers wraps the loader in accelerate's
SkipDataLoader, and FluidCR then islices the same number of batches off that.
The epoch silently loses twice the batches it should.

    pytest tests/test_dataloader_skip_once.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
accelerate_loader = pytest.importorskip("accelerate.data_loader")

import fluidcr  # noqa: E402,F401  (patches builtins.iter, as in a real run)
from fluidcr.backends import pytorch as pt  # noqa: E402


@pytest.fixture(autouse=True)
def resumed_eight_batches_in(monkeypatch):
    monkeypatch.setattr(pt, "_dataloader_skip", 8)
    monkeypatch.setattr(pt, "_steps_per_epoch", None)
    yield


def batches(loader):
    # iter(), not a for loop: that is how Trainer._run_epoch enters the loader,
    # and a for loop goes straight to the type's __iter__ slot instead.
    return [int(b[0]) for b in iter(loader)]


def test_a_loader_that_already_skips_is_not_skipped_again():
    loader = accelerate_loader.SkipDataLoader(
        list(range(20)), skip_batches=8, batch_size=1
    )

    seen = batches(loader)

    assert seen[0] == 8
    assert len(seen) == 12


def test_the_skip_is_consumed_so_the_next_loader_is_not_skipped_either():
    already = accelerate_loader.SkipDataLoader(
        list(range(20)), skip_batches=8, batch_size=1
    )
    batches(already)

    plain = torch.utils.data.DataLoader(list(range(20)), batch_size=1)

    assert batches(plain)[0] == 0


def test_a_plain_loader_is_still_skipped():
    plain = torch.utils.data.DataLoader(list(range(20)), batch_size=1)

    assert batches(plain)[0] == 8


def test_the_position_is_still_counted_on_a_loader_that_skips_itself():
    """Declining to skip is not declining to track: the next checkpoint needs the position."""
    import torch

    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    pt._tracked_models = []
    pt._tracked_optimizers = []
    pt._batches_consumed = 0
    pt._batches_at_last_update = None
    loader = accelerate_loader.SkipDataLoader(
        list(range(20)), skip_batches=8, batch_size=1
    )

    it = iter(loader)
    for _ in range(3):
        next(it)
    opt.step()

    assert pt._batches_at_last_update == 3


def test_enumerate_resumes_an_accelerate_loader_like_iter_does():
    """The two builtins must agree on what a DataLoader is.

    enumerate() walks the MRO looking for torch's DataLoader; accelerate's
    wrappers do not subclass it, so enumerate missed them while iter() -- which
    matches on the module and class name -- did not. A hand-written loop using
    enumerate over a prepared loader then resumed at the wrong batch.
    """
    loader = accelerate_loader.DataLoaderShard(list(range(20)), batch_size=1)

    seen = [int(b[0]) for _i, b in enumerate(loader)]

    assert seen[0] == 8
    assert len(seen) == 12
