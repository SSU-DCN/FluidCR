"""Releasing the GPU before a migration does not copy the model to the host.

perform_checkpoint_and_exit saves, releases the GPU and then calls
exit_for_checkpoint, so anything copied to host memory here is freed moments
later without being read. The copy is a full device-to-host pass over every
parameter -- half a second for a 0.5B model, proportionally more for an LLM --
inside the window the watchdog is counting.

    pytest tests/test_gpu_release_cost.py
"""

import os
import sys
import weakref

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

import fluidcr  # noqa: E402,F401
from fluidcr.backends import pytorch as pt  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the release path is a CUDA teardown"
)


def test_the_release_leaves_the_model_where_it_is(monkeypatch):
    model = torch.nn.Linear(16, 16).cuda()
    monkeypatch.setattr(pt, "_tracked_models", [weakref.ref(model)])

    pt._release_gpu()

    assert next(model.parameters()).is_cuda


def test_the_release_still_empties_the_cache(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_models", [])
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))

    pt._release_gpu()

    assert emptied == [1]
