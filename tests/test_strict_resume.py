"""A restore that did not happen must not look like one that did.

Today a failed ``load_state_dict`` is a warning, and the run then applies the
saved step count and the DataLoader skip anyway: the job trains from pretrained
weights while every observer -- the progress bar, the metadata sidecar, the
operator -- reports it is thousands of steps in.

    pytest tests/test_strict_resume.py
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
    monkeypatch.setattr(pt, "_steps_per_epoch", None)
    monkeypatch.setattr(pt, "_saved_epoch", 0)
    monkeypatch.delenv("FLUIDCR_STRICT_RESUME", raising=False)
    yield


def checkpoint_of_a_different_model():
    """A payload saved from a model whose shapes no longer match the script's."""
    saved = torch.nn.Linear(4, 4)
    return {
        "models": [{"idx": 0, "cls": "Linear", "state_dict": saved.state_dict()}],
        "optimizers": [],
        "lr_schedulers": [],
        "grad_scalers": [],
        "step_counts": [2000],
        "epoch": 3,
        "step_in_epoch": 7,
        "steps_per_epoch": 100,
        "rng_states": {},
    }


def track(model):
    pt._tracked_models = [weakref.ref(model)]
    return model


def test_a_model_that_cannot_be_restored_stops_the_run():
    model = track(torch.nn.Linear(8, 8))

    with pytest.raises(RuntimeError, match="model\\[0\\]"):
        pt._apply_checkpoint_payload(checkpoint_of_a_different_model())

    assert model is not None


def test_a_tolerated_failure_does_not_leave_the_run_claiming_the_saved_position(monkeypatch):
    monkeypatch.setenv("FLUIDCR_STRICT_RESUME", "0")
    _model = track(torch.nn.Linear(8, 8))

    pt._apply_checkpoint_payload(checkpoint_of_a_different_model())

    assert pt._dataloader_skip == 0
    assert pt._saved_epoch == 0
