"""The force-exit watchdog has to outlast the save it is guarding.

The watchdog is armed before the save and force-exits the process when it
fires. A flat 60 s is generous for an MLP and far too short for an LLM: writing
a 7B model's weights and AdamW state is tens of GB, so the watchdog kills the
save halfway and the Launcher hands the next worker a truncated checkpoint.

    pytest tests/test_checkpoint_watchdog_budget.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fluidcr  # noqa: E402

GB = 1000 ** 3


def test_a_small_checkpoint_keeps_the_short_budget():
    assert fluidcr.checkpoint_watchdog_timeout(200 * 1000 * 1000) == pytest.approx(60, abs=10)


def test_the_budget_covers_writing_the_payload_out():
    """A 7B model in fp32 with AdamW state is about 84 GB."""
    budget = fluidcr.checkpoint_watchdog_timeout(84 * GB)

    assert budget > 60
    assert budget >= 84 * GB / fluidcr.SLOWEST_CHECKPOINT_WRITE_BYTES_PER_SEC


def test_an_explicit_timeout_still_wins(monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_WATCHDOG_TIMEOUT", "120")

    assert fluidcr.checkpoint_watchdog_timeout(84 * GB) == 120


def test_an_unknown_size_falls_back_to_the_flat_budget():
    assert fluidcr.checkpoint_watchdog_timeout(None) == pytest.approx(60, abs=10)


torch = pytest.importorskip("torch")

from fluidcr.backends import pytorch as pt  # noqa: E402


def test_the_backend_estimates_what_the_checkpoint_will_weigh(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    model = torch.nn.Linear(1000, 1000)  # 1,001,000 parameters, fp32
    import weakref

    monkeypatch.setattr(pt, "_tracked_models", [weakref.ref(model)])

    estimate = pt.estimated_checkpoint_bytes()

    assert estimate >= 1_001_000 * 4


def test_the_armed_budget_grows_with_what_is_tracked(monkeypatch):
    monkeypatch.delenv("FLUIDCR_CHECKPOINT_WATCHDOG_TIMEOUT", raising=False)
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    import weakref

    big = torch.nn.Linear(4000, 4000)  # ~64 MB of fp32 weights
    monkeypatch.setattr(pt, "_tracked_models", [weakref.ref(big)])
    with_model = fluidcr._watchdog_limit(None)

    monkeypatch.setattr(pt, "_tracked_models", [])
    without_model = fluidcr._watchdog_limit(None)

    assert with_model > without_model
