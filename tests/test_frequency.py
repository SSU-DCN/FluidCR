"""The automatic checkpoint interval (``fluidcr.frequency``).

The arithmetic is checked against the measured workloads of
checkpoint-frequency-adaptation.md, section 4; the policy is driven with
synthetic step and checkpoint records, no torch needed. The last test runs the
real two-phase path on CPU with ``FLUIDCR_CHECKPOINT_INTERVAL=auto``.

    pytest tests/test_frequency.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import frequency, metrics  # noqa: E402


def _setup(tmp_path, monkeypatch, overhead=0.05, window=5, profile_step=50, warmup=20, margin=1.2):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(tmp_path / "latest.pt"))
    monkeypatch.setenv("FLUIDCR_METRICS_NAME", "metrics.test.json")
    monkeypatch.setenv("FLUIDCR_STATUS_NAME", "status.test.json")
    monkeypatch.setattr(frequency, "AUTO", True)
    monkeypatch.setattr(frequency, "OVERHEAD", overhead)
    monkeypatch.setattr(frequency, "WINDOW", window)
    monkeypatch.setattr(frequency, "PROFILE_STEP", profile_step)
    monkeypatch.setattr(frequency, "WARMUP_STEPS", warmup)
    monkeypatch.setattr(frequency, "MARGIN", margin)
    monkeypatch.setattr(frequency, "MIN_INTERVAL", 1)
    monkeypatch.setattr(frequency, "MAX_INTERVAL", 1000)
    metrics.reset()
    frequency.reset()


# --- the arithmetic of section 4 ---------------------------------------------

S = dict(step_s=1.23, stall_s=0.15, persist_s=12.0)
L = dict(step_s=3.9, stall_s=0.7, persist_s=68.0)


def test_bounds_match_the_plan_table_without_margin():
    assert frequency.bounds(overhead=0.01, margin=1.0, **S) == (13, 10)
    assert frequency.bounds(overhead=0.05, margin=1.0, **S) == (3, 10)
    assert frequency.bounds(overhead=0.01, margin=1.0, **L) == (18, 18)
    assert frequency.bounds(overhead=0.05, margin=1.0, **L) == (4, 18)


def test_interval_is_the_larger_bound_with_the_margin(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    assert frequency.compute_interval(overhead=0.01, **S) == 13   # amortisation binds
    assert frequency.compute_interval(overhead=0.05, **S) == 12   # 1.2 * 12.15 / 1.23 = 11.9
    assert frequency.compute_interval(overhead=0.01, **L) == 22   # 1.2 * 68.7 / 3.9 = 21.1
    assert frequency.compute_interval(overhead=0.05, **L) == 22


def test_interval_is_clamped(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(frequency, "MIN_INTERVAL", 20)
    assert frequency.compute_interval(**S) == 20
    monkeypatch.setattr(frequency, "MIN_INTERVAL", 1)
    monkeypatch.setattr(frequency, "MAX_INTERVAL", 8)
    assert frequency.compute_interval(**S) == 8


# --- the policy, driven by hand ------------------------------------------------


def _steps(start, stop, step_s):
    for step in range(start, stop + 1):
        frequency.observe_step(step, duration=step_s)


def _checkpoint(step, stall, persist):
    frequency.begin_checkpoint(step, 0.0, stall)
    frequency.finish_checkpoint(step, persist)


def test_profiling_takes_two_checkpoints_then_holds(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, overhead=0.05)
    step_s, stall, persist = S["step_s"], S["stall_s"], S["persist_s"]
    for step in range(1, 50):
        frequency.observe_step(step, duration=step_s)
        assert not frequency.due(step)
    frequency.observe_step(50, duration=step_s)
    assert frequency.due(50)
    frequency.begin_checkpoint(50, 0.0, 1.4)          # buffer allocation, not representative
    assert not frequency.due(51)                      # nothing until the persist is in
    frequency.finish_checkpoint(50, persist)
    assert frequency.stats()["reason"] == "profiling"
    first = frequency.interval()
    assert first == 13                                # from the persist alone: 1.2 * 12 / 1.183 = 12.2
    next_step = 50 + first
    _steps(51, next_step - 1, step_s)
    assert not frequency.due(next_step - 1)
    frequency.observe_step(next_step, duration=step_s)
    assert frequency.due(next_step)
    _checkpoint(next_step, stall, persist)
    assert frequency.stats()["reason"] == "profiled"
    assert frequency.interval() == 12
    assert frequency.stats()["window"] == 1            # the first record was dropped


def _profiled(step_s, stall, persist, p=0.05):
    """Run profiling; returns the step of the last checkpoint."""
    _steps(1, 50, step_s)
    frequency.begin_checkpoint(50, 0.0, 1.4)
    frequency.finish_checkpoint(50, persist)
    k = frequency.interval()
    _steps(51, 50 + k, step_s)
    _checkpoint(50 + k, stall, persist)
    return 50 + k


def test_a_slower_persist_lengthens_the_interval_at_most_twofold(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, overhead=0.05)
    step_s, stall, persist = S["step_s"], S["stall_s"], S["persist_s"]
    last = _profiled(step_s, stall, persist)
    k = frequency.interval()
    assert k == 12
    # The storage halves: a persist takes 60 s. The window still holds the
    # 12 s profile record, so it asks for the mean: 1.2 * (36 + 0.15) / 1.23 = 36
    # steps, and the change is capped at twice the old value.
    _steps(last + 1, last + k, step_s)
    _checkpoint(last + k, stall, 60.0)
    assert frequency.interval() == 24
    assert frequency.stats()["reason"] == "persist"
    last += k
    k = 24
    # Window (12, 60, 60): mean 44 s asks for 43 steps, under the cap of 48.
    _steps(last + 1, last + k, step_s)
    _checkpoint(last + k, stall, 60.0)
    assert frequency.interval() in (43, 44)
    last += k
    k = frequency.interval()
    # Window (12, 60, 60, 60): mean 48 s asks for about 47.
    _steps(last + 1, last + k, step_s)
    _checkpoint(last + k, stall, 60.0)
    assert frequency.interval() in (47, 48)
    # Five 60 s records: 1.2 * 60.15 / 1.23 = 59, the steady answer.
    for _ in range(3):
        last += k
        k = frequency.interval()
        _steps(last + 1, last + k, step_s)
        _checkpoint(last + k, stall, 60.0)
    assert frequency.interval() == 59


def test_overhead_above_p_lengthens_the_interval(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, overhead=0.01)
    step_s, stall, persist = S["step_s"], S["stall_s"], S["persist_s"]
    last = _profiled(step_s, stall, persist, p=0.01)
    k = frequency.interval()
    assert k == 13
    # The stall triples (a wait for copies appears). Over the window of two
    # records the overhead is 0.6 s / 32 s = 1.9 % > 1 %, and the mean stall
    # of 0.3 s asks for 0.3 / (0.01 * 1.23) = 25 steps, under the cap of 26.
    _steps(last + 1, last + k, step_s)
    _checkpoint(last + k, 0.45, persist)
    assert frequency.interval() == 25
    assert frequency.stats()["reason"] == "overhead"


def test_shortening_needs_a_whole_window_of_lower_cost(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, overhead=0.05, window=3)
    step_s, stall = S["step_s"], S["stall_s"]
    last = _profiled(step_s, stall, 60.0)
    k = frequency.interval()
    assert k == 59
    # The interference goes away: persists take 12 s again.
    for i in range(3):
        _steps(last + 1, last + k, step_s)
        _checkpoint(last + k, stall, 12.0)
        last += k
        if i < 2:
            assert frequency.interval() == 59, f"shortened after {i + 1} fast persists"
    assert frequency.interval() == 30                  # at most halved
    assert frequency.stats()["reason"] == "relaxed"
    # The window stays full of fast records, so every further checkpoint
    # may halve again, down to the window's own answer of 12.
    k = 30
    _steps(last + 1, last + k, step_s)
    _checkpoint(last + k, stall, 12.0)
    last += k
    assert frequency.interval() == 15
    k = 15
    _steps(last + 1, last + k, step_s)
    _checkpoint(last + k, stall, 12.0)
    assert frequency.interval() == 12


def test_state_is_written_and_a_new_worker_resumes_from_it(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, overhead=0.05)
    step_s, stall, persist = S["step_s"], S["stall_s"], S["persist_s"]
    last = _profiled(step_s, stall, persist)
    assert frequency.interval() == 12
    stored = metrics.read_counters()["frequency"]
    assert stored["interval"] == 12
    assert stored["last_checkpoint_step"] == last
    assert stored["reason"] == "profiled"

    # The Worker exits for a migration and a new one starts from the file.
    frequency.reset()
    metrics.reset()
    frequency.observe_step(last, duration=step_s)
    assert frequency.interval() == 12
    assert frequency.stats()["reason"] == "restored"
    assert not frequency.due(last + 11)
    assert frequency.due(last + 12)

    page = metrics.render({"status": "Training", "worker_step": last, "workers": [1]})
    lines = [line for line in page.splitlines() if not line.startswith("#")]
    assert "fluidcr_checkpoint_interval_steps 12" in lines
    assert 'fluidcr_checkpoint_interval_changes_total{reason="profiled"} 1' in lines
    assert 'fluidcr_checkpoint_interval_changes_total{reason="restored"} 1' in lines


def test_restored_step_beyond_the_resume_point_is_forgiven(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    _profiled(S["step_s"], S["stall_s"], S["persist_s"])
    frequency.reset()
    metrics.reset()
    # The pod resumed from an older file: the training step is below the stored one.
    assert not frequency.due(30)
    assert frequency.stats()["last_checkpoint_step"] == 30
    assert frequency.due(42)


def test_off_when_not_auto(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(frequency, "AUTO", False)
    _steps(1, 100, 1.0)
    assert not frequency.due(100)
    _checkpoint(100, 0.1, 10.0)
    assert frequency.interval() is None
    assert frequency.note_suffix() == ""


# --- the real two-phase path on CPU --------------------------------------------


def test_auto_mode_drives_the_two_phase_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import fluidcr  # noqa: F401  (installs the patches)
    from fluidcr import _config, twophase
    from fluidcr.backends import pytorch as pt

    path = str(tmp_path / "job" / "latest.pt")
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", path)
    monkeypatch.setenv("FLUIDCR_METRICS_NAME", "metrics.test.json")
    monkeypatch.setenv("FLUIDCR_STATUS_NAME", "status.test.json")
    monkeypatch.setenv("FLUIDCR_PERSISTENT_CHECKPOINT", "1")
    monkeypatch.setattr(_config, "CHECKPOINT_PATH", path)
    monkeypatch.setattr(pt, "CHECKPOINT_PATH", path)
    monkeypatch.setattr(twophase, "CHECKPOINT_PATH", path)
    monkeypatch.setattr(twophase, "INTERVAL", 0)
    monkeypatch.setattr(twophase, "AUTO", True)
    monkeypatch.setattr(twophase, "MODE", "two-phase")
    monkeypatch.setattr(twophase, "_count", 0)
    monkeypatch.setattr(twophase, "_buffers", {})
    monkeypatch.setattr(twophase, "_persist_thread", None)
    monkeypatch.setattr(twophase, "_pending_event", None)
    monkeypatch.setattr(twophase, "_warned_no_persistent", True)
    monkeypatch.setattr(twophase, "_auto_checked", True)
    twophase._requested.clear()
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_checkpoint_loaded", False)
    monkeypatch.setattr(pt, "_dataloader_skip", 0)
    monkeypatch.setattr(frequency, "AUTO", True)
    monkeypatch.setattr(frequency, "PROFILE_STEP", 4)
    monkeypatch.setattr(frequency, "WARMUP_STEPS", 1)
    monkeypatch.setattr(frequency, "WINDOW", 2)
    monkeypatch.setattr(frequency, "MIN_INTERVAL", 2)
    monkeypatch.setattr(frequency, "MAX_INTERVAL", 6)
    metrics.reset()
    frequency.reset()

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    checkpoints_at = []
    for i in range(40):
        x = torch.randn(4, 8)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        before = twophase._count
        opt.step()
        if twophase._count > before:
            checkpoints_at.append(i + 1)
        twophase.wait_for_persist(timeout=30)

    assert checkpoints_at[0] == 4                      # the profiling checkpoint
    assert len(checkpoints_at) >= 4
    k = frequency.interval()
    assert k is not None and 2 <= k <= 6
    assert frequency.stats()["reason"] in ("profiled", "overhead", "persist", "relaxed")
    gaps = [b - a for a, b in zip(checkpoints_at[2:], checkpoints_at[3:])]
    assert all(2 <= g <= 6 for g in gaps), (checkpoints_at, gaps)
    assert os.path.exists(path)
    stored = metrics.read_counters()["frequency"]
    assert stored["interval"] == k
    assert twophase.stats()["auto"] is True
    assert twophase.stats()["interval"] == k
