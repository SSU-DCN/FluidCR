"""The ``/metrics`` page: counters recorded by the worker, rendered by the launcher.

No torch and no GPU required -- the counters are a file next to the note.

    pytest tests/test_metrics.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import metrics  # noqa: E402


def _setup(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(tmp_path / "latest.pt"))
    monkeypatch.setenv("FLUIDCR_METRICS_NAME", "metrics.test.json")
    metrics.reset()


def _lines(text: str):
    return [line for line in text.splitlines() if not line.startswith("#")]


def test_empty_counters_render_every_family(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    text = metrics.render({"status": "Training", "worker_step": 42, "workers": [1]})
    lines = _lines(text)
    assert 'fluidcr_stage{stage="Training"} 1' in lines
    assert 'fluidcr_stage{stage="Parked"} 0' in lines
    assert "fluidcr_step 42" in lines
    assert 'fluidcr_checkpoints_total{kind="persist"} 0' in lines
    assert 'fluidcr_last_checkpoint_step{kind="persist"} 0' in lines
    assert 'fluidcr_last_checkpoint_step{kind="migration"} 0' in lines
    assert "fluidcr_snapshot_issues_total 0" in lines
    assert text.endswith("\n")


def test_persist_and_wait_are_counted(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    metrics.record_snapshot_wait(0.0)
    metrics.record_snapshot_wait(2.5)
    metrics.record_persist(step=100, size=1_000_000, copy_wait=0.1, write=10.0, total=10.1)
    metrics.record_persist(step=200, size=1_000_000, copy_wait=0.2, write=11.0, total=11.2)
    lines = _lines(metrics.render({"status": "Persisting"}))
    assert 'fluidcr_checkpoints_total{kind="persist"} 2' in lines
    assert 'fluidcr_checkpoint_bytes_total{kind="persist"} 2000000' in lines
    assert "fluidcr_snapshot_waits_total 2" in lines
    assert "fluidcr_snapshot_wait_seconds_total 2.5" in lines
    assert "fluidcr_last_snapshot_wait_seconds 2.5" in lines
    assert 'fluidcr_last_checkpoint_step{kind="persist"} 200' in lines
    assert any(line.startswith('fluidcr_last_checkpoint_seconds{kind="persist"} 11.2') for line in lines)
    assert os.path.exists(tmp_path / "metrics.test.json")


def test_counters_survive_a_new_worker(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    metrics.record_migration(step=300, size=5, seconds=1.0)
    metrics.reset()  # the next worker process starts here
    metrics.record_persist(step=400, size=5, copy_wait=0.0, write=1.0, total=1.0)
    lines = _lines(metrics.render({"status": "Training"}))
    assert 'fluidcr_checkpoints_total{kind="migration"} 1' in lines
    assert 'fluidcr_checkpoints_total{kind="persist"} 1' in lines
    assert 'fluidcr_last_checkpoint_step{kind="persist"} 400' in lines


def test_last_values_are_kept_per_kind(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    metrics.record_snapshot_issue(2.75)
    metrics.record_persist(step=23, size=10, copy_wait=0.0, write=11.0, total=11.0)
    metrics.record_snapshot_issue(0.01)
    metrics.record_migration(step=34, size=12, seconds=11.4)
    lines = _lines(metrics.render({"status": "Parked"}))
    # The migration does not replace the last persist.
    assert 'fluidcr_last_checkpoint_step{kind="persist"} 23' in lines
    assert 'fluidcr_last_checkpoint_seconds{kind="persist"} 11.0' in lines
    assert 'fluidcr_last_checkpoint_step{kind="migration"} 34' in lines
    assert 'fluidcr_last_checkpoint_bytes{kind="sync"} 0' in lines
    assert "fluidcr_snapshot_issues_total 2" in lines
    assert "fluidcr_snapshot_issue_seconds_total 2.76" in lines
    assert "fluidcr_last_snapshot_issue_seconds 0.01" in lines


def test_file_without_per_kind_records_keeps_its_last_checkpoint(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    (tmp_path / "metrics.test.json").write_text(
        '{"last_checkpoint": {"kind": "migration", "step": 34, "bytes": 5, "seconds": 1.5, "finished_at": 9.0}}'
    )
    lines = _lines(metrics.render({"status": "Training"}))
    assert 'fluidcr_last_checkpoint_step{kind="migration"} 34' in lines
    assert 'fluidcr_last_checkpoint_step{kind="persist"} 0' in lines


def test_unreadable_file_falls_back_to_defaults(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    (tmp_path / "metrics.test.json").write_text("not json")
    assert metrics.read_counters()["checkpoints"]["persist"] == 0
