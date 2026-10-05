"""Test the ``/status`` snapshot that external controllers poll to sequence a
migration.

The TrainingCheckpoint controller must not take a CRIU checkpoint until the
target rank has saved its state and released its GPU. ``own_lock`` together with
``gpu_workers_alive == 0`` is that signal; dumping earlier captures a process
still holding GPU memory and produces an unrestorable archive.

No torch and no GPU required -- everything here is filesystem state.

    pytest tests/test_ctrl_status.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import ctrl  # noqa: E402
from fluidcr import distributed  # noqa: E402


def _setup(tmp_path, monkeypatch, rank: int = 1):
    """Point ctrl at a throwaway PVC root laid out like the DDP example."""
    rank_dir = tmp_path / f"rank{rank}"
    rank_dir.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()

    monkeypatch.delenv("FLUIDCR_CHECKPOINT_DIR", raising=False)
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(rank_dir / "latest.pt"))
    monkeypatch.setattr(ctrl, "_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(ctrl, "_WORKER_REGISTRY_DIR", str(registry))
    return rank_dir


def test_parked_when_lock_present_and_no_gpu_worker(tmp_path, monkeypatch):
    rank_dir = _setup(tmp_path, monkeypatch)
    (rank_dir / "lock").write_text("")

    snap = ctrl.status_snapshot()

    assert snap["checkpoint_dir"] == str(rank_dir)
    assert snap["own_lock"] is True
    assert snap["own_pause_lock"] is False
    assert snap["gpu_workers_alive"] == 0
    assert snap["locks"] == [str(rank_dir / "lock")]


def test_not_parked_before_the_lock_appears(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)

    snap = ctrl.status_snapshot()

    assert snap["own_lock"] is False
    assert snap["locks"] == []


def test_not_parked_while_a_worker_still_holds_its_gpu(tmp_path, monkeypatch):
    rank_dir = _setup(tmp_path, monkeypatch)
    (rank_dir / "lock").write_text("")
    # A live registration: both PIDs must exist in /proc to survive pruning.
    ctrl.register_worker_pid(os.getpid(), os.getpid())
    monkeypatch.setattr(ctrl, "_pid_uses_gpu", lambda _pid: True)

    snap = ctrl.status_snapshot()

    # The lock is there, but the worker has not exited: not safe to dump yet.
    assert snap["own_lock"] is True
    assert snap["gpu_workers_alive"] == 1
    assert snap["workers"] == [
        {"launcher_pid": os.getpid(), "worker_pid": os.getpid(), "uses_gpu": True}
    ]


def test_survivor_reports_its_pause_lock(tmp_path, monkeypatch):
    rank_dir = _setup(tmp_path, monkeypatch, rank=0)
    (rank_dir / "pause-lock").write_text("")

    snap = ctrl.status_snapshot()

    assert snap["own_pause_lock"] is True
    assert snap["own_lock"] is False
    assert snap["pause_locks"] == [str(rank_dir / "pause-lock")]


def test_reports_manifest_and_generation(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    distributed.write_manifest([1, 2])
    generation = distributed.bump_generation()

    snap = ctrl.status_snapshot()

    assert snap["manifest"] == {"targets": [1, 2]}
    assert snap["generation"] == generation


def test_manifest_absent_is_reported_as_none(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)

    assert ctrl.status_snapshot()["manifest"] is None


# Locks live on the shared PVC, so one pod's snapshot sees the whole world.
def test_locks_cover_every_rank_on_the_shared_pvc(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, rank=1)
    other = tmp_path / "rank2"
    other.mkdir()
    (other / "lock").write_text("")
    (tmp_path / "rank1" / "lock").write_text("")

    snap = ctrl.status_snapshot()

    assert snap["locks"] == [
        str(tmp_path / "rank1" / "lock"),
        str(other / "lock"),
    ]
    assert snap["own_lock"] is True


# ---------------------------------------------------------------------------
# Lock age -- what separates a fresh park from a lock nobody cleaned up
# ---------------------------------------------------------------------------


def test_lock_age_absent_without_a_lock(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)

    assert ctrl.status_snapshot()["own_lock_age_seconds"] is None


def test_fresh_lock_reports_a_small_age(tmp_path, monkeypatch):
    rank_dir = _setup(tmp_path, monkeypatch)
    (rank_dir / "lock").write_text("")

    snap = ctrl.status_snapshot()

    assert snap["own_lock"] is True
    assert 0 <= snap["own_lock_age_seconds"] < 30


# The false positive this field exists to catch: a lock abandoned by an earlier
# round satisfies own_lock, and gpu_workers_alive is also 0 between workers, so
# without the age a controller would read this as "parked, safe to dump".
def test_stale_lock_reports_a_large_age(tmp_path, monkeypatch):
    rank_dir = _setup(tmp_path, monkeypatch)
    lock = rank_dir / "lock"
    lock.write_text("")
    long_ago = time.time() - 3600
    os.utime(lock, (long_ago, long_ago))

    snap = ctrl.status_snapshot()

    assert snap["own_lock"] is True
    assert snap["gpu_workers_alive"] == 0
    assert snap["own_lock_age_seconds"] > 3000


# ---------------------------------------------------------------------------
# Saved training step -- the cross-rank consistency signal
# ---------------------------------------------------------------------------


def test_own_step_absent_without_a_sidecar(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)

    snap = ctrl.status_snapshot()

    assert snap["own_global_step"] is None
    assert snap["own_checkpoint_saved_at"] is None
    assert snap["checkpoint_steps"] == {}


def test_own_step_read_from_the_sidecar(tmp_path, monkeypatch):
    rank_dir = _setup(tmp_path, monkeypatch)
    distributed.write_checkpoint_meta(str(rank_dir / "latest.pt"), 14270, [14270])

    snap = ctrl.status_snapshot()

    assert snap["own_global_step"] == 14270
    assert snap["own_checkpoint_saved_at"] > 0


def test_checkpoint_steps_cover_the_whole_world(tmp_path, monkeypatch):
    rank_dir = _setup(tmp_path, monkeypatch, rank=1)
    other = tmp_path / "rank2"
    other.mkdir()
    distributed.write_checkpoint_meta(str(rank_dir / "latest.pt"), 14270, [14270])
    distributed.write_checkpoint_meta(str(other / "latest.pt"), 14270, [14270])

    assert ctrl.status_snapshot()["checkpoint_steps"] == {
        "rank1": 14270,
        "rank2": 14270,
    }


def test_checkpoint_steps_expose_a_diverged_rank(tmp_path, monkeypatch):
    rank_dir = _setup(tmp_path, monkeypatch, rank=1)
    other = tmp_path / "rank2"
    other.mkdir()
    distributed.write_checkpoint_meta(str(rank_dir / "latest.pt"), 14270, [14270])
    distributed.write_checkpoint_meta(str(other / "latest.pt"), 720, [720])

    steps = ctrl.status_snapshot()["checkpoint_steps"]

    assert steps == {"rank1": 14270, "rank2": 720}
    assert len(set(steps.values())) > 1


def test_corrupt_sidecar_does_not_break_the_snapshot(tmp_path, monkeypatch):
    rank_dir = _setup(tmp_path, monkeypatch)
    with open(str(rank_dir / "latest.pt") + ".meta.json", "w") as fh:
        fh.write("{not json")

    snap = ctrl.status_snapshot()

    assert snap["own_global_step"] is None
    assert snap["checkpoint_steps"] == {}
