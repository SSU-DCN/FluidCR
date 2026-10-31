"""The checkpoint-stage monitor: the worker's note, the launcher's stage and the
decoder that turns both plus the lock into one status word.

No torch and no GPU required -- everything here is filesystem state and the
pure decoder.

    pytest tests/test_status_monitor.py
"""

import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import ctrl  # noqa: E402
from fluidcr import status  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_module_state(monkeypatch):
    monkeypatch.setattr(status, "_last_stage", None)
    monkeypatch.setattr(status, "_last_write", 0.0)
    monkeypatch.setattr(status, "_launcher_stage", None)
    monkeypatch.setattr(status, "_launcher_detail", "")
    monkeypatch.setattr(ctrl, "_OWN_CHECKPOINT_PATH", "")
    yield


def _setup(tmp_path, monkeypatch):
    """A pod's checkpoint directory, as the launcher and the worker see it."""
    job = tmp_path / "job"
    job.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()
    ckpt = str(job / "latest.pt")
    monkeypatch.delenv("FLUIDCR_CHECKPOINT_DIR", raising=False)
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", ckpt)
    monkeypatch.setenv("FLUIDCR_STATUS_NAME", "status.test.json")
    monkeypatch.setenv("FLUIDCR_LOCK_NAME", "lock")
    monkeypatch.setattr(ctrl, "_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(ctrl, "_WORKER_REGISTRY_DIR", str(registry))
    return job, ckpt


def _worker_alive(monkeypatch, gpu=True):
    ctrl.register_worker_pid(os.getpid(), os.getpid())
    monkeypatch.setattr(ctrl, "_pid_uses_gpu", lambda _pid: gpu)


# ---------------------------------------------------------------------------
# The note
# ---------------------------------------------------------------------------


def test_report_writes_the_note_next_to_the_checkpoint(tmp_path, monkeypatch):
    job, ckpt = _setup(tmp_path, monkeypatch)

    status.report("saving", 1200, "writing latest.pt")

    path = job / "status.test.json"
    assert path.exists()
    note = json.loads(path.read_text())
    assert note["stage"] == "saving"
    assert note["step"] == 1200
    assert note["detail"] == "writing latest.pt"
    assert note["pid"] == os.getpid()
    assert abs(note["since"] - time.time()) < 5
    assert not list(job.glob("*.tmp")), "the temporary file must be renamed away"


def test_read_note_tolerates_absence_and_garbage(tmp_path, monkeypatch):
    job, _ = _setup(tmp_path, monkeypatch)

    assert status.read_note() is None
    (job / "status.test.json").write_text("{not json")
    assert status.read_note() is None
    (job / "status.test.json").write_text(json.dumps({"no": "stage"}))
    assert status.read_note() is None


def test_report_never_raises_on_an_unwritable_directory(monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", "/proc/no-such-dir/latest.pt")
    monkeypatch.setenv("FLUIDCR_STATUS_NAME", "status.test.json")

    status.report("training", 1)  # must not raise


def test_training_refresh_is_throttled(tmp_path, monkeypatch):
    job, _ = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(status, "TRAINING_REFRESH_SECONDS", 3600.0)

    status.report_training(10)
    status.report_training(11)

    assert status.read_note()["step"] == 10

    # A different stage in between: the next training report writes at once.
    status.report("saving", 11)
    status.report_training(12)
    assert status.read_note()["step"] == 12


def test_training_loop_does_not_overwrite_a_persist_in_flight(tmp_path, monkeypatch):
    # The persist runs in a background thread while the loop goes on; the
    # loop's step hook must leave the stage alone (2026-10-26, T4 demo: the
    # persist was overwritten by "training" within one step).
    _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(status, "TRAINING_REFRESH_SECONDS", 0.0)

    status.report("persist", 100, "writing checkpoint #1")
    status.report_training(101)
    note = status.read_note()
    assert note["stage"] == "persist"
    assert note["step"] == 101
    assert note["detail"] == "writing checkpoint #1"

    # The persist thread ends the stage.
    status.report("training", 102)
    status.report_training(103)
    assert status.read_note()["stage"] == "training"


# ---------------------------------------------------------------------------
# The decoder, through the status endpoint
# ---------------------------------------------------------------------------


def test_training(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    _worker_alive(monkeypatch)
    status.set_launcher_stage("running")
    status.report("training", 640)

    snap = ctrl.status_snapshot()

    assert snap["status"] == "Training"
    assert snap["worker_stage"] == "training"
    assert snap["worker_step"] == 640
    assert snap["launcher_stage"] == "running"
    assert "step 640" in snap["detail"]


@pytest.mark.parametrize(
    "stage, word",
    [
        ("snapshot", "Snapshotting"),
        ("persist", "Persisting"),
        ("requested", "CheckpointRequested"),
        ("saving", "Saving"),
        ("releasing", "ReleasingGPU"),
        ("restoring", "Restoring"),
    ],
)
def test_busy_stages_with_a_live_worker(tmp_path, monkeypatch, stage, word):
    _setup(tmp_path, monkeypatch)
    _worker_alive(monkeypatch)
    status.set_launcher_stage("running")
    status.report(stage, 1200)

    assert ctrl.status_snapshot()["status"] == word


# The gap this work closes: between the migration signal and the worker's exit
# the old endpoint read "no lock, one GPU worker alive", exactly like training.
def test_saving_is_distinguishable_from_training(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    _worker_alive(monkeypatch)
    status.set_launcher_stage("running")
    status.report("training", 1199)
    before = ctrl.status_snapshot()
    status.report("saving", 1200)
    during = ctrl.status_snapshot()

    assert before["own_lock"] == during["own_lock"] is False
    assert before["gpu_workers_alive"] == during["gpu_workers_alive"] == 1
    assert before["status"] == "Training"
    assert during["status"] == "Saving"


def test_starting_before_the_worker_reports(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    _worker_alive(monkeypatch, gpu=False)
    status.set_launcher_stage("running")

    assert ctrl.status_snapshot()["status"] == "Starting"

    status.report("starting", None, "worker spawned")
    assert ctrl.status_snapshot()["status"] == "Starting"


def test_parked(tmp_path, monkeypatch):
    job, _ = _setup(tmp_path, monkeypatch)
    status.report("exiting", 1200)
    (job / "lock").write_text("")
    status.set_launcher_stage("parked")

    snap = ctrl.status_snapshot()

    assert snap["status"] == "Parked"
    assert "safe to dump" in snap["detail"]


def test_parked_with_the_per_pod_lock_name(tmp_path, monkeypatch):
    job, _ = _setup(tmp_path, monkeypatch)
    monkeypatch.delenv("FLUIDCR_LOCK_NAME")
    (job / ctrl.lock_file_name()).write_text("")
    status.set_launcher_stage("parked")

    snap = ctrl.status_snapshot()

    assert snap["own_lock"] is True
    assert snap["status"] == "Parked"
    assert snap["locks"] == [str(job / ctrl.lock_file_name())]


def test_lock_without_a_launcher_stage_is_parked(tmp_path, monkeypatch):
    # A bare ``fluidcr-ctrl status`` outside the launcher knows no launcher
    # stage; the lock alone keeps the old meaning.
    job, _ = _setup(tmp_path, monkeypatch)
    (job / "lock").write_text("")

    assert ctrl.status_snapshot()["status"] == "Parked"


def test_lock_with_a_live_gpu_worker_is_not_parked(tmp_path, monkeypatch):
    job, _ = _setup(tmp_path, monkeypatch)
    (job / "lock").write_text("")
    _worker_alive(monkeypatch)
    status.set_launcher_stage("running")
    status.report("saving", 5)

    snap = ctrl.status_snapshot()

    assert snap["status"] == "Saving"
    assert "not safe to dump" in snap["detail"]


def test_lock_left_by_an_earlier_round_is_stale(tmp_path, monkeypatch):
    job, _ = _setup(tmp_path, monkeypatch)
    (job / "lock").write_text("")
    status.set_launcher_stage("running")

    assert ctrl.status_snapshot()["status"] == "Stale"


def test_resuming(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    status.report("exiting", 1200)
    status.set_launcher_stage("resuming")

    assert ctrl.status_snapshot()["status"] == "Resuming"


def test_restoring_then_training(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    _worker_alive(monkeypatch)
    status.set_launcher_stage("running")
    status.report("restoring", None, "loading the checkpoint")
    assert ctrl.status_snapshot()["status"] == "Restoring"
    status.report("training", 1200, "resumed")
    assert ctrl.status_snapshot()["status"] == "Training"


def test_dead_worker(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    status.set_launcher_stage("running")
    status.report("saving", 1200)

    snap = ctrl.status_snapshot()

    assert snap["status"] == "Dead"
    assert "gone without a lock" in snap["detail"]


def test_old_note_without_a_worker_is_stale_not_dead(tmp_path, monkeypatch):
    job, _ = _setup(tmp_path, monkeypatch)
    status.set_launcher_stage("running")
    note = {"stage": "saving", "step": 7, "since": time.time() - 7200, "pid": 1}
    (job / "status.test.json").write_text(json.dumps(note))

    snap = ctrl.status_snapshot()

    assert snap["status"] == "Stale"
    assert snap["worker_stage_age_seconds"] > 7000


def test_finished_and_failed(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    status.report("training", 600)
    status.set_launcher_stage("finished", "worker exited with code 0")
    assert ctrl.status_snapshot()["status"] == "Finished"
    status.set_launcher_stage("failed", "worker exited with code 1")
    snap = ctrl.status_snapshot()
    assert snap["status"] == "Dead"
    assert snap["detail"] == "worker exited with code 1"


def test_no_evidence_at_all_is_stale(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    status.set_launcher_stage("running")

    assert ctrl.status_snapshot()["status"] == "Stale"


def test_launcher_registers_its_pid_named_path(tmp_path, monkeypatch):
    # Single-pod mode: no FLUIDCR_CHECKPOINT_PATH in the environment, the
    # launcher tells ctrl where its checkpoint lives.
    job = tmp_path / "4242"
    job.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()
    monkeypatch.delenv("FLUIDCR_CHECKPOINT_PATH", raising=False)
    monkeypatch.setenv("FLUIDCR_STATUS_NAME", "status.test.json")
    monkeypatch.setenv("FLUIDCR_LOCK_NAME", "lock")
    monkeypatch.setattr(ctrl, "_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(ctrl, "_WORKER_REGISTRY_DIR", str(registry))

    assert ctrl.status_snapshot()["checkpoint_dir"] == ""

    ctrl.set_own_checkpoint_path(str(job / "latest.pt"))
    status.report("saving", 3, path=status.note_path(str(job / "latest.pt")))
    _worker_alive(monkeypatch)

    snap = ctrl.status_snapshot()
    assert snap["checkpoint_dir"] == str(job)
    assert snap["status"] == "Saving"


# ---------------------------------------------------------------------------
# The decoder alone: Unknown is the caller's word, never the pod's
# ---------------------------------------------------------------------------


def test_decode_every_status_word_is_in_the_list():
    cases = [
        {"workers": [], "own_lock": True},
        {"workers": [], "own_lock": True, "launcher_stage": "running"},
        {"workers": [{}], "worker_stage": "training"},
        {"workers": [{}], "worker_stage": None},
        {"workers": [{}], "worker_stage": "made-up"},
        {"workers": [], "launcher_stage": "resuming"},
        {"workers": [], "launcher_stage": "starting"},
        {"workers": [], "launcher_stage": "finished"},
        {"workers": [], "launcher_stage": "failed"},
        {"workers": [], "launcher_stage": "stopped"},
        {"workers": [], "worker_stage": "saving", "worker_stage_age_seconds": 1.0},
        {"workers": [], "worker_stage": "saving", "worker_stage_age_seconds": 1e6},
        {"workers": [], "worker_stage": "exiting", "worker_stage_age_seconds": 1.0},
        {"workers": []},
    ]
    for snap in cases:
        word, detail = status.decode(snap)
        assert word in status.STATUSES, snap
        assert detail


def test_fetch_status_turns_a_dead_endpoint_into_unknown():
    snap = ctrl.fetch_status("http://127.0.0.1:1", timeout=0.5)

    assert snap["status"] == "Unknown"
