"""``fluidcr-ctrl checkpoint --wait``: decide whether a container checkpoint
may be taken.

A dump restores only when every signalled worker is parked at its lock and no
dumped process still holds the GPU. A worker that declines leaves a ``refused``
note next to its lock, which ends the wait with its reason.

No torch and no GPU required.

    pytest tests/test_ctrl_wait.py
"""

import json
import os
import signal
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from fluidcr import ctrl  # noqa: E402

LAUNCHER = os.getpid()  # any live PID: the registry prunes launchers that are gone
_kill = os.kill  # tests intercept os.kill; teardown still needs the real one


@pytest.fixture
def base(tmp_path, monkeypatch):
    registry = tmp_path / "registry"
    registry.mkdir()
    monkeypatch.delenv("FLUIDCR_CHECKPOINT_PATH", raising=False)
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setattr(ctrl, "_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(ctrl, "_WORKER_REGISTRY_DIR", str(registry))
    monkeypatch.setattr(ctrl, "_CHECKPOINT_WAIT_TIMEOUT", 3)
    monkeypatch.setattr(ctrl, "_CHECKPOINT_WAIT_INTERVAL", 0.05)
    monkeypatch.setattr(ctrl._gpu, "gpu_holders", lambda exclude=(), table=None: [])
    return tmp_path


@pytest.fixture
def worker(base):
    def spawn(**env):
        proc = subprocess.Popen(["sleep", "30"], env={**os.environ, **env})
        ctrl.register_worker_pid(LAUNCHER, proc.pid)
        spawned.append(proc)
        return proc.pid

    spawned = []
    yield spawn
    for proc in spawned:
        _kill(proc.pid, signal.SIGKILL)
        proc.wait()


def _intercept_kill(monkeypatch, on_signal=lambda pid: None):
    sent = []

    def kill(pid, sig):
        sent.append((pid, sig))
        on_signal(pid)

    monkeypatch.setattr(ctrl.os, "kill", kill)
    return sent


def test_notebook_kernel_without_gpu_is_signalled(monkeypatch, worker):
    pid = worker(FLUIDCR_NOTEBOOK="1")
    sent = _intercept_kill(monkeypatch)

    assert ctrl.checkpoint_ranks("all") == {pid: "checkpoint-signalled"}
    assert sent == [(pid, signal.SIGUSR1)]


def test_plain_worker_without_gpu_is_still_skipped(monkeypatch, worker):
    pid = worker()
    sent = _intercept_kill(monkeypatch)

    assert ctrl.checkpoint_ranks("all") == {pid: "skipped-no-gpu"}
    assert sent == []


def test_wait_ends_on_the_lock(base, worker):
    pid = worker(FLUIDCR_NOTEBOOK="1")
    (base / str(LAUNCHER)).mkdir()
    (base / str(LAUNCHER) / "lock").write_text("")

    results = ctrl.await_signalled({LAUNCHER: pid}, {pid: "checkpoint-signalled"})

    assert results == {pid: "checkpoint-ready"}
    assert ctrl.safe_to_dump(results) == (True, [])


def test_wait_ends_on_a_refusal(base, worker):
    pid = worker(FLUIDCR_NOTEBOOK="1")
    (base / str(LAUNCHER)).mkdir()
    (base / str(LAUNCHER) / "refused").write_text(json.dumps({"reason": "GPU busy"}))

    results = ctrl.await_signalled({LAUNCHER: pid}, {pid: "checkpoint-signalled"})

    assert results == {pid: "signalled (refused: GPU busy)"}
    assert ctrl.safe_to_dump(results) == (False, [f"PID {pid}: signalled (refused: GPU busy)"])


def test_not_safe_while_a_process_still_holds_the_gpu(monkeypatch, base):
    monkeypatch.setattr(ctrl._gpu, "gpu_holders",
                        lambda exclude=(), table=None: [(112, "python x.py")])

    ok, problems = ctrl.safe_to_dump({7: "checkpoint-ready"})

    assert not ok and problems == ["GPU still held by PID 112 (python x.py)"]


def test_cli_wait_exit_codes(monkeypatch, capsys, base, worker):
    pid = worker(FLUIDCR_NOTEBOOK="1")
    lock_dir = base / str(LAUNCHER)

    def park(_pid):
        lock_dir.mkdir(exist_ok=True)
        (lock_dir / "lock").write_text("")

    _intercept_kill(monkeypatch, park)
    assert ctrl.main_cli(["checkpoint", "--rank", "all", "--wait"]) == 0
    assert "Safe to take the container checkpoint." in capsys.readouterr().out

    (lock_dir / "lock").unlink()

    def decline(_pid):
        (lock_dir / "refused").write_text(json.dumps({"reason": "not enough memory"}))

    _intercept_kill(monkeypatch, decline)
    assert ctrl.main_cli(["checkpoint", "--rank", "all", "--wait"]) == 1
    out = capsys.readouterr().out
    assert "Do NOT take the container checkpoint" in out and "not enough memory" in out


def test_without_wait_the_exit_code_is_unchanged(monkeypatch, base, worker):
    worker()
    _intercept_kill(monkeypatch)
    assert ctrl.main_cli(["checkpoint", "--rank", "all"]) == 0


def test_wait_needs_a_full_checkpoint(base):
    with pytest.raises(SystemExit):
        ctrl.main_cli(["checkpoint", "--rank", "1", "--wait"])


def test_status_and_resume_handle_refusals(base):
    note = base / "58" / "refused"
    note.parent.mkdir()
    note.write_text(json.dumps({"reason": "GPU busy"}))

    snap = ctrl.status_snapshot()
    assert snap["checkpoint_refused"] == {str(note): "GPU busy"}
    assert snap["gpu_holders"] == []

    ctrl.resume_all_pending()
    assert not note.exists()
