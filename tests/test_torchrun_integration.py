"""torchrun as the Launcher's Worker (the shape of a Kubeflow Trainer TrainJob).

* every rank below torchrun saves to its own file;
* a rank that checkpoints without its agent having been asked (the request
  reached another node) tells the agent, which then waits for its ranks and
  exits with the snapshot code instead of failing on their exit;
* when a rank saves follows fluidcr._safepoint (tests/test_safepoint.py).

    pytest tests/test_torchrun_integration.py
"""

import os
import re
import signal
import subprocess
import sys
import textwrap
import time

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import fluidcr  # noqa: E402
from fluidcr import _config, agent, ctrl, torchrun  # noqa: E402
from fluidcr.distributed import write_checkpoint_meta  # noqa: E402

LAUNCHER = "import sys; from fluidcr.launcher import main_cli; sys.exit(main_cli())"


def _wait_for(predicate, timeout=20.0, interval=0.1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    return predicate()


# ---------------------------------------------------------------------------
# Per-rank checkpoint path
# ---------------------------------------------------------------------------


@pytest.fixture
def no_resolver():
    yield
    _config.set_checkpoint_path_resolver(None)


def test_a_torchrun_rank_saves_to_its_own_file(monkeypatch, no_resolver):
    monkeypatch.setattr(_config, "CHECKPOINT_PATH", "/ckpt/job/node1/latest.pt")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("RANK", "3")
    torchrun.install()
    assert _config.checkpoint_path() == "/ckpt/job/node1/torchrun/rank3/latest.pt"


def test_torchrun_itself_keeps_the_launcher_path(monkeypatch, no_resolver):
    monkeypatch.setattr(_config, "CHECKPOINT_PATH", "/ckpt/job/node0/latest.pt")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run")
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    torchrun.install()
    assert _config.checkpoint_path() == "/ckpt/job/node0/latest.pt"


def test_status_reports_torchrun_rank_steps(tmp_path, monkeypatch):
    node = tmp_path / "node0"
    for rank, step in ((0, 41), (1, 40)):
        path = node / "torchrun" / f"rank{rank}" / "latest.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        write_checkpoint_meta(str(path), step, [step])
    registry = tmp_path / "registry"
    registry.mkdir()
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(node / "latest.pt"))
    monkeypatch.setattr(ctrl, "_WORKER_REGISTRY_DIR", str(registry))

    snap = ctrl.status_snapshot()

    assert snap["torchrun_rank_steps"] == {"rank0": 41, "rank1": 40}
    assert snap["own_global_step"] == 40


# ---------------------------------------------------------------------------
# A rank telling its agent
# ---------------------------------------------------------------------------


def _fake_parent(monkeypatch, catches=True, cmdline=b"python\0torchrun\0train.py\0"):
    sent = []
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run")
    monkeypatch.setattr(os, "getppid", lambda: 4242)
    monkeypatch.setattr(agent, "_catches_sigusr1", lambda pid: catches)
    monkeypatch.setattr(agent, "_cmdline", lambda pid: cmdline)
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    return sent


def test_notify_parent_signals_an_agent(monkeypatch):
    sent = _fake_parent(monkeypatch)
    monkeypatch.setenv("FLUIDCR_LAUNCHER_PID", "1")
    agent.notify_parent()
    assert sent == [(4242, signal.SIGUSR1)]


def test_notify_parent_never_signals_the_launcher(monkeypatch):
    sent = _fake_parent(monkeypatch)
    monkeypatch.setenv("FLUIDCR_LAUNCHER_PID", "4242")
    agent.notify_parent()
    assert sent == []


def test_notify_parent_never_signals_an_older_launcher(monkeypatch):
    sent = _fake_parent(monkeypatch, cmdline=b"python\0/usr/bin/fluidcr-launcher\0python\0")
    monkeypatch.delenv("FLUIDCR_LAUNCHER_PID", raising=False)
    agent.notify_parent()
    assert sent == []


def test_notify_parent_leaves_a_parent_that_is_no_launcher_alone(monkeypatch):
    sent = _fake_parent(monkeypatch, cmdline=b"python\0-m\0pytest\0")
    monkeypatch.delenv("TORCHELASTIC_RUN_ID")
    monkeypatch.setenv("FLUIDCR_LAUNCHER_PID", "1")
    agent.notify_parent()
    assert sent == []


def test_notify_parent_signals_deepspeeds_launcher(monkeypatch):
    sent = _fake_parent(monkeypatch, cmdline=b"python\0-m\0deepspeed.launcher.launch\0")
    monkeypatch.delenv("TORCHELASTIC_RUN_ID")
    monkeypatch.setenv("FLUIDCR_LAUNCHER_PID", "1")
    agent.notify_parent()
    assert sent == [(4242, signal.SIGUSR1)]


def test_notify_parent_never_signals_a_process_without_a_handler(monkeypatch):
    sent = _fake_parent(monkeypatch, catches=False)
    monkeypatch.setenv("FLUIDCR_LAUNCHER_PID", "1")
    agent.notify_parent()
    assert sent == []


# ---------------------------------------------------------------------------
# End to end under the real Launcher: a torchrun-like agent never signalled
# ---------------------------------------------------------------------------

# Like torchrun's monitor: one rank exiting non-zero makes it kill the others
# and fail. Each rank decides to checkpoint on its own, as after a step-boundary
# agreement with a rank of another node, and tells its parent first.
_TREE = textwrap.dedent("""
    import subprocess, sys, time
    rank = '''
    import os, time
    time.sleep(1.5)
    from fluidcr import agent
    agent.notify_parent()
    time.sleep(float(os.environ["RANK_SAVE_SECONDS"]))
    os._exit(99)
    '''
    kids = [subprocess.Popen([sys.executable, "-u", "-c", rank]) for _ in range(2)]
    while True:
        codes = [k.poll() for k in kids]
        for code in codes:
            if code not in (None, 0):
                for k in kids:
                    k.kill()
                print("MONITOR killed the ranks after exit code", code, flush=True)
                sys.exit(1)
        if all(code == 0 for code in codes):
            sys.exit(0)
        time.sleep(0.2)
""")


@pytest.mark.parametrize("save_seconds", ["0.5", "0"])
def test_an_agent_told_by_its_ranks_parks(tmp_path, save_seconds):
    """With 0 s the ranks are gone (unreaped) by the time the agent looks."""
    script = tmp_path / "tree.py"
    script.write_text(_TREE)
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT
    env["FLUIDCR_CHECKPOINT_PATH"] = str(tmp_path / "job" / "latest.pt")
    env["FLUIDCR_REGISTRY_DIR"] = str(tmp_path / "registry")
    env["FLUIDCR_CTRL_PORT"] = "0"
    env["RANK_SAVE_SECONDS"] = save_seconds
    env["TORCHELASTIC_RUN_ID"] = "test"  # the ranks are torchrun's
    log_path = tmp_path / "launcher.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-c", LAUNCHER, "--debug", sys.executable, "-u", str(script)],
            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    try:
        lock = tmp_path / "job" / "lock"
        started = time.monotonic()
        assert _wait_for(lock.exists, timeout=30), log_path.read_text()
        # Well within the agent's 30 s wait for ranks that never load FluidCR.
        assert time.monotonic() - started < 15, log_path.read_text()
        text = log_path.read_text()
        assert re.search(r"ranks done \(\{\d+: 99, \d+: 99\}\); exiting with 99", text), text
        assert "MONITOR" not in text
        assert "Worker exited with code 99" in text
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()
