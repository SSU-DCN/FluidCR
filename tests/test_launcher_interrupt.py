"""Tests for Ctrl+C on a Launcher run from a terminal.

A terminal sends Ctrl+C to the whole foreground process group, so the Launcher
and the Worker receive the same SIGINT. The Launcher must let the Worker finish
winding down, end with the status a shell gives an interrupted command (130),
and print no traceback of its own.

Each test runs a real Launcher in its own session and signals that session's
process group, which is exactly what the terminal does. No GPU required.
"""

import os
import select
import signal
import subprocess
import sys
import time

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LAUNCHER = "import sys; from fluidcr.launcher import main_cli; sys.exit(main_cli())"


def _start(tmp_path, worker_source):
    script = tmp_path / "worker.py"
    script.write_text(worker_source)
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT
    env["FLUIDCR_CHECKPOINT_DIR"] = str(tmp_path / "ckpt")
    env["FLUIDCR_REGISTRY_DIR"] = str(tmp_path / "registry")
    return subprocess.Popen(
        [sys.executable, "-c", LAUNCHER, "--debug", sys.executable, "-u", str(script)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        text=True,
    )


def _read_until(proc, marker, timeout=30):
    """Collect output until *marker* appears, failing instead of hanging."""
    seen = ""
    deadline = time.monotonic() + timeout
    while marker not in seen:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            proc.kill()
            pytest.fail(f"never saw {marker!r}; output so far:\n{seen}")
        ready, _, _ = select.select([proc.stdout], [], [], remaining)
        if ready:
            line = proc.stdout.readline()
            if not line:
                pytest.fail(f"exited before {marker!r}; output:\n{seen}")
            seen += line
    return seen


def _ctrl_c(proc):
    os.killpg(proc.pid, signal.SIGINT)


def _finish(proc, seen, timeout=30):
    out, _ = proc.communicate(timeout=timeout)
    return proc.returncode, seen + out


def test_ctrl_c_waits_for_the_worker_and_exits_130(tmp_path):
    """The Worker's shutdown output arrives before the Launcher ends."""
    proc = _start(tmp_path, (
        "import time\n"
        "print('worker ready', flush=True)\n"
        "try:\n"
        "    time.sleep(60)\n"
        "except KeyboardInterrupt:\n"
        "    time.sleep(1)  # a save in progress\n"
        "    print('worker saved', flush=True)\n"
    ))
    seen = _read_until(proc, "worker ready")
    _ctrl_c(proc)
    rc, output = _finish(proc, seen)

    assert rc == 130
    assert "worker saved" in output
    assert "Traceback" not in output


def test_a_second_ctrl_c_kills_a_worker_that_ignores_the_first(tmp_path):
    proc = _start(tmp_path, (
        "import signal, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "print('worker ready', flush=True)\n"
        "time.sleep(60)\n"
    ))
    seen = _read_until(proc, "worker ready")
    _ctrl_c(proc)
    seen += _read_until(proc, "Ctrl+C again", timeout=10)
    started = time.monotonic()
    _ctrl_c(proc)
    rc, output = _finish(proc, seen, timeout=10)

    assert rc == 130
    assert time.monotonic() - started < 5
    assert "Traceback" not in output


def test_ctrl_c_while_parked_removes_the_lock(tmp_path):
    """A lock left behind would still be listed as a parked job."""
    proc = _start(tmp_path, "raise SystemExit(99)\n")
    seen = _read_until(proc, "Waiting for controller")
    locks = list((tmp_path / "ckpt").glob("*/lock"))
    assert len(locks) == 1
    _ctrl_c(proc)
    rc, output = _finish(proc, seen)

    assert rc == 130
    assert not locks[0].exists()
    assert "Traceback" not in output


def test_a_normal_exit_status_still_passes_through(tmp_path):
    proc = _start(tmp_path, "raise SystemExit(3)\n")
    rc, output = _finish(proc, "")

    assert rc == 3
    assert "Traceback" not in output
