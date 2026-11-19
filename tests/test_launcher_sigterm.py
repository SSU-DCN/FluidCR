"""Tests for SIGTERM on the Launcher, which is how a pod deletion stops it.

As PID 1 of a container the Launcher only receives signals it handles, so
without a handler every pod deletion waited out the termination grace period.
The handler forwards SIGTERM to a running Worker and ends a parked Launcher at
once, leaving its lock in place. No GPU required.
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
TERMINATED = 128 + signal.SIGTERM


def _env(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT
    env["FLUIDCR_CHECKPOINT_DIR"] = str(tmp_path / "ckpt")
    env["FLUIDCR_REGISTRY_DIR"] = str(tmp_path / "registry")
    return env


def _command(tmp_path, worker_source):
    script = tmp_path / "worker.py"
    script.write_text(worker_source)
    return [sys.executable, "-c", LAUNCHER, "--debug", sys.executable, "-u", str(script)]


def _start(tmp_path, worker_source, prefix=()):
    return subprocess.Popen(
        [*prefix, *_command(tmp_path, worker_source)],
        env=_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        text=True,
    )


def _read_until(proc, marker, timeout=30):
    seen = ""
    deadline = time.monotonic() + timeout
    while marker not in seen:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            os.killpg(proc.pid, signal.SIGKILL)
            pytest.fail(f"never saw {marker!r}; output so far:\n{seen}")
        ready, _, _ = select.select([proc.stdout], [], [], remaining)
        if ready:
            line = proc.stdout.readline()
            if not line:
                pytest.fail(f"exited before {marker!r}; output:\n{seen}")
            seen += line
    return seen


def _finish(proc, seen, timeout=10):
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        pytest.fail(f"Launcher still running {timeout}s after SIGTERM:\n{seen}{out}")
    return proc.returncode, seen + out


def _locks(tmp_path):
    return list((tmp_path / "ckpt").glob("*/lock"))


RUNNING_WORKER = (
    "import signal, sys, time\n"
    "def on_term(signum, frame):\n"
    "    print('worker got SIGTERM', flush=True)\n"
    "    sys.exit(1)\n"
    "signal.signal(signal.SIGTERM, on_term)\n"
    "print('worker ready', flush=True)\n"
    "while True: time.sleep(0.1)\n"
)


def test_sigterm_is_forwarded_to_a_running_worker(tmp_path):
    proc = _start(tmp_path, RUNNING_WORKER)
    seen = _read_until(proc, "worker ready")
    os.kill(proc.pid, signal.SIGTERM)  # the Launcher only, as the runtime does
    rc, output = _finish(proc, seen)

    assert rc == TERMINATED
    assert "worker got SIGTERM" in output
    assert "Traceback" not in output
    assert _locks(tmp_path) == []


def test_a_worker_that_finishes_on_sigterm_ends_the_launcher_with_0(tmp_path):
    proc = _start(tmp_path, (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0))\n"
        "print('worker ready', flush=True)\n"
        "while True: time.sleep(0.1)\n"
    ))
    seen = _read_until(proc, "worker ready")
    os.kill(proc.pid, signal.SIGTERM)
    rc, _ = _finish(proc, seen)

    assert rc == 0


def test_sigterm_while_parked_leaves_at_once_and_keeps_the_lock(tmp_path):
    """The lock may be the one a restored pod waits on: it is not removed."""
    proc = _start(tmp_path, "raise SystemExit(99)\n")
    seen = _read_until(proc, "Waiting for controller")
    started = time.monotonic()
    os.kill(proc.pid, signal.SIGTERM)
    rc, output = _finish(proc, seen)

    assert rc == TERMINATED
    assert time.monotonic() - started < 2
    assert "Terminated while parked" in output
    assert "Traceback" not in output
    assert len(_locks(tmp_path)) == 1


def test_sigterm_during_the_checkpoint_exit_does_not_park(tmp_path):
    """The pod is going away: nothing will dump a container parked now."""
    proc = _start(tmp_path, (
        "import os, signal, time\n"
        "os.kill(os.getppid(), signal.SIGTERM)\n"
        "time.sleep(0.5)\n"
        "raise SystemExit(99)\n"
    ))
    rc, output = _finish(proc, "", timeout=20)

    assert rc == TERMINATED
    assert "Waiting for controller" not in output
    assert _locks(tmp_path) == []


def test_ctrl_c_still_removes_the_lock_while_parked(tmp_path):
    """Unchanged: an interactive Ctrl+C ends the run and clears its lock."""
    proc = _start(tmp_path, "raise SystemExit(99)\n")
    seen = _read_until(proc, "Waiting for controller")
    os.killpg(proc.pid, signal.SIGINT)
    rc, _ = _finish(proc, seen)

    assert rc == 130
    assert _locks(tmp_path) == []


# ---------------------------------------------------------------------------
# The Launcher as PID 1 of its own PID namespace, signalled from the parent
# namespace: the situation of a container's PID 1 and the container runtime.
# ---------------------------------------------------------------------------

UNSHARE = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--mount-proc"]


def _unshare_works():
    try:
        return subprocess.run([*UNSHARE, "true"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


needs_pid_namespace = pytest.mark.skipif(not _unshare_works(),
                                         reason="unprivileged PID namespaces unavailable")


def _namespace_init(proc, timeout=10):
    """Host PID of the Launcher running as PID 1 under *proc* (unshare)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{proc.pid}/task/{proc.pid}/children") as f:
                children = f.read().split()
        except OSError:
            children = []
        if children:
            return int(children[0])
        time.sleep(0.02)
    pytest.fail("the PID namespace never started")


@needs_pid_namespace
@pytest.mark.parametrize("parked", [False, True], ids=["running", "parked"])
def test_launcher_as_pid_1_ends_on_sigterm(tmp_path, parked):
    worker = "raise SystemExit(99)\n" if parked else RUNNING_WORKER
    marker = "Waiting for controller" if parked else "worker ready"
    proc = _start(tmp_path, worker, prefix=UNSHARE)
    seen = _read_until(proc, marker)
    started = time.monotonic()
    os.kill(_namespace_init(proc), signal.SIGTERM)
    rc, output = _finish(proc, seen, timeout=5)

    assert rc == TERMINATED
    assert time.monotonic() - started < 3
    if parked:
        assert len(_locks(tmp_path)) == 1
    else:
        assert "worker got SIGTERM" in output
