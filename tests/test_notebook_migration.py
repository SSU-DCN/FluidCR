"""End-to-end test of a notebook session surviving a migration cycle.

This exercises the real thing: the real Launcher supervising a real worker, a real
SIGUSR1, the real lock-file handshake an external controller uses, and the real
respawn-and-replay path. No GPU and no torch are required -- with no ML framework
imported the payload's SIGUSR1 handler exits with the migration code immediately,
which is exactly the transition under test.

What it proves:

- the kernel-side client can start a worker and run cells on it;
- worker state (namespace) persists across cells;
- SIGUSR1 makes the worker exit for checkpointing and the Launcher raise the lock
  file -- i.e. the pod reaches the CPU-only state CRIU needs before a move to a
  different GPU architecture;
- releasing the lock respawns the worker, which replays its cells and rebuilds
  the namespace;
- a cell interrupted mid-run is resumed and reaches completion.

    python tests/test_notebook_migration.py     # direct
    pytest tests/test_notebook_migration.py     # if pytest available
"""

import os
import shutil
import signal
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr.notebook.client import NotebookSession  # noqa: E402
from fluidcr.notebook.protocol import (  # noqa: E402
    STATUS_DONE,
    SessionPaths,
    read_json,
)

# Bounded so a broken build fails instead of hanging a test run.
_WORKER_START_TIMEOUT = 60.0
_LOCK_TIMEOUT = 60.0
_RESPAWN_TIMEOUT = 60.0
_JOB_TIMEOUT = 120.0


class _Harness(object):
    """Temporary session with the environment a notebook-mode pod would have."""

    def __init__(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="fluidcr-nb-test-")
        self.checkpoint_path = os.path.join(self.tmpdir, "ckpt", "notebook", "latest.pt")
        self.lock_path = os.path.join(os.path.dirname(self.checkpoint_path), "lock")
        self.session_base = os.path.join(self.tmpdir, "session")
        self.repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._saved_env = {}
        self.session = None

    def __enter__(self) -> "_Harness":
        env = {
            # Pin the checkpoint path the way notebook-mode injection does, so
            # the Launcher and the lock handshake agree on one location.
            "FLUIDCR_CHECKPOINT_PATH": self.checkpoint_path,
            "FLUIDCR_CHECKPOINT_DIR": os.path.join(self.tmpdir, "ckpt"),
            "FLUIDCR_REGISTRY_DIR": os.path.join(self.tmpdir, "workers"),
            "FLUIDCR_NOTEBOOK_DIR": self.session_base,
            "FLUIDCR_NOTEBOOK_SESSION": "test",
            # Port 0 lets the OS pick a free port for the in-pod control API so
            # concurrent test runs do not collide on 8298.
            "FLUIDCR_CTRL_PORT": "0",
            "FLUIDCR_LOG_LEVEL": "INFO",
            # The Launcher forces FLUIDCR_LOG_LEVEL=QUIET on the worker unless
            # started with --debug, which would hide the payload's own resume
            # messages that some tests assert on.
            "FLUIDCR_NOTEBOOK_LAUNCHER_DEBUG": "1",
            "FLUIDCR_NOTEBOOK_AUTOSTART": "0",
            "PYTHONPATH": self.repo_root,
        }
        for key, value in env.items():
            self._saved_env[key] = os.environ.get(key)
            os.environ[key] = value

        self.session = NotebookSession(SessionPaths(self.session_base, "test"))
        return self

    def __exit__(self, *exc_info) -> None:
        try:
            if self.session is not None:
                self.session.shutdown(wait=10.0)
                self._kill_launcher()
        finally:
            for key, value in self._saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _kill_launcher(self) -> None:
        meta = read_json(os.path.join(self.session.session.root, "launcher.json")) or {}
        pid = int(meta.get("pid", 0) or 0)
        if pid <= 0:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not os.path.exists(os.path.join("/proc", str(pid))):
                return
            try:
                os.kill(pid, sig)
            except OSError:
                return
            deadline = time.time() + 5
            while time.time() < deadline:
                if not os.path.exists(os.path.join("/proc", str(pid))):
                    return
                time.sleep(0.1)

    # -- migration -------------------------------------------------------

    def worker_meta(self) -> dict:
        return read_json(self.session.session.worker_meta_path) or {}

    def migrate(self) -> int:
        """Run one full checkpoint/snapshot/restore handshake.

        Mirrors what the operator does: signal the worker, wait for the lock that
        says the GPU context is gone and the pod is safe to snapshot, then release
        the lock so the Launcher respawns the worker.
        """
        meta = self.worker_meta()
        worker_pid = int(meta["pid"])
        generation = int(meta["generation"])

        os.kill(worker_pid, signal.SIGUSR1)

        deadline = time.time() + _LOCK_TIMEOUT
        while time.time() < deadline:
            if os.path.exists(self.lock_path):
                break
            time.sleep(0.1)
        else:
            raise AssertionError(
                "launcher never created the lock at %s" % self.lock_path
            )

        # The worker must be gone by now: that is what frees the CUDA context.
        assert not os.path.exists(os.path.join("/proc", str(worker_pid))), (
            "worker %d still alive after checkpoint lock appeared" % worker_pid
        )

        # This is where an external controller would CRIU-dump and restore.
        os.remove(self.lock_path)

        deadline = time.time() + _RESPAWN_TIMEOUT
        while time.time() < deadline:
            new_meta = self.worker_meta()
            if int(new_meta.get("generation", 0)) > generation and self.session.worker_alive():
                return int(new_meta["generation"])
            time.sleep(0.2)
        raise AssertionError("worker was not respawned within %.0fs" % _RESPAWN_TIMEOUT)


def _read_lines(path):
    try:
        with open(path, "r") as fh:
            return [line for line in fh.read().splitlines() if line]
    except OSError:
        return []


def test_state_persists_across_cells():
    with _Harness() as h:
        h.session.start(wait=_WORKER_START_TIMEOUT)

        result = h.session.run("VALUE = 6 * 7\nprint('set', VALUE)")
        assert result["status"] == STATUS_DONE, result

        got = h.session.get("VALUE")
        assert got.get("ok") and got["repr"] == "42", got

        # A second cell sees the first cell's namespace.
        result = h.session.run("print('still', VALUE)")
        assert result["status"] == STATUS_DONE, result


def test_cell_error_is_reported_and_not_replayed():
    with _Harness() as h:
        h.session.start(wait=_WORKER_START_TIMEOUT)

        result = h.session.run("raise ValueError('boom')", writer=lambda text: None)
        assert result["status"] == "error", result
        assert "boom" in (result["detail"].get("error") or ""), result["detail"]

        # The worker stays usable after a failing cell.
        assert h.session.run("print('alive')")["status"] == STATUS_DONE


def test_migration_replays_cells_and_rebuilds_namespace():
    with _Harness() as h:
        h.session.start(wait=_WORKER_START_TIMEOUT)
        marker = os.path.join(h.tmpdir, "setup-runs.txt")

        setup = (
            "import os\n"
            "MARKER = %r\n"
            "with open(MARKER, 'a') as fh:\n"
            "    fh.write('ran\\n')\n"
            "VALUE = 41 + 1\n"
            "print('setup complete')\n" % marker
        )
        assert h.session.run(setup, tag="setup")["status"] == STATUS_DONE
        assert len(_read_lines(marker)) == 1

        generation = h.migrate()
        assert generation == 2, generation

        # The respawned worker replayed the setup cell, so the namespace is back.
        deadline = time.time() + 30
        while time.time() < deadline and len(_read_lines(marker)) < 2:
            time.sleep(0.2)
        assert len(_read_lines(marker)) == 2, _read_lines(marker)

        got = h.session.get("VALUE")
        assert got.get("ok") and got["repr"] == "42", got

        info = h.session.info()
        assert info["generation"] == 2, info


def test_no_replay_cell_is_not_re_executed_after_migration():
    with _Harness() as h:
        h.session.start(wait=_WORKER_START_TIMEOUT)
        marker = os.path.join(h.tmpdir, "once.txt")

        code = (
            "with open(%r, 'a') as fh:\n"
            "    fh.write('once\\n')\n"
            "print('side effect done')\n" % marker
        )
        assert h.session.run(code, replay=False)["status"] == STATUS_DONE
        assert len(_read_lines(marker)) == 1

        h.migrate()
        time.sleep(2)
        assert len(_read_lines(marker)) == 1, _read_lines(marker)


def test_a_single_interrupt_keeps_following_without_losing_output():
    """One Ctrl-C must not end the cell, and must not rewind the stream.

    Detaching ends the cell's execution, and an execution that has ended cannot
    be resumed after a migration -- the restored kernel has nothing in flight to
    carry on streaming into. Shutting a kernel down delivers an interrupt, so a
    single one has to be harmless.
    """
    with _Harness() as h:
        h.session.start(wait=_WORKER_START_TIMEOUT)

        loop = (
            "import time\n"
            "for i in range(12):\n"
            "    print('step', i, flush=True)\n"
            "    time.sleep(0.1)\n"
            "print('LOOP_DONE', flush=True)\n"
        )
        job_id = h.session.submit(loop, tag="train")["job_id"]

        collected = []
        interrupts = []

        def _writer(text):
            collected.append(text)
            if not interrupts:
                interrupts.append(True)
                raise KeyboardInterrupt()

        result = h.session.follow(
            job_id, offset=0, writer=_writer, notify=lambda text: None
        )

        assert result.get("detached") is not True, result
        assert result["status"] == STATUS_DONE, result

        output = "".join(collected)
        assert "LOOP_DONE" in output, output
        # The interrupt landed after an emit; resuming from a stale offset would
        # show the same step twice.
        for index in range(12):
            marker = "step %d\n" % index
            assert output.count(marker) == 1, (marker, output)


def test_interrupt_while_following_detaches_without_killing_the_job():
    """A second Ctrl-C detaches, and detaching must not stop the training.

    A notebook runs cells serially, so a long follow blocks every other cell --
    the only way out is the interrupt button. Forwarding that to the worker would
    destroy the run; detaching is recoverable, so detaching is what it does.
    """
    with _Harness() as h:
        h.session.start(wait=_WORKER_START_TIMEOUT)
        progress = os.path.join(h.tmpdir, "detach-progress.txt")

        loop = (
            "import time\n"
            "for i in range(30):\n"
            "    with open(%r, 'a') as fh:\n"
            "        fh.write('%%d\\n' %% i)\n"
            "    print('step', i, flush=True)\n"
            "    time.sleep(0.1)\n"
            "print('LOOP_DONE', flush=True)\n" % progress
        )
        submitted = h.session.submit(loop, tag="train")
        job_id = submitted["job_id"]

        # Stand in for the interrupt button: raise from inside the poll, not only
        # from the sleep, so the whole iteration is covered.
        def _interrupting_writer(_text):
            raise KeyboardInterrupt()

        result = h.session.follow(
            job_id, offset=0, writer=_interrupting_writer, notify=lambda text: None
        )
        assert result.get("detached") is True, result
        assert result["status"] == "running", result

        # The job must still be running: detaching stops watching, nothing else.
        steps_at_detach = len(_read_lines(progress))
        deadline = time.time() + 30
        while time.time() < deadline and len(_read_lines(progress)) <= steps_at_detach:
            time.sleep(0.2)
        assert len(_read_lines(progress)) > steps_at_detach, (
            "job stopped advancing after the detach -- the interrupt was forwarded"
        )

        # And reattaching picks the stream back up through to completion.
        collected = []
        again = h.session.follow(
            job_id, offset=0, writer=collected.append, timeout=_JOB_TIMEOUT,
            notify=lambda text: None,
        )
        assert again["status"] == STATUS_DONE, again
        assert "LOOP_DONE" in "".join(collected), "".join(collected)[-300:]


def test_latest_job_lets_a_reader_reattach_without_a_job_id():
    with _Harness() as h:
        h.session.start(wait=_WORKER_START_TIMEOUT)
        assert h.session.latest_job() is None

        submitted = h.session.submit("print('one')")
        latest = h.session.latest_job()
        assert latest is not None and latest["job_id"] == submitted["job_id"], latest

        h.session.follow(submitted["job_id"], writer=lambda t: None)
        assert h.session.latest_job()["job_id"] == submitted["job_id"]


def test_cell_interrupted_by_migration_resumes_and_completes():
    with _Harness() as h:
        h.session.start(wait=_WORKER_START_TIMEOUT)
        progress = os.path.join(h.tmpdir, "progress.txt")

        # Stands in for a training loop: long enough to still be running when the
        # migration signal arrives.
        loop = (
            "import time\n"
            "for i in range(40):\n"
            "    with open(%r, 'a') as fh:\n"
            "        fh.write('%%d\\n' %% i)\n"
            "    print('step', i, flush=True)\n"
            "    time.sleep(0.1)\n"
            "print('LOOP_DONE', flush=True)\n" % progress
        )
        submitted = h.session.submit(loop, tag="train")
        job_id = submitted["job_id"]

        # Wait until it is genuinely mid-loop before migrating.
        deadline = time.time() + 30
        while time.time() < deadline and len(_read_lines(progress)) < 3:
            time.sleep(0.1)
        assert len(_read_lines(progress)) >= 3, "loop never started"

        status = h.session.job_status(job_id) or {}
        assert status.get("status") == "running", status

        h.migrate()

        collected = []
        result = h.session.follow(
            job_id,
            offset=0,
            writer=collected.append,
            timeout=_JOB_TIMEOUT,
            notify=lambda text: None,
        )
        output = "".join(collected)

        assert result["status"] == STATUS_DONE, (result, output[-500:])
        assert "LOOP_DONE" in output, output[-500:]
        # The worker records the generation change in the job's own output.
        assert "resumed on worker generation 2" in output, output[:500]


def _run_all():
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        started = time.time()
        try:
            fn()
            print("PASS %s (%.1fs)" % (name, time.time() - started))
        except AssertionError as exc:
            failures += 1
            print("FAIL %s: %s" % (name, exc))
        except Exception as exc:  # noqa: BLE001 - surface harness errors too
            failures += 1
            print("ERROR %s: %s: %s" % (name, type(exc).__name__, exc))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
