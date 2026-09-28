"""
fluidcr.launcher -- FluidCR Launcher

This module contains the core Launcher implementation. It is exposed as
the ``fluidcr-launcher`` console script entrypoint.
"""

import os
import signal
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

from fluidcr.ctrl import (
    ensure_api_server_started,
    lock_file_name,
    register_worker_pid,
    unregister_worker_pid,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SNAPSHOT_EXIT_CODE: int = int(os.environ.get("FLUIDCR_EXIT_CODE", "99"))
POLL_INTERVAL: float = float(os.environ.get("FLUIDCR_POLL_INTERVAL", "1"))

# Per-instance checkpoint path (PID-isolated by default).
_BASE_DIR: str = os.environ.get("FLUIDCR_CHECKPOINT_DIR", "/checkpoint")
_EXPLICIT_PATH: str = os.environ.get("FLUIDCR_CHECKPOINT_PATH", "")

if _EXPLICIT_PATH:
    # User set an explicit path -- single-instance mode, no PID isolation.
    CHECKPOINT_PATH: str = _EXPLICIT_PATH
else:
    CHECKPOINT_PATH = os.path.join(_BASE_DIR, str(os.getpid()), "latest.pt")

# Lock file always lives next to the checkpoint, named per pod so that
# several pods can share one checkpoint directory (see ``lock_file_name``).
LOCK_PATH: str = os.path.join(os.path.dirname(CHECKPOINT_PATH), lock_file_name())

# When the checkpoint directory outlives the pod (a hostPath or a persistent
# volume claim) the file itself is the transport and the in-memory copy that
# rides through a CRIU dump is never read. Set to ``1`` to skip buffering.
PERSISTENT_CHECKPOINT: bool = os.environ.get("FLUIDCR_PERSISTENT_CHECKPOINT", "") == "1"

# Directory that contains sitecustomize.py (this script lives beside it).
_PAYLOAD_DIR: str = os.path.dirname(os.path.abspath(__file__))

# Global debug flag controlled by the ``--debug`` CLI option.
DEBUG: bool = False

# Exit status when the Launcher is stopped by SIGTERM or SIGINT, following the
# shell convention of 128 plus the signal number.
TERMINATED_EXIT_CODE: int = 143

# Set by the termination handler; checked by the wait loop and after each
# Worker exit so the Launcher stops instead of spawning another Worker.
_terminate = threading.Event()
_terminate_signal: int = 0

# The running Worker, if any, so the termination handler can forward to it.
_worker: Optional[subprocess.Popen] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    """Print a launcher log line only when debug is enabled."""
    if DEBUG:
        print(msg, flush=True)


def _build_env() -> Dict[str, str]:
    """Return a copy of the environment with ``PYTHONPATH`` prepended.

    Also injects ``FLUIDCR_CHECKPOINT_PATH`` so the Worker's
    ``sitecustomize.py`` picks up the correct per-instance path.
    """
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    if existing:
        env["PYTHONPATH"] = f"{_PAYLOAD_DIR}{os.pathsep}{existing}"
    else:
        env["PYTHONPATH"] = _PAYLOAD_DIR
    env["FLUIDCR_CHECKPOINT_PATH"] = CHECKPOINT_PATH

    # Propagate logging verbosity to the Worker via FLUIDCR_LOG_LEVEL so that
    # ``fluidcr._config.log()`` respects the launcher's ``--debug`` flag.
    #
    # Without ``--debug`` we force QUIET mode so all [FluidCR] logs are suppressed.
    # With ``--debug`` we enable INFO-level logs.
    env["FLUIDCR_LOG_LEVEL"] = "INFO" if DEBUG else "QUIET"

    return env


def _create_lock() -> None:
    """Create the lock file that signals readiness for CRIU snapshot."""
    lock_dir = os.path.dirname(LOCK_PATH)
    if lock_dir and not os.path.isdir(lock_dir):
        os.makedirs(lock_dir, exist_ok=True)
    try:
        with open(LOCK_PATH, "w") as fh:
            fh.write(str(os.getpid()))
    except FileNotFoundError:
        os.makedirs(lock_dir, exist_ok=True)
        with open(LOCK_PATH, "w") as fh:
            fh.write(str(os.getpid()))


def _handle_termination(signum: int, _frame) -> None:
    """Stop the Launcher on SIGTERM or SIGINT.

    In a container the Launcher is usually process 1 of its PID namespace, and
    the kernel discards signals for which process 1 has no handler instead of
    applying the default action. Without this handler a pod delete therefore
    waits out the whole termination grace period before SIGKILL arrives.

    A running Worker receives the same signal, so a shutdown reaches the
    training script as it would without the Launcher in between. A parked
    Launcher (Worker gone, lock file present) exits right away. Only a flag is
    set here; the wait loop and the main loop act on it, and CRIU restores
    signal dispositions, so a restored Launcher keeps the handler.
    """
    global _terminate_signal
    _terminate_signal = signum
    _terminate.set()
    worker = _worker
    if worker is not None and worker.poll() is None:
        try:
            worker.send_signal(signum)
        except ProcessLookupError:
            pass


def _install_termination_handlers() -> None:
    """Register the SIGTERM and SIGINT handler (main thread only)."""
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _handle_termination)


def _wait_for_lock_removal() -> bool:
    """Block until the controller removes the lock file.

    Returns ``False`` if a termination signal arrived first. ``Event.wait``
    rather than ``time.sleep`` so the signal ends the wait immediately instead
    of after the poll interval.
    """
    while os.path.exists(LOCK_PATH):
        if _terminate.wait(POLL_INTERVAL):
            return False
    return not _terminate.is_set()


def _clear_stale_lock() -> None:
    """Remove a lock file left behind by a previous Launcher instance.

    A lock is only meaningful while the Launcher that wrote it is blocked in
    ``_wait_for_lock_removal``. When the checkpoint directory outlives the
    container (a hostPath or persistent volume instead of an emptyDir), a
    fresh Launcher can find a lock written by a pod that no longer exists.
    Left in place, the next ``fluidcr-ctrl checkpoint`` would see the lock
    immediately and report ``checkpoint-ready`` before the Worker has saved
    anything, so an external controller could tear the pod down mid-save.

    The lock name carries this pod's hostname, so the file found here can
    only have been written by an earlier pod of the same name, which cannot
    still exist; locks of other pods sharing the directory are never touched.

    Only a fresh start reaches this code: a Launcher restored by CRIU resumes
    inside ``_wait_for_lock_removal`` and never re-enters ``main``.
    """
    if os.path.exists(LOCK_PATH):
        _log(f"[Launcher] Removing stale lock at {LOCK_PATH}.")
        try:
            os.remove(LOCK_PATH)
        except FileNotFoundError:
            pass


def _slurp_checkpoint() -> Optional[bytes]:
    """Read the checkpoint into heap memory (survives CRIU)."""
    if not os.path.isfile(CHECKPOINT_PATH):
        _log(f"[Launcher] No checkpoint at {CHECKPOINT_PATH} to buffer.")
        return None
    with open(CHECKPOINT_PATH, "rb") as fh:
        buf = fh.read()
    size_mb = len(buf) / (1024 * 1024)
    _log(f"[Launcher] Checkpoint buffered ({size_mb:.1f} MB).")
    return buf


def _flush_checkpoint(buf: bytes) -> None:
    """Write the buffered checkpoint back to disk with ``fsync``."""
    ckpt_dir = os.path.dirname(CHECKPOINT_PATH)
    if ckpt_dir and not os.path.isdir(ckpt_dir):
        os.makedirs(ckpt_dir, exist_ok=True)
    with open(CHECKPOINT_PATH, "wb") as fh:
        fh.write(buf)
        fh.flush()
        os.fsync(fh.fileno())
    size_mb = len(buf) / (1024 * 1024)
    _log(f"[Launcher] Checkpoint flushed to disk ({size_mb:.1f} MB).")


def _spawn_worker(command: List[str], env: Dict[str, str]) -> int:
    """Spawn the user command and return its exit code."""
    _log(f"[Launcher] Spawning: {' '.join(command)}")
    global _worker
    launcher_pid = os.getpid()
    proc = subprocess.Popen(command, env=env)
    _worker = proc
    register_worker_pid(launcher_pid, proc.pid)
    try:
        proc.wait()
    finally:
        _worker = None
        unregister_worker_pid(launcher_pid)
    return proc.returncode


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main(command: List[str]) -> int:
    """Run the Launcher-Worker loop.

    Returns the final exit code to propagate to the caller.
    """
    # Ensure the in-container REST control API server is running while at least
    # one Launcher is active. If the port is already in use we assume another
    # instance has started it.
    ensure_api_server_started()
    _install_termination_handlers()

    # A checkpoint directory on persistent storage can carry a lock from a
    # previous pod; it must not be mistaken for this Launcher's own.
    _clear_stale_lock()

    env = _build_env()
    iteration = 0
    checkpoint_buffer: Optional[bytes] = None

    while True:
        # Flush RAM buffer -> disk before (re)spawning.
        if checkpoint_buffer is not None:
            _flush_checkpoint(checkpoint_buffer)
            checkpoint_buffer = None

        iteration += 1
        _log(f"[Launcher] ---- iteration {iteration} ----")

        rc = _spawn_worker(command, env)
        _log(f"[Launcher] Worker exited with code {rc}")

        if _terminate.is_set():
            _log(f"[Launcher] Stopped by signal {_terminate_signal} while the Worker ran.")
            return TERMINATED_EXIT_CODE

        if rc == 0:
            _log("[Launcher] Training complete.")
            return 0

        if rc == SNAPSHOT_EXIT_CODE:
            _log("[Launcher] Worker ready for snapshot.")

            if PERSISTENT_CHECKPOINT:
                _log("[Launcher] Persistent checkpoint storage; not buffering.")
            else:
                checkpoint_buffer = _slurp_checkpoint()

            _create_lock()
            _log(f"[Launcher] Lock at {LOCK_PATH}. Waiting for controller...")

            if not _wait_for_lock_removal():
                _log(f"[Launcher] Stopped by signal {_terminate_signal} while parked.")
                return TERMINATED_EXIT_CODE
            _log("[Launcher] Snapshot complete. Resuming...")
            continue

        # Unexpected failure.
        _log(f"[Launcher] Unexpected exit code {rc}. Aborting.")
        return rc


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _normalize_command(argv: List[str]) -> List[str]:
    """Prepend the Python interpreter for bare ``.py`` scripts."""
    if argv and argv[0].endswith(".py"):
        return [sys.executable, "-u"] + argv
    return argv


def main_cli() -> int:
    """CLI entrypoint for the ``fluidcr-launcher`` console script."""
    argv = sys.argv[1:]

    # Show help without spawning a worker.
    if not argv or argv[0] in ("-h", "--help"):
        print(
            "Usage: fluidcr-launcher [--debug] <command> [args ...]\n"
            "Example: fluidcr-launcher --debug python train.py --epochs 100",
            file=sys.stderr,
        )
        # Treat help as success so shells don't think this is an error.
        return 0

    debug = False
    if argv and argv[0] == "--debug":
        debug = True
        argv = argv[1:]

    if not argv:
        # No command provided after processing options.
        print(
            "Usage: fluidcr-launcher [--debug] <command> [args ...]\n"
            "Example: fluidcr-launcher --debug python train.py --epochs 100",
            file=sys.stderr,
        )
        return 1

    global DEBUG
    DEBUG = debug

    user_command = _normalize_command(argv)
    return main(user_command)

