"""
fluidcr.launcher -- FluidCR Launcher

This module contains the core Launcher implementation. It is exposed as
the ``fluidcr-launcher`` console script entrypoint.
"""

import ctypes
import errno
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

from fluidcr._config import RESUME_FD_ENV, SAVE_FD_ENV
from fluidcr.ctrl import ensure_api_server_started, register_worker_pid, unregister_worker_pid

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

# Lock file always lives next to the checkpoint.
LOCK_PATH: str = os.path.join(os.path.dirname(CHECKPOINT_PATH), "lock")

# Directory that contains sitecustomize.py (this script lives beside it).
_PAYLOAD_DIR: str = os.path.dirname(os.path.abspath(__file__))

# Global debug flag controlled by the ``--debug`` CLI option.
DEBUG: bool = False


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


def _wait_for_lock_removal() -> None:
    """Block until the external controller removes the lock file."""
    while os.path.exists(LOCK_PATH):
        time.sleep(POLL_INTERVAL)


def _memfd_create(name: str) -> int:
    """Create an anonymous in-memory file and return its descriptor.

    ``os.memfd_create`` is compiled in only when CPython was *built* against
    glibc >= 2.27. Anaconda builds against an older sysroot for manylinux
    compatibility, so the attribute is missing there even though the running
    kernel and libc both provide the call -- which is the common case inside ML
    images. Going through the libc symbol keeps the handover working on those
    interpreters rather than silently reverting to the shared volume.
    """
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name)

    libc = ctypes.CDLL(None, use_errno=True)
    create = getattr(libc, "memfd_create", None)
    if create is None:
        raise OSError(errno.ENOSYS, "memfd_create is not available in libc")
    create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
    create.restype = ctypes.c_int
    fd = create(name.encode(), 0)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def _open_memfd(tag: str) -> Optional[int]:
    """Create an anonymous in-memory file, or None where memfd is unavailable.

    Every caller falls back to CHECKPOINT_PATH, so a kernel or interpreter
    without memfd keeps the original disk-based behaviour.
    """
    try:
        return _memfd_create(f"fluidcr-{tag}")
    except (AttributeError, OSError) as exc:
        _log(f"[Launcher] memfd unavailable ({exc}); using {CHECKPOINT_PATH}.")
        return None


def _read_memfd(fd: int) -> bytes:
    """Read an in-memory file from the start to EOF."""
    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while True:
        chunk = os.read(fd, 1 << 20)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _slurp_checkpoint(save_fd: Optional[int]) -> Optional[bytes]:
    """Read the checkpoint into heap memory (survives CRIU).

    Prefers the descriptor the Worker saved into: those bytes never reached the
    shared volume, and the Worker is already dead, so this is the only remaining
    reference to them. Falls back to the file whenever the Worker wrote one --
    an unmodified checkpoint path, or a memfd the Worker could not use.
    """
    if save_fd is not None:
        buf = _read_memfd(save_fd)
        if buf:
            size_mb = len(buf) / (1024 * 1024)
            _log(f"[Launcher] Checkpoint buffered from memory ({size_mb:.1f} MB).")
            return buf

    if not os.path.isfile(CHECKPOINT_PATH):
        _log(f"[Launcher] No checkpoint at {CHECKPOINT_PATH} to buffer.")
        return None
    with open(CHECKPOINT_PATH, "rb") as fh:
        buf = fh.read()
    size_mb = len(buf) / (1024 * 1024)
    _log(f"[Launcher] Checkpoint buffered ({size_mb:.1f} MB).")
    return buf


def _handoff_checkpoint(buf: bytes) -> Optional[int]:
    """Publish the buffered checkpoint on an anonymous in-memory file.

    Returns a descriptor the next Worker reads instead of CHECKPOINT_PATH, or
    None when memfd is unavailable and the caller must fall back to disk.
    """
    fd = _open_memfd("resume")
    if fd is None:
        return None
    try:
        view = memoryview(buf)
        while view:
            view = view[os.write(fd, view):]
        os.lseek(fd, 0, os.SEEK_SET)
    except OSError as exc:
        os.close(fd)
        _log(f"[Launcher] memfd write failed ({exc}); using {CHECKPOINT_PATH}.")
        return None
    size_mb = len(buf) / (1024 * 1024)
    _log(f"[Launcher] Checkpoint handed over in memory ({size_mb:.1f} MB).")
    return fd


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


def _spawn_worker(
    command: List[str],
    env: Dict[str, str],
    save_fd: Optional[int] = None,
    resume_fd: Optional[int] = None,
) -> int:
    """Spawn the user command and return its exit code.

    The two descriptors have deliberately different lifetimes. *save_fd* is what
    the Worker checkpoints into, so the Launcher keeps its own reference and
    reads it after the Worker dies. *resume_fd* is already fully written, so the
    Launcher drops it the moment the Worker inherits it: the Worker then holds
    the only reference and the memory comes back as soon as it finishes loading.
    """
    _log(f"[Launcher] Spawning: {' '.join(command)}")
    launcher_pid = os.getpid()

    spawn_env = dict(env)
    pass_fds = []
    if save_fd is not None:
        spawn_env[SAVE_FD_ENV] = str(save_fd)
        pass_fds.append(save_fd)
    if resume_fd is not None:
        spawn_env[RESUME_FD_ENV] = str(resume_fd)
        pass_fds.append(resume_fd)

    try:
        proc = subprocess.Popen(command, env=spawn_env, pass_fds=tuple(pass_fds))
    finally:
        if resume_fd is not None:
            os.close(resume_fd)

    register_worker_pid(launcher_pid, proc.pid)
    try:
        proc.wait()
    finally:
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

    env = _build_env()
    iteration = 0
    checkpoint_buffer: Optional[bytes] = None

    while True:
        # Hand the buffered checkpoint to the next Worker through anonymous
        # memory. Only when that is impossible does it go back to disk, which is
        # the one case where the Worker has nothing else to load.
        resume_fd = _handoff_checkpoint(checkpoint_buffer) if checkpoint_buffer else None
        if checkpoint_buffer is not None:
            if resume_fd is None:
                _flush_checkpoint(checkpoint_buffer)
            checkpoint_buffer = None

        iteration += 1
        _log(f"[Launcher] ---- iteration {iteration} ----")

        # Opened before the spawn so the Worker inherits it, and held past the
        # spawn so the checkpoint outlives the Worker that wrote it.
        save_fd = _open_memfd("checkpoint")
        try:
            rc = _spawn_worker(command, env, save_fd, resume_fd)
            _log(f"[Launcher] Worker exited with code {rc}")

            if rc == 0:
                _log("[Launcher] Training complete.")
                return 0

            if rc != SNAPSHOT_EXIT_CODE:
                # Unexpected failure.
                _log(f"[Launcher] Unexpected exit code {rc}. Aborting.")
                return rc

            _log("[Launcher] Worker ready for snapshot.")
            checkpoint_buffer = _slurp_checkpoint(save_fd)
        finally:
            # Released before the lock goes up, and therefore before CRIU runs:
            # the snapshot then contains the checkpoint as ordinary heap memory
            # and nothing else, which is the shape restore already handles.
            if save_fd is not None:
                os.close(save_fd)

        _create_lock()
        _log(f"[Launcher] Lock at {LOCK_PATH}. Waiting for controller...")

        _wait_for_lock_removal()
        _log("[Launcher] Snapshot complete. Resuming...")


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

