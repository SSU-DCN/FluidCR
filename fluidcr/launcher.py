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

# Directory prepended to the Worker's PYTHONPATH so the interpreter auto-imports
# FluidCR's sitecustomize.py. It holds that single file on purpose: PYTHONPATH
# outranks the standard library, which is what beats the empty sitecustomize.py
# Debian-based interpreters ship inside the stdlib directory, but also means
# every other name in here would shadow a stdlib module in the Worker. Pointing
# this at the package directory or at site-packages is therefore wrong in both
# directions -- see fluidcr/_bootstrap/sitecustomize.py.
_PAYLOAD_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_bootstrap")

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


def _reap_orphans() -> None:
    """Collect exited processes that were re-parented to the Launcher.

    As PID 1 of a container the Launcher inherits every process whose parent
    died -- e.g. the local Ray instance a Ray driver Worker started. Left
    unreaped they stay zombies in the process table and in the container's
    CRIU image. Only called while no Worker runs, so it cannot steal the exit
    status ``subprocess`` waits for.
    """
    while True:
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        except OSError:
            return
        if pid == 0:
            return


def _wait_for_lock_removal() -> None:
    """Block until the external controller removes the lock file."""
    while os.path.exists(LOCK_PATH):
        _reap_orphans()
        time.sleep(POLL_INTERVAL)


def _remove_lock_quietly() -> None:
    """Remove the lock file, ignoring one that is already gone."""
    try:
        os.remove(LOCK_PATH)
    except OSError:
        pass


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


def _checkpoint_held(fd: Optional[int]) -> bool:
    """True when *fd* holds a checkpoint the Worker actually wrote.

    An empty descriptor means the Worker saved somewhere else -- it had no
    descriptor to use, or it exited without checkpointing at all.
    """
    if fd is None:
        return False
    try:
        size = os.fstat(fd).st_size
    except OSError:
        return False
    if size == 0:
        return False
    _log(f"[Launcher] Checkpoint held in memory ({size / (1024 * 1024):.1f} MB).")
    return True


def _close_quietly(fd: Optional[int]) -> None:
    """Close a descriptor, ignoring one that is already gone."""
    if fd is None:
        return
    try:
        os.close(fd)
    except OSError:
        pass


def _wait_through_interrupt(proc: subprocess.Popen) -> None:
    """Wait for the Worker, riding out a Ctrl+C instead of abandoning it.

    A terminal delivers Ctrl+C to the whole foreground process group, so the
    Worker receives the same SIGINT and is already winding down, possibly in
    the middle of saving. Returning at once would orphan it, cut its last output
    off from whoever is following this process, and surface the interrupt as a
    traceback. The first interrupt therefore keeps waiting; a second one kills
    the Worker, the way out of one that ignores SIGINT. KeyboardInterrupt is
    raised again once the Worker is gone, so the caller still ends the run.
    """
    interrupted = False
    while True:
        try:
            proc.wait()
            break
        except KeyboardInterrupt:
            if interrupted:
                proc.kill()
            else:
                interrupted = True
                _log("[Launcher] Interrupted. Waiting for the Worker to exit "
                     "(Ctrl+C again to kill it).")
    if interrupted:
        raise KeyboardInterrupt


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
        _wait_through_interrupt(proc)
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
    resume_fd: Optional[int] = None

    while True:
        iteration += 1
        _log(f"[Launcher] ---- iteration {iteration} ----")

        # A fresh descriptor for this round's checkpoint, opened before the
        # spawn so the Worker inherits it. The Launcher keeps its own reference
        # past the spawn, which is the whole point: the Worker's copy dies with
        # it at os._exit, and this one is what keeps the bytes alive.
        save_fd = _open_memfd("checkpoint")
        try:
            rc = _spawn_worker(command, env, save_fd, resume_fd)
        finally:
            # _spawn_worker closed the resume descriptor as soon as the Worker
            # inherited it, so the Worker now holds the only reference and the
            # memory comes back the moment it finishes loading.
            resume_fd = None
        _reap_orphans()
        _log(f"[Launcher] Worker exited with code {rc}")

        if rc == 0:
            _close_quietly(save_fd)
            _log("[Launcher] Training complete.")
            return 0

        if rc != SNAPSHOT_EXIT_CODE:
            # Unexpected failure.
            _close_quietly(save_fd)
            _log(f"[Launcher] Unexpected exit code {rc}. Aborting.")
            return rc

        _log("[Launcher] Worker ready for snapshot.")

        # The checkpoint stays where the Worker wrote it. Held open across the
        # lock, it is what CRIU carries in the snapshot, and the same descriptor
        # is handed to the Worker that comes back -- no copy in between.
        if _checkpoint_held(save_fd):
            resume_fd = save_fd
        else:
            # Nothing in the descriptor: the Worker saved to CHECKPOINT_PATH
            # instead, and the next one reads it from there.
            _close_quietly(save_fd)

        _create_lock()
        _log(f"[Launcher] Lock at {LOCK_PATH}. Waiting for controller...")

        try:
            _wait_for_lock_removal()
        except KeyboardInterrupt:
            # The held checkpoint dies with this process, so nobody is coming
            # back for this snapshot. Left behind, the lock would still be
            # listed by `fluidcr-ctrl` as a parked job.
            _remove_lock_quietly()
            raise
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
    try:
        return main(user_command)
    except KeyboardInterrupt:
        # Ctrl+C is how a run started from a terminal is meant to end, so it is
        # reported with the status a shell gives an interrupted command rather
        # than as a traceback.
        _log("[Launcher] Interrupted.")
        return 130

