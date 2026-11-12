"""
fluidcr._config -- Centralised configuration and logging.

All tunables are read from environment variables at import time.
"""

import contextlib
import os
import sys
from typing import Any, Callable, Iterator, Optional

# ---------------------------------------------------------------------------
# Environment-driven configuration
# ---------------------------------------------------------------------------

CHECKPOINT_PATH: str = os.environ.get(
    "FLUIDCR_CHECKPOINT_PATH", "/checkpoint/latest.pt"
)

EXIT_CODE: int = int(os.environ.get("FLUIDCR_EXIT_CODE", "99"))

# Replaces CHECKPOINT_PATH where the file depends on state only known later,
# such as the rank of a Ray training worker (see fluidcr.ray_integration).
_checkpoint_path_resolver: Optional[Callable[[], str]] = None


def set_checkpoint_path_resolver(resolver: Optional[Callable[[], str]]) -> None:
    """Make :func:`checkpoint_path` return ``resolver()`` instead of CHECKPOINT_PATH."""
    global _checkpoint_path_resolver
    _checkpoint_path_resolver = resolver


def checkpoint_path() -> str:
    """The checkpoint file this process saves to and resumes from."""
    resolver = _checkpoint_path_resolver
    if resolver is not None:
        try:
            return resolver()
        except Exception:
            pass
    return CHECKPOINT_PATH

# Descriptors the Launcher hands down through ``pass_fds``. Both point at
# anonymous memory, so the checkpoint moves between the two processes without
# touching the shared volume. Read at call time, not import time: the Launcher
# sets them per spawn, and a Worker that outlives one round must not reuse the
# descriptor of a previous one.
SAVE_FD_ENV: str = "FLUIDCR_SAVE_FD"
RESUME_FD_ENV: str = "FLUIDCR_RESUME_FD"

# Written next to the lock by a Worker that declines a checkpoint and keeps
# running (JSON with a "reason"), so `fluidcr-ctrl checkpoint --wait` can report
# why no lock is coming instead of waiting out its timeout.
REFUSED_FILE: str = "refused"

# Logging verbosity: DEBUG, INFO (default), QUIET
LOG_LEVEL: str = os.environ.get("FLUIDCR_LOG_LEVEL", "INFO").upper()

# ---------------------------------------------------------------------------
# Checkpoint handover
# ---------------------------------------------------------------------------

def inherited_fd(name: str) -> Optional[int]:
    """Return the descriptor published under environment variable *name*.

    None when it is unset, unparseable, or no longer open -- every caller has a
    file-backed fallback, so an unusable descriptor degrades instead of failing.
    """
    raw = os.environ.get(name, "")
    if not raw:
        return None
    try:
        fd = int(raw)
        os.fstat(fd)
    except (ValueError, OSError):
        return None
    # The variable is inherited by every descendant, the descriptor only where
    # nothing closed it: a rank spawned by a multi-process launcher (deepspeed,
    # torchrun) sees the number, but it may name an unrelated file there.
    try:
        target = os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        return fd  # no /proc to tell; trust the variable
    if "memfd:fluidcr-" not in target:
        return None
    return fd


@contextlib.contextmanager
def open_checkpoint() -> Iterator[Optional[Any]]:
    """Yield a seekable stream over the checkpoint to resume from, or None.

    Prefers the Launcher's in-memory handover; falls back to checkpoint_path().
    The stream is a duplicate, so closing it leaves the handover intact for a
    second reader -- the HF Trainer peeks at the epoch before the optimizer that
    triggers the real load exists.
    """
    fd = inherited_fd(RESUME_FD_ENV)
    if fd is not None:
        os.lseek(fd, 0, os.SEEK_SET)
        stream = os.fdopen(os.dup(fd), "rb")
        try:
            yield stream
        finally:
            stream.close()
        return
    path = checkpoint_path()
    if not os.path.isfile(path):
        yield None
        return
    with open(path, "rb") as stream:
        yield stream


def release_checkpoint_handover() -> None:
    """Close the resume handover, returning its memory to the kernel.

    Called once the weights are in the model: the Worker holds the last
    reference, so this is what turns the anonymous memory loose instead of
    letting it sit for the whole training run.
    """
    fd = inherited_fd(RESUME_FD_ENV)
    os.environ.pop(RESUME_FD_ENV, None)
    if fd is None:
        return
    try:
        os.close(fd)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Lightweight logger
# ---------------------------------------------------------------------------

_LEVELS = {"DEBUG": 0, "INFO": 1, "QUIET": 2}


def log(msg: str, *, level: str = "INFO") -> None:
    """Print a ``[FluidCR]``-prefixed message if *level* >= configured threshold."""
    if _LEVELS.get(level, 1) >= _LEVELS.get(LOG_LEVEL, 1):
        print(f"[FluidCR] {msg}", flush=True)


def warn(msg: str) -> None:
    """Print a warning to *stderr* (always shown, even in QUIET mode)."""
    print(f"[FluidCR] WARNING -- {msg}", file=sys.stderr, flush=True)
