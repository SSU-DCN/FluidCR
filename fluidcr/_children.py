"""
fluidcr._children -- End the processes a Worker started before it exits.

A Worker leaves for its checkpoint with ``os._exit``, which skips interpreter
shutdown, so nothing it started is told to stop. Its children are reparented
to the container's PID 1 and dumped with the container. A child forked after
CUDA was initialised -- a DataLoader worker is the common case -- still has the
NVIDIA device files open and mapped, and CRIU refuses the dump
("Can't handle non-regular mapping"). PyTorch's own watchdog ends such a
worker only after it notices the new parent, about five seconds later, which
is after the Launcher has already signalled that the container can be dumped.

PyTorch also installs a SIGCHLD handler that raises ``RuntimeError`` on the
main thread when one of its DataLoader workers dies. Killing the workers with
that handler in place aborts the caller before it reaches ``os._exit``, so the
handler is reset first.
"""

import os
import signal
import threading
import time
from typing import List, Tuple

from fluidcr import _gpu


def is_zombie(pid: int) -> bool:
    """True when *pid* has exited (or is gone) and holds nothing any more."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            stat = f.read()
        return stat[stat.rindex(")") + 2] == "Z"
    except (OSError, ValueError, IndexError):
        return True


def disarm_child_handler() -> None:
    """Restore the default SIGCHLD disposition, dropping PyTorch's handler.

    Only the main thread may change a signal disposition. On any other thread
    (the checkpoint watchdog) the main thread is stuck in a C call and cannot
    run the handler anyway.
    """
    if threading.current_thread() is not threading.main_thread():
        return
    try:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    except (ValueError, OSError):
        pass


def stop_descendants(timeout: float) -> List[Tuple[int, str]]:
    """SIGKILL every process below this one and wait until none holds the GPU.

    Returns ``(pid, command line)`` of the processes still holding the GPU when
    *timeout* runs out; empty when the container is safe to dump.
    """
    disarm_child_handler()
    me = os.getpid()
    killed: List[int] = []
    deadline = time.monotonic() + timeout
    # Repeat until nothing is left below this process: a child may fork while
    # the first round of signals is on its way.
    while time.monotonic() < deadline:
        alive = [pid for pid in _gpu.descendants(me) if not is_zombie(pid)]
        if not alive:
            break
        for pid in alive:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        killed.extend(pid for pid in alive if pid not in killed)
        time.sleep(0.05)
    while time.monotonic() < deadline:
        if not any(_gpu.holds_gpu(pid) for pid in killed):
            return []
        time.sleep(0.1)
    return [(pid, _gpu.command_line(pid)) for pid in killed if _gpu.holds_gpu(pid)]
