"""
fluidcr.agent -- Multi-process launchers as the Launcher's Worker.

``fluidcr-launcher deepspeed --num_gpus 2 train.py`` (or ``torchrun
--nproc_per_node 2 train.py``) makes the Worker a launcher process that holds
no training state: the ranks are processes it spawned, possibly through
another launcher (the ``deepspeed`` runner starts ``deepspeed.launcher.launch``,
which starts the ranks). ``fluidcr-ctrl`` signals the Worker only.

Such a process is an *agent*. On SIGUSR1 it forwards the signal to the nearest
descendants that handle SIGUSR1 (FluidCR is loaded there: the ranks, or a
nested launcher that is an agent in turn), then waits in the handler for them
to exit, and exits with the snapshot code when they all did. Waiting inside
the handler is what keeps the launcher's own monitor loop from running: both
``deepspeed.launcher.launch`` and torchrun kill every rank as soon as one
exits with a non-zero code, which would cut off the ranks still saving.

A process is an agent only while it tracks no model, optimizer or engine, so a
training script with DataLoader workers is never mistaken for one; forked
copies of the agent itself and multiprocessing helpers are never signalled.
"""

import os
import signal
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from fluidcr import _gpu
from fluidcr._config import EXIT_CODE, log, warn

# Upper bound on the wait for the ranks to save and exit. Each DeepSpeed rank
# has its own save watchdog; this is the backstop for one that never exits.
TIMEOUT: float = float(os.environ.get("FLUIDCR_AGENT_CHECKPOINT_TIMEOUT", "1800") or 1800)

# A checkpoint requested while the ranks are still starting: how long to wait
# for one to install its SIGUSR1 handler.
STARTUP_WAIT: float = float(os.environ.get("FLUIDCR_AGENT_STARTUP_WAIT", "30") or 30)

_SIGUSR1_MASK = 1 << (signal.SIGUSR1 - 1) if hasattr(signal, "SIGUSR1") else 0
_HELPER_MARKERS = ("multiprocessing.spawn", "multiprocessing.forkserver", "multiprocessing.resource_tracker")

_forwarding = False


def _catches_sigusr1(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("SigCgt:"):
                    return bool(int(line.split()[1], 16) & _SIGUSR1_MASK)
    except (OSError, ValueError, IndexError):
        pass
    return False


def _cmdline(pid: int) -> bytes:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            return fh.read()
    except OSError:
        return b""


def _state(pid: int) -> Optional[str]:
    """Process state letter, or None when the process is gone."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            stat = fh.read()
        return stat[stat.rindex(")") + 2:].split()[0]
    except (OSError, ValueError, IndexError):
        return None


def _scan(root: Optional[int] = None) -> Tuple[List[int], List[int]]:
    """``(handlers, others)`` among the processes *root* started.

    *handlers* are the nearest descendants that handle SIGUSR1; *others* the
    started processes passed through on the way (a shell, a rank that has not
    loaded FluidCR yet). Forks of *root* (no exec, e.g. DataLoader workers of a
    script) and multiprocessing helpers are in neither, nor is anything below them.
    """
    root = os.getpid() if root is None else root
    table = _gpu.process_table()
    children: Dict[int, List[int]] = {}
    for pid, ppid in table.items():
        children.setdefault(ppid, []).append(pid)
    own = _cmdline(root)
    handlers: List[int] = []
    others: List[int] = []
    queue = sorted(children.get(root, []))
    while queue:
        pid = queue.pop(0)
        cmd = _cmdline(pid)
        if not cmd or cmd == own or any(m.encode() in cmd for m in _HELPER_MARKERS):
            continue
        if _state(pid) in (None, "Z", "X"):
            continue
        if _catches_sigusr1(pid):
            handlers.append(pid)
        else:
            others.append(pid)
            queue.extend(sorted(children.get(pid, [])))
    return handlers, others


def targets(root: Optional[int] = None) -> List[int]:
    """Nearest descendants of *root* that handle SIGUSR1, looking through shells."""
    return _scan(root)[0]


def has_training_state() -> bool:
    """True when this process holds anything FluidCR would checkpoint itself."""
    from fluidcr import deepspeed_integration, notebook

    if deepspeed_integration.owns_checkpoint() or notebook.attached():
        return True
    pt = sys.modules.get("fluidcr.backends.pytorch")
    if pt is None:
        return False
    try:
        return bool(pt._live_refs(pt._tracked_optimizers) or pt._root_models())
    except Exception:
        return True


def is_agent() -> bool:
    """True when SIGUSR1 here must be forwarded to the processes this one started."""
    if has_training_state():
        return False
    handlers, others = _scan()
    # Ranks that already saved and exited count too: their exit is the verdict.
    return bool(handlers or others or _ended_children())


def is_forwarding() -> bool:
    """True once this process started forwarding a checkpoint to its ranks."""
    return _forwarding


_RUNNING = object()


def _exit_code(pid: int) -> Any:
    """Exit code of a finished child; None when not collectable from here;
    ``_RUNNING`` while it is still exiting."""
    try:
        got, status = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        log(f"PID {pid} is not a child of this process; exit code unknown.", level="DEBUG")
        return None
    if got == 0:
        # The thread-group leader shows as a zombie while the process's other
        # threads (NCCL, CUDA) are still tearing down; it is not reapable yet.
        return _RUNNING
    if hasattr(os, "waitstatus_to_exitcode"):
        return os.waitstatus_to_exitcode(status)
    return os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)


def _wait(pids: List[int], timeout: float) -> Dict[int, Optional[int]]:
    """Wait for every pid to exit; ``{pid: exit code or None}``. Missing keys timed out."""
    codes: Dict[int, Optional[int]] = {}
    deadline = time.monotonic() + timeout
    while len(codes) < len(pids) and time.monotonic() < deadline:
        for pid in pids:
            if pid in codes:
                continue
            state = _state(pid)
            if state is None or state in ("Z", "X"):
                code = _exit_code(pid)
                if code is not _RUNNING:
                    codes[pid] = code
        time.sleep(0.2)
    return codes


def _ended_children() -> List[int]:
    """Direct children that exited and were not reaped yet (zombies)."""
    me = os.getpid()
    return sorted(
        pid for pid, ppid in _gpu.process_table().items()
        if ppid == me and _state(pid) == "Z"
    )


def _verdict(pids: List[int], codes: Dict[int, Any]) -> int:
    """The snapshot code when every pid exited with it, else a failure code."""
    rc = EXIT_CODE
    for pid in pids:
        if pid not in codes or codes[pid] is _RUNNING:
            warn(f"PID {pid} did not exit within {TIMEOUT:.0f}s of the checkpoint request.")
            rc = 1
        elif codes[pid] not in (None, EXIT_CODE):
            warn(f"PID {pid} exited with {codes[pid]} instead of {EXIT_CODE} while checkpointing.")
            if rc == EXIT_CODE:
                rc = codes[pid] if codes[pid] and codes[pid] > 0 else 1
    return rc


def _kill_descendants() -> None:
    for pid in reversed(_gpu.descendants(os.getpid())):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def notify_parent() -> None:
    """Tell the agent that started this rank that it is about to checkpoint.

    A rank can decide to checkpoint without its agent having been asked: the
    request reached another node, and the ranks agreed on it at a step
    boundary. Signalling the parent makes it forward and wait (it is a no-op
    for one already doing so) instead of treating the rank's exit as a failure.

    Only an agent is signalled: never the Launcher (a direct Worker's parent),
    and never a process without a SIGUSR1 handler, for which the signal is fatal.
    """
    parent = os.getppid()
    if parent <= 1 or not _catches_sigusr1(parent):
        return
    launcher = os.environ.get("FLUIDCR_LAUNCHER_PID", "")
    if launcher == str(parent):
        return
    cmd = _cmdline(parent)
    if b"fluidcr-launcher" in cmd or b"fluidcr.launcher" in cmd:
        return
    # Only a launcher that kills its ranks on a non-zero exit needs this:
    # torchrun (its ranks carry TORCHELASTIC_RUN_ID) and DeepSpeed's. Any other
    # parent -- a script using multiprocessing, a test runner -- is left alone.
    if not os.environ.get("TORCHELASTIC_RUN_ID") and b"deepspeed" not in cmd:
        return
    log(f"Rank {os.getpid()}: telling launcher process {parent} about the checkpoint.")
    try:
        os.kill(parent, signal.SIGUSR1)
    except OSError:
        pass


def forward_and_exit() -> None:
    """Checkpoint the ranks below this process, then exit with their verdict."""
    global _forwarding
    if _forwarding:
        return
    _forwarding = True

    # A rank that checkpointed on its own (see notify_parent) may already have
    # exited, unreaped while this handler keeps the launcher's monitor loop
    # from running: its exit code is the verdict, not a missing rank.
    found, ended = targets(), _ended_children()
    deadline = time.monotonic() + STARTUP_WAIT
    while not found and not ended and time.monotonic() < deadline:
        time.sleep(0.5)
        found, ended = targets(), _ended_children()
    if not found and ended:
        codes = _wait(ended, TIMEOUT)
        rc = _verdict(ended, codes)
        log(f"Launcher process {os.getpid()}: ranks done ({codes}); exiting with {rc}.")
        _kill_descendants()
        os._exit(rc)
    if not found:
        # Nothing below has FluidCR loaded yet: there is no state newer than the
        # last checkpoint, which the next Worker resumes from.
        warn("checkpoint requested but no rank below this launcher handles it; "
             "stopping the ranks.")
        _kill_descendants()
        os._exit(EXIT_CODE)

    log(f"Launcher process {os.getpid()}: forwarding the checkpoint to PID(s) {found}.")
    for pid in found:
        try:
            os.kill(pid, signal.SIGUSR1)
        except OSError:
            pass

    pids = found + [pid for pid in _ended_children() if pid not in found]
    codes = _wait(pids, TIMEOUT)
    rc = _verdict(pids, codes)
    log(f"Launcher process {os.getpid()}: ranks done ({codes}); exiting with {rc}.")
    _kill_descendants()
    os._exit(rc)
