"""
fluidcr.status -- What the pod is doing, in one word.

The Launcher answers ``GET /status`` with facts it can see on disk and in
``/proc``: its lock file, the registered Workers and whether they hold a GPU,
the step of the last checkpoint written. None of that comes from the Worker,
the process that actually copies the weights and writes ``latest.pt``. Between
the migration signal and the Worker's exit, a minute for a large model, the
endpoint reads exactly like normal training.

This module closes that gap with a note on disk and a decoder:

* **The note.** Each time the Worker changes what it is doing it writes a
  small JSON file next to the checkpoint, ``status.<hostname>.json``, holding
  the stage (``saving``, ``persist``, ...), the current step and when the
  stage began. A file rather than a message because the Worker exits at the
  end of every migration checkpoint, and the Launcher must still be able to
  read the last stage after it is gone. The write goes to a temporary file
  that is renamed over the note, so a reader never sees a half-written one.

* **The Launcher's own stage.** Kept in this process (the control server runs
  inside the Launcher): ``starting``, ``running``, ``parked``, ``resuming``,
  ``finished``, ``failed``, ``stopped``.

* **The decoder.** :func:`decode` reads the raw snapshot and returns one word
  from a fixed list and one sentence of evidence. Callers that want a verdict
  read ``status``; callers that want the evidence keep reading the raw fields.

Nothing here is ever allowed to raise into the training loop or the Launcher:
a monitor that kills the thing it monitors is worse than none.
"""

import json
import os
import socket
import threading
import time
from typing import Any, Dict, Optional, Tuple

from fluidcr._config import CHECKPOINT_PATH, log

# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

# What the Worker reports, in the order the stages occur during one migration.
WORKER_STAGES = (
    "starting",    # written by the Launcher at spawn, before the Worker says anything
    "restoring",   # loading a checkpoint into the model and optimizer
    "training",    # the training loop runs
    "snapshot",    # two-phase: copying the state off the GPU, training continues
    "persist",     # two-phase: writing the copy to disk in the background
    "requested",   # the migration signal arrived, waiting for the step boundary
    "saving",      # writing the migration checkpoint, GPU still held
    "releasing",   # checkpoint written, tearing the GPU context down
    "exiting",     # about to exit with the checkpoint exit code
)

LAUNCHER_STAGES = (
    "starting", "running", "parked", "resuming", "finished", "failed", "stopped",
)

# The fixed vocabulary a dashboard, the operator and a human share.
STATUSES = (
    "Starting", "Training", "Snapshotting", "Persisting", "CheckpointRequested",
    "Saving", "ReleasingGPU", "Parked", "Resuming", "Restoring", "Finished",
    "Stale", "Dead", "Unknown",
)

_STAGE_TO_STATUS = {
    "starting": "Starting",
    "restoring": "Restoring",
    "training": "Training",
    "snapshot": "Snapshotting",
    "persist": "Persisting",
    "requested": "CheckpointRequested",
    "saving": "Saving",
    "releasing": "ReleasingGPU",
    "exiting": "ReleasingGPU",
}

# Stages during which a Worker is expected to be alive; a note left in one of
# them with no Worker means the Worker died there.
_BUSY_STAGES = ("restoring", "training", "snapshot", "persist", "requested", "saving", "releasing")

# A note older than this with no Worker alive is a leftover, not a death.
STALE_AFTER_SECONDS: float = float(os.environ.get("FLUIDCR_STATUS_STALE_SECONDS", "600"))

# How often the training loop refreshes the ``training`` note with its step.
TRAINING_REFRESH_SECONDS: float = float(os.environ.get("FLUIDCR_STATUS_REFRESH_SECONDS", "10"))

# ---------------------------------------------------------------------------
# The note
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_last_stage: Optional[str] = None
_last_detail: str = ""
_last_write: float = 0.0
_warned = False
# Fields other modules add to every note (the checkpoint-frequency policy).
_extra: Dict[str, Any] = {}


def set_extra(key: str, value: Any) -> None:
    """Add *key* to every note written from now on (None removes it)."""
    with _lock:
        if value is None:
            _extra.pop(key, None)
        else:
            _extra[key] = value

# Stages owned by a background thread while the training loop goes on. The
# loop must not overwrite them with ``training``; it only refreshes the step,
# and the thread that owns the stage reports ``training`` when it is done.
_BACKGROUND_STAGES = ("snapshot", "persist")


def note_name() -> str:
    """Name of this pod's note, ``status.<hostname>.json``.

    The hostname is the pod name under Kubernetes, unique within a namespace,
    so several pods sharing one checkpoint directory never overwrite each
    other's note. ``FLUIDCR_STATUS_NAME`` overrides it.
    """
    name = os.environ.get("FLUIDCR_STATUS_NAME", "")
    if name:
        return name
    return f"status.{socket.gethostname()}.json"


def note_path(checkpoint_path: Optional[str] = None) -> str:
    """Where the note lives: next to the checkpoint file."""
    path = checkpoint_path or os.environ.get("FLUIDCR_CHECKPOINT_PATH", "") or CHECKPOINT_PATH
    return os.path.join(os.path.dirname(path), note_name())


def report(stage: str, step: Optional[int] = None, detail: str = "", path: Optional[str] = None) -> None:
    """Write the note: *stage* began now at *step*. Never raises.

    ``step`` is the number of optimizer steps completed; ``detail`` is a short
    free-text hint that ends up in the ``detail`` sentence of the status.
    """
    global _last_stage, _last_detail, _last_write, _warned
    note = {
        "stage": stage,
        "step": step,
        "detail": detail,
        "since": time.time(),
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
    }
    target = path or note_path()
    with _lock:
        note.update(_extra)
        try:
            _write_atomic(target, note)
            _last_stage = stage
            _last_detail = detail
            _last_write = note["since"]
        except OSError as exc:
            if not _warned:
                _warned = True
                log(f"status note not written to {target}: {exc}", level="DEBUG")
    log(f"status: {stage}" + (f" at step {step}" if step is not None else ""), level="DEBUG")


def report_training(step: int) -> None:
    """Refresh the ``training`` note with the current step, at most every few seconds.

    Called from the optimizer-step hook. The first call after any other stage
    writes at once, so a monitor sees the return to training without delay;
    later calls only keep the step current. While a two-phase snapshot or
    persist is in flight the stage belongs to the background thread: only
    the step is refreshed, and the thread reports ``training`` when done.
    """
    now = time.time()
    if _last_stage in _BACKGROUND_STAGES:
        if now - _last_write >= TRAINING_REFRESH_SECONDS:
            report(_last_stage, step, _last_detail)
        return
    if _last_stage == "training" and now - _last_write < TRAINING_REFRESH_SECONDS:
        return
    report("training", step)


def _write_atomic(target: str, note: Dict[str, Any]) -> None:
    directory = os.path.dirname(target)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = f"{target}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(note, fh)
    os.replace(tmp, target)


def read_note(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Return the note as a dictionary, or None when absent or unreadable."""
    target = path or note_path()
    try:
        with open(target, "r", encoding="utf-8") as fh:
            note = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(note, dict) or "stage" not in note:
        return None
    return note


def clear_note(path: Optional[str] = None) -> None:
    """Remove the note; used by tests and by a Launcher starting fresh."""
    try:
        os.remove(path or note_path())
    except OSError:
        pass


# ---------------------------------------------------------------------------
# The Launcher's own stage
# ---------------------------------------------------------------------------

_launcher_stage: Optional[str] = None
_launcher_since: float = 0.0
_launcher_detail: str = ""


def set_launcher_stage(stage: str, detail: str = "") -> None:
    """Record what the Launcher is doing; read back by ``GET /status``."""
    global _launcher_stage, _launcher_since, _launcher_detail
    _launcher_stage = stage
    _launcher_since = time.time()
    _launcher_detail = detail
    log(f"launcher stage: {stage}" + (f" ({detail})" if detail else ""), level="DEBUG")


def launcher_stage() -> Dict[str, Any]:
    return {
        "launcher_stage": _launcher_stage,
        "launcher_stage_age_seconds": (
            max(0.0, time.time() - _launcher_since) if _launcher_stage else None
        ),
        "launcher_stage_detail": _launcher_detail,
    }


# ---------------------------------------------------------------------------
# The decoder
# ---------------------------------------------------------------------------


def worker_fields(note: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The note flattened into the snapshot's ``worker_*`` fields."""
    if not note:
        return {
            "worker_stage": None,
            "worker_step": None,
            "worker_stage_age_seconds": None,
            "worker_stage_detail": "",
            "worker_note_pid": None,
            "worker_frequency": None,
        }
    since = note.get("since")
    age = max(0.0, time.time() - float(since)) if isinstance(since, (int, float)) else None
    return {
        "worker_stage": note.get("stage"),
        "worker_step": note.get("step"),
        "worker_stage_age_seconds": age,
        "worker_stage_detail": note.get("detail") or "",
        "worker_note_pid": note.get("pid"),
        "worker_frequency": note.get("frequency"),
    }


def decode(snapshot: Dict[str, Any]) -> Tuple[str, str]:
    """Turn the raw snapshot into ``(status, detail)``.

    The order of the rules is the order of evidence strength: a lock file is
    the Launcher's own statement and wins over the Worker's note; the
    Launcher's in-process stage settles the gaps where there is neither a
    Worker nor a lock; the Worker's note describes everything in between.
    """
    workers = snapshot.get("workers") or []
    alive = len(workers) > 0
    gpu_alive = int(snapshot.get("gpu_workers_alive") or 0)
    own_lock = bool(snapshot.get("own_lock"))
    lock_age = snapshot.get("own_lock_age_seconds")
    stage = snapshot.get("worker_stage")
    step = snapshot.get("worker_step")
    age = snapshot.get("worker_stage_age_seconds")
    hint = snapshot.get("worker_stage_detail") or ""
    launcher = snapshot.get("launcher_stage")
    pid = snapshot.get("worker_note_pid")

    at = f" at step {step}" if step is not None else ""
    for_ = f" for {age:.0f} s" if isinstance(age, (int, float)) else ""
    who = f"worker {pid}" if pid else "worker"

    if own_lock:
        if alive:
            if stage in _BUSY_STAGES:
                return _STAGE_TO_STATUS[stage], (
                    f"lock present but {who} still alive and {stage}{at}{for_}; "
                    "not safe to dump"
                )
            return "Stale", f"lock present but a worker is alive ({gpu_alive} on the GPU); not safe to dump"
        if launcher in (None, "parked"):
            lock_for = f" for {lock_age:.0f} s" if isinstance(lock_age, (int, float)) else ""
            return "Parked", f"checkpoint written{at}, worker gone, lock held{lock_for}; safe to dump"
        return "Stale", f"lock present but the launcher is {launcher}; a leftover of an earlier round"

    if launcher == "finished":
        return "Finished", f"training completed{at}"
    if launcher == "failed":
        return "Dead", snapshot.get("launcher_stage_detail") or f"worker exited unexpectedly{at}"
    if launcher == "stopped":
        return "Finished", snapshot.get("launcher_stage_detail") or "launcher stopped by signal"

    if alive:
        if stage is None:
            return "Starting", f"{who} alive, no note yet"
        status = _STAGE_TO_STATUS.get(stage)
        if status is None:
            return "Unknown", f"{who} reports an unknown stage {stage!r}"
        extra = f" ({hint})" if hint else ""
        return status, f"{who} {stage}{at}{for_}{extra}"

    # Nobody alive and no lock: the Launcher is between Workers, or something died.
    if launcher == "resuming":
        return "Resuming", "lock removed, new worker starting"
    if launcher == "starting":
        return "Starting", "launcher starting, no worker yet"
    if stage is None:
        return "Stale", "no worker, no lock and no note"
    if isinstance(age, (int, float)) and age > STALE_AFTER_SECONDS:
        return "Stale", f"note says {stage}{at} but it is {age:.0f} s old and no worker is alive"
    if stage in _BUSY_STAGES:
        return "Dead", f"{who} was {stage}{at}{for_} and is gone without a lock"
    if stage == "exiting":
        return "Resuming", f"{who} exited for migration{at}; lock not yet written"
    return "Stale", f"note says {stage}{at}, no worker alive"
