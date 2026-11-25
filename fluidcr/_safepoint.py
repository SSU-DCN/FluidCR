"""
fluidcr._safepoint -- When a checkpoint request is served, for every framework.

The unit of progress is one weight update: ``optimizer.step()`` (plain
PyTorch, the HF Trainer, Ray Train, torchrun ranks, notebook cells) or
``DeepSpeedEngine.step()``. A checkpoint always sits between two updates, so
the weights, the optimizer state and the data position agree; work done since
the last update (the forward and backward of the current batch, the
micro-batches of an unfinished gradient-accumulation window) is not saved and
is done again after the restore.

* One training process: save as soon as the request is seen -- at the next
  Python instruction of the training thread, so a CUDA call or kernel in
  flight completes first. Inside an update, save the moment it returns
  (:func:`defer`, run by :func:`exit_update`).
* Several ranks: every rank agrees on the next update boundary first (one
  all-reduce per step, see the backends); stopping one rank anywhere else
  would leave its peers inside a collective.

``FLUIDCR_IMMEDIATE_CHECKPOINT=0`` makes one training process wait for the
next update boundary too. ``FLUIDCR_RAY_IMMEDIATE_CHECKPOINT`` is the older
name of the same switch.

This module decides when; how a framework saves (in the signal handler, from
Ray's request thread, the notebook namespace, a DeepSpeed engine) stays with
the framework.
"""

import os
import sys
import threading
from typing import Callable, Optional


def _flag(name: str, default: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None:
        return None if default is None else _flag_value(default)
    return _flag_value(raw)


def _flag_value(raw: str) -> bool:
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _immediate_default() -> bool:
    value = _flag("FLUIDCR_IMMEDIATE_CHECKPOINT", None)
    if value is None:
        value = _flag("FLUIDCR_RAY_IMMEDIATE_CHECKPOINT", "1")
    return bool(value)


# One training process saves at once (True) or at the next update (False).
IMMEDIATE: bool = _immediate_default()

# Depth of weight updates in progress on the training thread (0: outside).
_depth: int = 0

# What to run when the update in progress returns, set by a deferred request.
_deferred: Optional[Callable[[], None]] = None
_lock = threading.Lock()


def enter_update() -> None:
    global _depth
    _depth += 1


def exit_update() -> None:
    """End of an update; serves a request deferred during it (may not return)."""
    global _depth
    _depth -= 1
    if _depth == 0 and _deferred is not None:
        run_deferred()


def in_update() -> bool:
    """True while the training thread is inside a weight update."""
    return _depth > 0


def defer(action: Callable[[], None]) -> None:
    """Run *action* when the update in progress returns."""
    global _deferred
    with _lock:
        if _deferred is None:
            _deferred = action


def deferred() -> bool:
    return _deferred is not None


def run_deferred() -> None:
    global _deferred
    with _lock:
        action, _deferred = _deferred, None
    if action is not None:
        action()


def single_training_process(unknown: bool = False) -> bool:
    """True unless this process is one rank of a process group with peers.

    Read from ``torch.distributed`` once it is initialised, from
    ``WORLD_SIZE`` (torchrun, deepspeed and the other launchers set it) before
    that. When neither says, the caller's *unknown*: a Ray task is one
    process, a rank of a ``FLUIDCR_DISTRIBUTED`` job may still be joining.
    """
    dist = sys.modules.get("torch.distributed")
    try:
        if dist is not None and dist.is_available() and dist.is_initialized():
            return dist.get_world_size() <= 1
    except Exception:
        return False
    try:
        return int(os.environ["WORLD_SIZE"]) <= 1
    except (KeyError, ValueError):
        return unknown


def serve(action: Callable[[], None]) -> None:
    """Serve a request of one training process with *action* (which saves and exits).

    Now, unless an update is in progress or FLUIDCR_IMMEDIATE_CHECKPOINT=0:
    then when the update in progress, or the next one, returns.
    """
    if IMMEDIATE and not in_update():
        action()
        return
    defer(action)
