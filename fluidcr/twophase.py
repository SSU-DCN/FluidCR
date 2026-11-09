"""
fluidcr.twophase -- Checkpoint and keep training.

The migration checkpoint (``SIGUSR1``) saves and then kills the Worker, because
the GPU has to be free before the container can be snapshotted. This module
adds the other kind of checkpoint, the one that does not end the Worker: a
periodic or on-demand save of the same ``latest.pt`` while training continues.
It is the fault-tolerance mode, and the state it writes is also what a
migration triggered later can find already on the volume.

The design is CheckFreq's two phases (Mohan, Phanishayee, Chidambaram, FAST
2021), applied transparently from the optimizer-step hook the payload already
owns:

* **Snapshot.** At the step boundary, after ``optimizer.step()`` has returned,
  every tensor of the model and optimizer state is copied into a buffer that
  this module owns. The copies are issued on a side CUDA stream and are *not*
  waited for here: the next iteration's forward and backward pass only read
  the parameters, so the copy overlaps them. The one point where the copy must
  be complete is the next ``optimizer.step()``, which is the first thing that
  mutates the state; ``before_step`` waits there, and the time it waits is the
  only stall the training loop sees. The buffers live in pinned host memory
  by default (``FLUIDCR_SNAPSHOT_DEVICE=cpu``) or on the GPU
  (``FLUIDCR_SNAPSHOT_DEVICE=cuda``) when memory allows; they are allocated
  once and reused by every later snapshot.

* **Persist.** A background thread waits for the copies, serialises the buffers
  with ``torch.save`` to ``<path>.tmp``, ``fsync``s, renames over ``latest.pt``
  and writes the metadata sidecar. At most one persist is in flight: a snapshot
  requested while the previous persist is still writing waits for it, so a
  checkpoint is never abandoned half-written and the buffers are never
  overwritten while being read.

The file written is byte-for-byte the format ``_save_checkpoint`` produces, so
the resume path (``_try_load_checkpoint``) needs no change: a pod that dies and
comes back finds the last persisted step and skips forward to it.

Triggers:

* ``FLUIDCR_CHECKPOINT_INTERVAL=N`` -- every N optimizer steps (0, the default,
  disables the periodic checkpoint). ``auto`` lets the payload choose and
  adapt the interval from its own step and checkpoint times
  (``fluidcr.frequency``).
* ``SIGUSR2`` -- one checkpoint at the next step boundary; ``fluidcr-ctrl
  snapshot`` and ``POST /snapshot`` send it to the registered Worker.

``FLUIDCR_CHECKPOINT_MODE=sync`` replaces the two phases with a plain
``torch.save`` on the training thread at the same trigger points. It exists as
the baseline the two-phase numbers are read against, and is not meant for use.

Distributed jobs: the periodic trigger fires on every rank at the same step by
construction. The on-demand trigger reaches one rank only and is therefore
ignored with a warning when ``FLUIDCR_DISTRIBUTED=1``.
"""

import atexit
import copy
import os
import threading
import time
from typing import Any, Dict, List, Optional

from fluidcr import frequency as _frequency
from fluidcr._config import CHECKPOINT_PATH, log, warn

# ---------------------------------------------------------------------------
# Settings, read once at import. Tests override the module attributes.
# ---------------------------------------------------------------------------

_interval_env = os.environ.get("FLUIDCR_CHECKPOINT_INTERVAL", "0").strip().lower()
AUTO: bool = _interval_env == "auto"
INTERVAL: int = 0 if AUTO else int(_interval_env or 0)
MODE: str = os.environ.get("FLUIDCR_CHECKPOINT_MODE", "two-phase").strip().lower()
SNAPSHOT_DEVICE: str = os.environ.get("FLUIDCR_SNAPSHOT_DEVICE", "cpu").strip().lower()

_VALID_MODES = ("two-phase", "sync")

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

_requested = threading.Event()        # SIGUSR2 arrived; checkpoint at the next boundary
_lock = threading.Lock()
_count: int = 0                       # checkpoints taken by this process
_buffers: Dict[Any, Any] = {}         # (data_ptr, shape, dtype, device) -> buffer
_buffer_bytes: int = 0
_stream: Any = None                   # side CUDA stream for the snapshot copies
_pending_event: Any = None            # CUDA event recorded after the last copies
_pending_step: int = -1               # step the pending snapshot belongs to
_persist_thread: Optional[threading.Thread] = None
_warned_no_persistent: bool = False
_auto_checked: bool = False


def request_snapshot() -> None:
    """Ask for one checkpoint at the next optimizer-step boundary (SIGUSR2)."""
    _requested.set()


def enabled() -> bool:
    """True when anything can trigger a checkpoint-and-continue."""
    return INTERVAL > 0 or AUTO or _requested.is_set()


def _torch():
    import torch

    return torch


# ---------------------------------------------------------------------------
# Hooks called from the optimizer-step wrapper
# ---------------------------------------------------------------------------


def before_step(opt: Any) -> None:
    """Wait for an in-flight snapshot before the state is mutated.

    This is the only place the training thread blocks for the snapshot, and
    only if the copies issued at the previous boundary have not finished yet.
    """
    if _pending_event is None or not _is_first_optimizer(opt):
        return
    _wait_snapshot_copies(where=f"step {_pending_step + 1}")


def after_step(opt: Any, step: int) -> None:
    """Take a checkpoint at this boundary if the interval or a request says so."""
    if MODE not in _VALID_MODES:
        return
    if not _is_first_optimizer(opt):
        return
    if AUTO:
        _check_auto_allowed()
    if AUTO:
        _frequency.observe_step(step)
        due = _frequency.due(step)
    else:
        due = INTERVAL > 0 and step > 0 and step % INTERVAL == 0
    on_demand = _requested.is_set()
    if not due and not on_demand:
        return
    if on_demand:
        _requested.clear()
        try:
            import fluidcr

            if fluidcr.distributed_checkpoint_enabled():
                warn(
                    "on-demand snapshot (SIGUSR2) ignored in distributed mode; "
                    "use FLUIDCR_CHECKPOINT_INTERVAL so every rank saves at the same step"
                )
                if not due:
                    return
        except ImportError:
            pass
    checkpoint(step, reason="interval" if due else "request")


def _check_auto_allowed() -> None:
    """The automatic interval is single-GPU only: every rank must save at one step."""
    global _auto_checked, AUTO
    if _auto_checked:
        return
    _auto_checked = True
    try:
        import fluidcr

        if fluidcr.distributed_checkpoint_enabled():
            warn(
                "FLUIDCR_CHECKPOINT_INTERVAL=auto is ignored in distributed mode; "
                "every rank must checkpoint at the same step, so set a number"
            )
            AUTO = False
            _frequency.AUTO = False
    except ImportError:
        pass


def _is_first_optimizer(opt: Any) -> bool:
    """The step boundary is defined by the first tracked optimizer."""
    from fluidcr.backends import pytorch as _pt

    live = _pt._live_refs(_pt._tracked_optimizers)
    return bool(live) and live[0] is opt


# ---------------------------------------------------------------------------
# The checkpoint itself
# ---------------------------------------------------------------------------


def checkpoint(step: int, reason: str = "request") -> None:
    """Snapshot now and persist in the background (or save inline in sync mode)."""
    global _count
    _warn_if_not_durable()
    with _lock:
        _count += 1
        number = _count
    if MODE == "sync":
        _sync_checkpoint(step, number)
        return

    from fluidcr import status as _status

    # At most one persist in flight: the buffers are about to be overwritten.
    waited = wait_for_persist()
    if waited > 0.005:
        log(f"Two-phase checkpoint #{number}: waited {waited:.3f} s for the previous persist")

    _status.report("snapshot", step, f"two-phase checkpoint #{number} ({reason})")
    t0 = time.perf_counter()
    payload = _snapshot()
    issue = time.perf_counter() - t0
    log(
        f"Two-phase checkpoint #{number} at step {step} ({reason}): "
        f"snapshot of {_buffer_bytes / 1e6:.1f} MB to {SNAPSHOT_DEVICE} issued in {issue:.3f} s"
    )
    from fluidcr import metrics as _metrics

    _metrics.record_snapshot_issue(issue)
    _frequency.begin_checkpoint(step, waited, issue)

    event = _pending_event
    thread = threading.Thread(
        target=_persist, args=(payload, step, number, event), daemon=True, name="fluidcr-persist"
    )
    global _persist_thread
    _persist_thread = thread
    _status.report(
        "persist", step,
        f"writing checkpoint #{number}, {_buffer_bytes / 1e6:.0f} MB, in the background" + _frequency.note_suffix(),
    )
    thread.start()


def _sync_checkpoint(step: int, number: int) -> None:
    """Baseline: serialise the live tensors on the training thread, then continue."""
    from fluidcr import status as _status
    from fluidcr.backends import pytorch as _pt

    _status.report("saving", step, f"synchronous checkpoint #{number}, training paused")
    t0 = time.perf_counter()
    payload = _pt._build_payload()
    size = _write_file(payload, CHECKPOINT_PATH, step, payload["step_counts"])
    elapsed = time.perf_counter() - t0
    log(
        f"Synchronous checkpoint #{number} at step {step}: "
        f"{size / 1e6:.1f} MB written to {CHECKPOINT_PATH} in {elapsed:.3f} s"
    )
    from fluidcr import metrics as _metrics

    _metrics.record_sync(step, size, elapsed)
    _frequency.begin_checkpoint(step, 0.0, elapsed)
    _frequency.finish_checkpoint(step, 0.0)
    _status.report("training", step)


def _snapshot() -> Dict[str, Any]:
    """Copy every tensor of the tracked state into this module's buffers.

    Returns a payload in ``_save_checkpoint``'s format whose tensors are the
    buffers. On CUDA the copies are asynchronous on a side stream and
    ``_pending_event`` marks their completion; on CPU they complete here.
    """
    global _stream, _pending_event, _pending_step, _buffer_bytes
    torch = _torch()
    from fluidcr.backends import pytorch as _pt

    live = _pt._build_payload()
    use_cuda = torch.cuda.is_available() and any(
        t.is_cuda for t in _iter_tensors(live)
    )

    if use_cuda:
        if _stream is None:
            _stream = torch.cuda.Stream()
        # The copies must see the optimizer step that just finished on the
        # main stream, and nothing that happens on it afterwards matters to
        # them: parameters do not change again before the next step.
        _stream.wait_stream(torch.cuda.current_stream())
        ctx = torch.cuda.stream(_stream)
    else:
        ctx = _NullContext()

    seen_bytes = 0
    seen_ptrs = set()
    with ctx:
        payload = _copy_structure(live)
        # Tied weights (GPT-2's embedding and output head) appear twice in
        # the state dictionary but share one buffer; count each buffer once,
        # as torch.save stores it once.
        for t in _iter_tensors(payload):
            if t.data_ptr() in seen_ptrs:
                continue
            seen_ptrs.add(t.data_ptr())
            seen_bytes += t.numel() * t.element_size()
        if use_cuda:
            _pending_event = torch.cuda.Event()
            _pending_event.record(_stream)
        else:
            _pending_event = None
    _buffer_bytes = seen_bytes
    _pending_step = live["step_counts"][0] if live["step_counts"] else 0
    return payload


def _copy_structure(obj: Any) -> Any:
    """Deep-copy *obj*, routing every tensor through ``_copy_tensor``."""
    torch = _torch()
    if isinstance(obj, torch.Tensor):
        return _copy_tensor(obj)
    if isinstance(obj, dict):
        return {k: _copy_structure(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        items = [_copy_structure(v) for v in obj]
        return type(obj)(items) if isinstance(obj, tuple) else items
    return copy.deepcopy(obj)


def _copy_tensor(src: Any) -> Any:
    """Copy *src* into its reusable buffer (allocated on first use)."""
    torch = _torch()
    # state_dict() hands out a fresh tensor object for every parameter on each
    # call, so the object identity is useless as a key; the storage address is
    # stable for the life of the parameter and is what the buffer belongs to.
    key = (src.data_ptr(), tuple(src.shape), str(src.dtype), str(src.device))
    dst = _buffers.get(key)
    if dst is None:
        if SNAPSHOT_DEVICE == "cuda" and src.is_cuda:
            dst = torch.empty_like(src)
        elif src.is_cuda:
            dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
        else:
            dst = torch.empty_like(src)
        _buffers[key] = dst
    dst.copy_(src, non_blocking=src.is_cuda)
    return dst


def _iter_tensors(obj: Any):
    torch = _torch()
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_tensors(v)


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _wait_snapshot_copies(where: str) -> float:
    """Block until the pending snapshot copies are done; returns the wait."""
    global _pending_event
    event = _pending_event
    if event is None:
        return 0.0
    t0 = time.perf_counter()
    event.synchronize()
    waited = time.perf_counter() - t0
    _pending_event = None
    log(f"Snapshot wait at {where}: {waited:.3f} s")
    from fluidcr import metrics as _metrics

    _metrics.record_snapshot_wait(waited)
    _frequency.copy_wait(waited)
    return waited


# ---------------------------------------------------------------------------
# Persist
# ---------------------------------------------------------------------------


def _persist(payload: Dict[str, Any], step: int, number: int, event: Any) -> None:
    from fluidcr import metrics as _metrics
    from fluidcr import status as _status

    t0 = time.perf_counter()
    try:
        if event is not None:
            event.synchronize()
        copied = time.perf_counter()
        size = _write_file(payload, CHECKPOINT_PATH, step, payload.get("step_counts", []))
        done = time.perf_counter()
        log(
            f"Persisted checkpoint #{number} (step {step}, {size / 1e6:.1f} MB) to "
            f"{CHECKPOINT_PATH} in {done - t0:.3f} s "
            f"(copies done after {copied - t0:.3f} s, write {done - copied:.3f} s)"
        )
        _metrics.record_persist(step, size, copied - t0, done - copied, done - t0)
        _frequency.finish_checkpoint(step, done - t0)
    except Exception as exc:  # never take the training thread down from here
        warn(f"persist of checkpoint #{number} (step {step}) failed: {exc}")
    finally:
        # The training thread has moved on since the snapshot; the note it
        # would write next says "training" anyway, so write it from here as
        # soon as the file is on disk. The step is the one the thread has
        # reached, not the one persisted, so a monitor sees the current step.
        try:
            from fluidcr.backends import pytorch as _pt

            live = _pt._live_refs(_pt._tracked_optimizers)
            now_step = getattr(live[0], "_fluidcr_step", step) if live else step
        except Exception:
            now_step = step
        _status.report("training", now_step)


def _write_file(payload: Dict[str, Any], path: str, step: int, step_counts: List[int]) -> int:
    """Write *payload* atomically and durably to *path*; returns the size in bytes."""
    torch = _torch()
    ckpt_dir = os.path.dirname(path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    try:
        dir_fd = os.open(ckpt_dir or ".", os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass
    try:
        from fluidcr.distributed import write_checkpoint_meta

        write_checkpoint_meta(path, step, list(step_counts))
    except Exception as exc:  # pragma: no cover - metadata never fails a save
        warn(f"could not write checkpoint metadata sidecar for {path}: {exc}")
    return os.path.getsize(path)


def wait_for_persist(timeout: Optional[float] = None) -> float:
    """Block until no persist is in flight; returns the seconds waited.

    The migration save calls this before it writes the same file, so the two
    writers never race on ``latest.pt.tmp``.
    """
    thread = _persist_thread
    if thread is None or not thread.is_alive():
        return 0.0
    t0 = time.perf_counter()
    thread.join(timeout)
    return time.perf_counter() - t0


def _warn_if_not_durable() -> None:
    global _warned_no_persistent
    if _warned_no_persistent:
        return
    _warned_no_persistent = True
    if os.environ.get("FLUIDCR_PERSISTENT_CHECKPOINT", "") != "1":
        warn(
            "checkpoint-and-continue writes latest.pt on the volume but "
            "FLUIDCR_PERSISTENT_CHECKPOINT is not 1; unless /checkpoint outlives "
            "the pod, the file protects nothing"
        )


def _finish_at_exit() -> None:
    """Let a persist that is still writing finish before the interpreter goes.

    A checkpoint due at the last step of a run starts its persist moments
    before the training script returns; without this the daemon thread would
    be killed mid-write (the previous file stays intact thanks to the atomic
    rename, but the last checkpoint would be lost). ``os._exit`` paths skip
    this on purpose: the migration save already waits for the persist itself.
    """
    waited = wait_for_persist(timeout=float(os.environ.get("FLUIDCR_PERSIST_EXIT_TIMEOUT", "300")))
    if waited > 0.005:
        log(f"Waited {waited:.3f} s at exit for the last checkpoint to persist.")


atexit.register(_finish_at_exit)


def stats() -> Dict[str, Any]:
    """Counters for tests and the status endpoint."""
    return {
        "checkpoints": _count,
        "buffer_bytes": _buffer_bytes,
        "persist_in_flight": bool(_persist_thread and _persist_thread.is_alive()),
        "mode": MODE,
        "interval": _frequency.interval() if AUTO else INTERVAL,
        "auto": AUTO,
        "snapshot_device": SNAPSHOT_DEVICE,
    }
