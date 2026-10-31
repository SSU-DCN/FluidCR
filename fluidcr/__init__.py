"""
FluidCR -- Heterogeneous GPU Migration Framework.

Importing this package:
    1. Patches ``builtins.enumerate`` to transparently skip DataLoader
       batches after a checkpoint restore (zero code changes required).
    2. Patches ``builtins.iter`` so frameworks using ``iter(dataloader)``
       (e.g. Hugging Face Trainer, SFTTrainer) also skip batches on resume.
    3. Patches Hugging Face Trainer when transformers is imported (progress
       bar resume, gradient_accumulation_steps). Disable with
       FLUIDCR_DISABLE_HF_INTEGRATION=1.
    4. Optionally patches ``builtins.range`` so epoch loops resume transparently
       (see FLUIDCR_DISABLE_EPOCH_RANGE_PATCH).
    5. Registers the SIGUSR1 signal handler.
    6. Installs PEP-451 import hooks for every registered backend
       (PyTorch today, TensorFlow in the future).
    7. Exposes the public API: :func:`global_step`, :func:`resumable`.

Typical training scripts need **no modifications** -- FluidCR is injected via
``sitecustomize.py`` / ``fluidcr-launcher`` and everything works transparently::

    # Unchanged user code:
    for epoch in range(num_epochs):
        for step, batch in enumerate(dataloader):
            ...   # epoch and step resume from checkpoint automatically

    # Hugging Face Trainer/SFTTrainer: progress bar and batch skip auto-resume
    trainer = SFTTrainer(model=..., args=...)
    trainer.train()
"""

import builtins as _builtins
import inspect
import itertools
import os
import signal
import sys
import threading
import time
from typing import Any, Iterable, Iterator, Optional, Tuple

from fluidcr._config import CHECKPOINT_PATH, EXIT_CODE, log, warn
from fluidcr._hook import install_hook
from fluidcr.backends import get_active, get_backends

# Re-import all built-in backends so they auto-register.
# PyTorch backend is optional; FluidCR works without it (e.g. before user installs torch).
try:
    import fluidcr.backends.pytorch  # noqa: F401
except Exception as exc:
    log("PyTorch backend not loaded: %s" % exc, level="DEBUG")
# Transparent HF Trainer integration (patches Trainer when transformers is imported).
try:
    import fluidcr.hf_integration  # noqa: F401
except Exception as exc:
    log("HF integration not loaded: %s" % exc, level="DEBUG")

# ---------------------------------------------------------------------------
# Transparent enumerate() patch
# ---------------------------------------------------------------------------

_original_enumerate = _builtins.enumerate


def _make_enumerate_proxy():
    """Create a class-like proxy for ``enumerate`` that stays compatible with
    torch._dynamo while still injecting FluidCR's DataLoader skip behavior.
    """
    original = _original_enumerate

    class _EnumerateMeta(type):
        def __call__(self, iterable, start=0):  # type: ignore[override]
            try:
                from fluidcr.backends import pytorch as _pt  # type: ignore[attr-defined]
            except ImportError:
                return original(iterable, start)
            skip = _pt._dataloader_skip
            if skip >= 0:
                # Detect DataLoader by type without importing torch (avoids circular
                # import when enumerate is used during stdlib/torch bootstrap).
                cls = type(iterable)
                is_dataloader = (
                    cls.__module__ == "torch.utils.data.dataloader"
                    and cls.__name__ == "DataLoader"
                )
                if is_dataloader:
                    # Auto-infer steps_per_epoch for epoch-mode (option 3)
                    if _pt._steps_per_epoch is None and hasattr(iterable, "__len__"):
                        try:
                            _pt._steps_per_epoch = len(iterable)
                        except (TypeError, NotImplementedError):
                            pass
                    if skip > 0:
                        _pt._dataloader_skip = 0
                        log("Resuming dataloader -- skipping %d batches." % skip)
                        return original(
                            itertools.islice(iterable, skip, None),
                            start=start + skip,
                        )

            return original(iterable, start)

    # Create a dummy class object whose metaclass controls the call behavior.
    EnumerateProxy = _EnumerateMeta("enumerate", (), {})
    return EnumerateProxy


def _should_patch_enumerate() -> bool:
    """Return True if we should patch ``builtins.enumerate``.

    You can force-disable the patch by setting
    ``FLUIDCR_DISABLE_ENUMERATE_PATCH=1`` in the environment.
    """
    disable_env = os.environ.get("FLUIDCR_DISABLE_ENUMERATE_PATCH", "").strip().lower()
    if disable_env in {"1", "true", "yes"}:
        log(
            "FLUIDCR_DISABLE_ENUMERATE_PATCH set; leaving enumerate() unmodified. "
            "Use fluidcr.resumable(dataloader) for checkpoint-aware iteration.",
            level="INFO",
        )
        return False

    return True


# ---------------------------------------------------------------------------
# Transparent iter() patch (Hugging Face Trainer / SFTTrainer compatibility)
# ---------------------------------------------------------------------------
# The Trainer uses iter(train_dataloader) and next(), not enumerate().
# Without this patch, batches would restart from 0 on resume.

_original_iter = _builtins.iter


def _iter_proxy(obj, *args, **kwargs):
    """Proxy for iter() that skips DataLoader batches after checkpoint restore."""
    if args or kwargs:
        return _original_iter(obj, *args, **kwargs)
    # Detect DataLoader by type without importing torch (avoids circular import
    # when iter is used during stdlib/torch bootstrap, e.g. inspect.getsourcelines).
    cls = type(obj)
    is_dataloader = (
        (cls.__module__ == "torch.utils.data.dataloader" and cls.__name__ == "DataLoader")
        or ("accelerate" in cls.__module__ and "DataLoader" in cls.__name__)
    )
    if is_dataloader:
        try:
            from fluidcr.backends import pytorch as _pt
            # Capture steps_per_epoch on first DataLoader for epoch-mode checkpoint (Trainer)
            if _pt._steps_per_epoch is None and hasattr(obj, "__len__"):
                try:
                    _pt._steps_per_epoch = len(obj)
                except (TypeError, NotImplementedError):
                    pass
            if _pt._dataloader_skip > 0:
                skip = _pt._dataloader_skip
                _pt._dataloader_skip = 0
                log("Resuming dataloader (iter) -- skipping %d batches." % skip)
                return itertools.islice(obj, skip, None)
        except ImportError:
            pass
    return _original_iter(obj)


def _should_patch_iter() -> bool:
    """Return True if we should patch ``builtins.iter`` for DataLoader skip."""
    disable_env = os.environ.get("FLUIDCR_DISABLE_ITER_PATCH", "").strip().lower()
    if disable_env in {"1", "true", "yes"}:
        return False
    return True


def _should_patch_range() -> bool:
    """Return True if we should patch ``builtins.range`` for transparent epoch resume.

    Disable with ``FLUIDCR_DISABLE_EPOCH_RANGE_PATCH=1``.
    Uses AST to find training loops; only patches range() at those sites.
    Set FLUIDCR_EPOCH_RANGE_USE_AST=0 for legacy first-matching-call behavior.
    """
    disable_env = os.environ.get("FLUIDCR_DISABLE_EPOCH_RANGE_PATCH", "").strip().lower()
    if disable_env in {"1", "true", "yes"}:
        log(
            "FLUIDCR_DISABLE_EPOCH_RANGE_PATCH set; leaving range() unmodified.",
            level="INFO",
        )
        return False
    return True


_original_range = _builtins.range

# Fallback to "first matching call" when AST cannot determine (e.g. exec, -c).
_USE_AST_FOR_RANGE_PATCH = os.environ.get("FLUIDCR_EPOCH_RANGE_USE_AST", "1").strip().lower() in ("1", "true", "yes")


def _range_proxy(*args, **kwargs):
    """Proxy for range() that transparently resumes epoch loops.

    Uses AST to find training loops (for X in range(...): ... for Y, Z in enumerate(...)).
    Only patches range() calls at detected training-loop sites.
    Set FLUIDCR_EPOCH_RANGE_USE_AST=0 for legacy first-matching-call behavior (e.g. exec/-c).
    """
    if len(args) != 1 or len(kwargs) != 0:
        return _original_range(*args, **kwargs)
    stop = args[0]
    try:
        stop_int = int(stop)
    except (TypeError, ValueError):
        return _original_range(*args, **kwargs)

    try:
        from fluidcr.backends import pytorch as _pt
    except ImportError:
        return _original_range(*args, **kwargs)

    use_ast = _USE_AST_FOR_RANGE_PATCH
    should_patch = False

    if use_ast:
        try:
            frame = inspect.currentframe()
            if frame is not None and frame.f_back is not None:
                caller = frame.f_back
                filename = caller.f_code.co_filename
                lineno = caller.f_lineno
                from fluidcr._ast_scan import is_training_loop_site

                should_patch = is_training_loop_site(filename, lineno)
        except Exception:
            pass
    else:
        # Legacy: consider all range(stop) for patch (first matching wins in _maybe_patch_range)
        should_patch = True

    if not should_patch:
        return _original_range(*args, **kwargs)

    patched = _pt._maybe_patch_range(stop_int)
    if patched is not None:
        return patched
    return _original_range(*args, **kwargs)


if _should_patch_enumerate():
    _builtins.enumerate = _make_enumerate_proxy()  # type: ignore[assignment]

if _should_patch_iter():
    _builtins.iter = _iter_proxy  # type: ignore[assignment]

if _should_patch_range():
    _builtins.range = _range_proxy  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def set_gradient_accumulation_steps(n: int) -> None:
    """Set batches per optimizer step for Hugging Face Trainer.

    FluidCR counts optimizer steps; the Trainer consumes
    gradient_accumulation_steps batches per step. Call before trainer.train()::

        fluidcr.set_gradient_accumulation_steps(training_args.gradient_accumulation_steps)
        trainer.train()
    """
    try:
        from fluidcr.backends import pytorch as _pt
        _pt.set_gradient_accumulation_steps(n)
    except ImportError:
        pass


def set_steps_per_epoch(n: int) -> None:
    """Enable epoch-mode checkpointing for transparent epoch-loop resume.

    When set, checkpoints store (epoch, step_in_epoch). On resume,
    ``start_epoch()`` returns the saved epoch and ``enumerate(DataLoader)``
    skips only batches within the current epoch.

    Call before the epoch loop::

        fluidcr.set_steps_per_epoch(len(dataloader))
        for epoch in range(fluidcr.start_epoch(), num_epochs):
            for step, batch in enumerate(dataloader):
                ...
    """
    try:
        from fluidcr.backends import pytorch as _pt
        _pt.set_steps_per_epoch(n)
    except ImportError:
        pass


def find_training_loop_sites(source_or_path):
    """Find range() call sites that are training loops (epoch + enumerate pattern).

    Parses Python source and returns a list of :class:`TrainingLoopSite` with
    lineno, col_offset, loop_var for each detected ``for X in range(...): ...
    for Y, Z in enumerate(...)`` pattern.

    Useful for debugging or tooling. Import the full API::

        from fluidcr._ast_scan import find_training_loop_sites, TrainingLoopSite
    """
    from fluidcr._ast_scan import find_training_loop_sites as _find

    return _find(source_or_path)


def start_epoch() -> int:
    """Return the epoch index to start (or resume) from.

    On a fresh run returns 0. After checkpoint restore returns the saved
    epoch so the epoch loop can resume transparently.
    """
    try:
        from fluidcr.backends import pytorch as _pt
        return _pt.start_epoch()
    except ImportError:
        return 0


def global_step(optimizer: Any = None) -> int:
    """Return the current global training step.

    Parameters
    ----------
    optimizer : optional
        If omitted, returns the step count of the **first** tracked
        optimizer (covers the single-optimizer common case).

    Returns
    -------
    int
        Number of ``optimizer.step()`` calls completed so far.
        Returns ``0`` on a fresh run (no checkpoint).
    """
    backend = get_active()
    if backend is None:
        return 0
    return backend.global_step(optimizer)


def resumable(
    dataloader: Iterable,
    optimizer: Any = None,
) -> Iterator[Tuple[int, Any]]:
    """Wrap a dataloader so iteration resumes from the last checkpoint.

    .. note::

        Since v0.2.0 FluidCR patches ``enumerate()`` transparently, so this
        helper is no longer required for the common case.  It is kept for
        backward compatibility and for advanced use cases (e.g. multiple
        dataloaders or custom skip logic).

    Drop-in replacement for ``enumerate(dataloader)``::

        # Before
        for step, batch in enumerate(dataloader):
            ...

        # After (checkpoint-aware)
        for step, batch in fluidcr.resumable(dataloader):
            ...

    On a fresh run this is identical to ``enumerate(dataloader)``.
    After a checkpoint restore it skips already-processed batches
    and yields ``(step, batch)`` tuples starting from the saved step.

    Parameters
    ----------
    dataloader : Iterable
        Any iterable (typically a ``torch.utils.data.DataLoader``).
    optimizer : optional
        Passed to :func:`global_step` to look up the step count.
        Omit for the common single-optimizer case.
    """
    start = global_step(optimizer)
    if start > 0:
        log("Resuming dataloader from step %d (skipping %d batches)." % (start, start))
    # islice is O(n) for the skipped items but avoids GPU work.
    it = itertools.islice(dataloader, start, None)
    yield from _original_enumerate(it, start=start)


# ---------------------------------------------------------------------------
# SIGUSR1 signal handler
# ---------------------------------------------------------------------------


def _release_gpu_best_effort(backend: Any) -> None:
    try:
        backend.release_gpu()
    except Exception:
        pass


# Hard upper bound on how long the SIGUSR1 handler is allowed to run before we
# forcibly terminate the process.  Anything stuck inside HAMi's libvgpu.so
# (CUDA copies during ``save_checkpoint`` or ``release_gpu``, DataLoader
# worker cleanup in ``sys.exit``, etc.) is bypassed by this watchdog so the
# Launcher always observes the checkpoint exit code.
_SIGUSR1_WATCHDOG_TIMEOUT: int = int(
    os.environ.get("FLUIDCR_CHECKPOINT_WATCHDOG_TIMEOUT", "60")
)


# The currently-armed watchdog's cancel switch. A survivor (partial migration)
# that safely rendezvouses at the step boundary and then parks indefinitely must
# cancel the watchdog via ``cancel_checkpoint_watchdog`` so the 60s force-exit does
# not kill it. A target/full-checkpoint rank leaves it armed -- it guards the
# save/release/exit from hanging inside HAMi.
_active_watchdog_cancel: Optional[threading.Event] = None


def _start_watchdog_thread() -> None:
    """Spawn a daemon thread that forcibly exits after the watchdog timeout.

    Why thread-based and not ``signal.alarm`` (SIGALRM):
      Python signal handlers only run between bytecode instructions in the
      MAIN thread.  If the main thread is stuck inside a C extension
      (e.g. a hung CUDA copy after a corrupted NCCL communicator), the
      kernel delivers SIGALRM but Python's handler never runs because no
      bytecode boundary is reached.  ``os._exit`` is therefore never called
      and the process hangs forever.

      A daemon thread waiting on an Event releases the GIL while it waits;
      CUDA C calls also release the GIL while waiting on streams, so the
      watchdog thread CAN reacquire the GIL when its timer expires and call
      ``os._exit`` directly -- bypassing Python's signal-handler machinery
      entirely.

    The wait is cancellable: a survivor cancels it once it has rendezvoused
    (see ``cancel_checkpoint_watchdog``), because a survivor parks for an
    unbounded time by design and must not be force-exited.
    """
    global _active_watchdog_cancel
    cancel = threading.Event()
    _active_watchdog_cancel = cancel

    def _watchdog() -> None:
        if cancel.wait(_SIGUSR1_WATCHDOG_TIMEOUT):
            return  # cancelled: this rank rendezvoused and is parking as a survivor
        warn(
            f"Checkpoint watchdog fired after {_SIGUSR1_WATCHDOG_TIMEOUT}s -- "
            "forcing exit."
        )
        # Kill only; the graceful DataLoader shutdown may be what is hung.
        try:
            _terminate_children(timeout=2.0, graceful=False)
        except Exception:
            pass
        os._exit(EXIT_CODE)

    threading.Thread(target=_watchdog, daemon=True).start()


def cancel_checkpoint_watchdog() -> None:
    """Cancel the armed SIGUSR1 watchdog, if any.

    Called by a rank that has safely rendezvoused at the coordinated step
    boundary and will NOT exit -- a partial-migration survivor (which parks and
    keeps its VRAM) or a no-op round (empty target set). Without this, the
    fire-and-forget watchdog would force-exit the rank ~60s after the signal,
    killing a survivor that is supposed to stay resident.
    """
    cancel = _active_watchdog_cancel
    if cancel is not None:
        cancel.set()


# ---------------------------------------------------------------------------
# Coordinated (distributed) checkpoint
# ---------------------------------------------------------------------------
#
# Why a flag and not a barrier in the signal handler:
#
#   NCCL is a lockstep protocol -- every rank must issue the *same* sequence of
#   collectives in the *same* order.  A SIGUSR1 handler runs asynchronously: the
#   kernel delivers the signal and Python runs the handler at an arbitrary
#   bytecode boundary, at a *different* point in the training loop on each rank.
#   If the handler calls ``dist.barrier()`` directly, that barrier gets matched
#   on the wire against whatever collective the *other* rank happens to be in --
#   typically an in-flight DDP gradient all-reduce -- producing
#   ``message truncated: receiving N bytes instead of M`` and a corrupted
#   communicator.  (This was the Phase-1 bug; see
#   examples/ray/with-fluidcr/README.md.)
#
#   The fix is *cooperative* checkpointing: the handler only records the request
#   (sets ``_checkpoint_requested``).  The per-optimizer ``step()`` hook -- a
#   point every rank reaches in lockstep, where the backward all-reduce is
#   already complete and no training collective is in flight -- all-reduces the
#   flag (``MAX``) every step.  If ANY rank asked to checkpoint, EVERY rank
#   agrees at the same step boundary and saves together.  See
#   ``fluidcr.backends.pytorch._maybe_coordinated_checkpoint``.

_checkpoint_requested = threading.Event()


def request_checkpoint() -> None:
    """Record that a coordinated checkpoint was requested (called from SIGUSR1)."""
    _checkpoint_requested.set()


def checkpoint_requested() -> bool:
    """True if SIGUSR1 has asked this rank to checkpoint at the next step boundary."""
    return _checkpoint_requested.is_set()


def clear_migration_flags() -> None:
    """Reset the coordination trigger after a coordinated action completes.

    Called by a survivor after it rebuilds so the trigger does not immediately
    re-fire on the next optimizer step.
    """
    _checkpoint_requested.clear()


def distributed_checkpoint_enabled() -> bool:
    """True when ``FLUIDCR_DISTRIBUTED`` opts into coordinated checkpointing."""
    return os.environ.get("FLUIDCR_DISTRIBUTED", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


# ---------------------------------------------------------------------------
# Child-process teardown before ``os._exit``
# ---------------------------------------------------------------------------
#
# ``os._exit`` skips interpreter shutdown, so the ``atexit`` handler that
# normally stops PyTorch's DataLoader workers never runs.  Those workers are
# daemonic processes forked *after* CUDA initialisation, so each one keeps a
# copy of the parent's NVIDIA device mappings.  When the Worker exits they are
# reparented to the Launcher, and the container the system layer is then asked
# to snapshot is not the plain CPU container the architecture assumes: CRIU
# walks the orphan's maps, finds the driver range, and fails the whole dump
#
#     Error (criu/proc_parse.c:116): handle_device_vma plugin failed
#     Error (criu/cr-dump.c:2128): Dumping FAILED.
#
# measured on 2026-09-21 with ``--num-workers 4`` and reproduced three times.
# The same workload with ``--num-workers 0`` dumps in one attempt, which is
# what isolates the children as the cause.
#
# Terminating them here is therefore not a tidy-up: it is what makes the
# design's founding assumption -- kill the Worker and the graphics context
# goes with it -- hold for any input pipeline that has workers of its own.
# It is also cheap, because the checkpoint is already on disk by this point,
# so nothing of value can be lost by killing a child that only reads data.

_CHILD_TERM_TIMEOUT: float = float(
    os.environ.get("FLUIDCR_CHILD_TERM_TIMEOUT", "10")
)


def _child_pids() -> "list[int]":
    """Return the live child process identifiers of this process.

    Read from ``/proc`` rather than from ``multiprocessing`` so that children
    the multiprocessing module does not track are found too: its own resource
    tracker, and anything the training script started with ``subprocess``.
    Both can hold device mappings if they were created after CUDA came up.
    """
    me = os.getpid()
    pids = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return pids
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as fh:
                fields = fh.read().rsplit(b")", 1)[1].split()
            # After the comm field: state, ppid, ...
            if int(fields[1]) == me:
                pids.append(int(entry))
        except (OSError, IndexError, ValueError):
            continue
    return pids


def _reap() -> None:
    """Reap whatever has already exited, so no zombie enters the snapshot."""
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0] == 0:
                return
        except ChildProcessError:
            return
        except OSError:
            return


def _terminate_children(timeout: float = None, graceful: bool = True) -> None:
    """Stop every child process before the Worker calls ``os._exit``.

    ``graceful`` first asks PyTorch to shut its DataLoader iterators down
    through its own API, which also releases the shared-memory segments the
    workers allocated; the process scan then catches anything that ignored it
    or was never tracked.  The watchdog path passes ``graceful=False``,
    because it only runs when something is already hung and must not risk
    blocking on the very cleanup it exists to bypass.
    """
    if timeout is None:
        timeout = _CHILD_TERM_TIMEOUT

    if graceful:
        try:
            _shutdown_dataloader_iterators()
        except Exception as exc:  # never let cleanup block the checkpoint exit
            warn(f"DataLoader shutdown raised {exc!r}; killing children instead.")

    pids = _child_pids()
    if not pids:
        _reap()
        return

    log(f"Terminating {len(pids)} child process(es) before exit: {pids}")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.time() + timeout
    while time.time() < deadline:
        _reap()
        pids = _child_pids()
        if not pids:
            return
        time.sleep(0.05)

    warn(f"Child process(es) {pids} ignored SIGTERM; sending SIGKILL.")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    deadline = time.time() + 2.0
    while time.time() < deadline:
        _reap()
        if not _child_pids():
            return
        time.sleep(0.05)
    warn(f"Child process(es) {_child_pids()} survived SIGKILL.")


def _shutdown_dataloader_iterators() -> None:
    """Ask every live PyTorch DataLoader iterator to stop its workers.

    ``_MultiProcessingDataLoaderIter._shutdown_workers`` is the same call
    PyTorch's own ``__del__`` makes; running it explicitly releases the
    prefetch queues, the pin-memory thread and the ``/dev/shm`` segments that
    a bare ``SIGKILL`` would strand.  Torch may not be imported at all (the
    payload supports other backends), in which case there is nothing to do.
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        from torch.utils.data.dataloader import _BaseDataLoaderIter
    except Exception:
        return
    import gc

    for obj in gc.get_objects():
        try:
            if not isinstance(obj, _BaseDataLoaderIter):
                continue
        except Exception:
            continue
        shutdown = getattr(obj, "_shutdown_workers", None)
        if shutdown is None:
            continue
        try:
            shutdown()
        except Exception:
            pass


def perform_checkpoint_and_exit(backend: Any = None) -> None:
    """Save the checkpoint, best-effort release the GPU, then ``os._exit``.

    Only safe to call when CUDA/NCCL state is healthy: either single-GPU, or --
    in distributed mode -- *after* all ranks have rendezvoused at a step
    boundary (see ``_maybe_coordinated_checkpoint``).  Never call this from the
    async signal handler in distributed mode.
    """
    if backend is None:
        backend = get_active()
    if backend is None:
        os._exit(EXIT_CODE)

    from fluidcr import status as _status

    step = _current_step()
    log("Saving checkpoint...")
    _status.report("saving", step, "writing the migration checkpoint")
    try:
        backend.save_checkpoint(CHECKPOINT_PATH)
        log("Checkpoint saved.")
    except Exception as exc:
        warn(f"Error saving checkpoint: {exc}")

    # Best-effort GPU release in a background thread with a timeout.  The
    # checkpoint is already on disk; cleanup is best-effort only.
    log("Releasing GPU resources...")
    _status.report("releasing", step, "checkpoint written, tearing the GPU context down")
    _GPU_RELEASE_TIMEOUT = 30
    t = threading.Thread(target=_release_gpu_best_effort, args=(backend,), daemon=True)
    t.start()
    t.join(timeout=_GPU_RELEASE_TIMEOUT)
    if t.is_alive():
        warn("GPU release timed out; proceeding with exit.")

    # The checkpoint is on disk and the graphics context is released; what is
    # left is the DataLoader's own worker processes, which ``os._exit`` would
    # otherwise orphan into the container the system layer snapshots.
    _terminate_children()

    log("Exiting for migration.")
    _status.report("exiting", step, "exiting with the checkpoint exit code")

    # ``os._exit`` skips atexit hooks (which can deadlock inside a virtual-GPU
    # interceptor when shutting down DataLoader workers or freeing the CUDA
    # caching allocator).  The Launcher only needs the exit code.
    os._exit(EXIT_CODE)


def _current_step() -> Optional[int]:
    """The step count of the first tracked optimizer, or None without one."""
    try:
        backend = get_active()
        if backend is None:
            return None
        return int(backend.global_step())
    except Exception:
        return None


def _sigusr1_handler(signum: int, frame: Any) -> None:
    """Checkpoint on SIGUSR1.

    Single-GPU: save and exit immediately.
    Distributed (``FLUIDCR_DISTRIBUTED=1``): record the request only and return.
    Touching NCCL/CUDA from this async handler would corrupt the communicator
    (see the module note above); the optimizer-step hook performs the actual
    coordinated save once every rank has agreed.
    """
    # Thread-based watchdog: GUARANTEED to fire even if the main thread is
    # stuck in a hung CUDA C call (which the SIGALRM approach cannot escape).
    # It also bounds the distributed path: if a peer has already died, the
    # next collective hangs, and this watchdog still forces the exit code.
    _start_watchdog_thread()

    from fluidcr import status as _status

    backend = get_active()
    if backend is None:
        log("SIGUSR1 received but no ML framework imported -- nothing to save.")
        _status.report("exiting", None, "migration signal with no framework loaded")
        os._exit(EXIT_CODE)

    if distributed_checkpoint_enabled():
        log(
            "SIGUSR1 received. Distributed mode: deferring to the next "
            "optimizer-step boundary for a coordinated checkpoint."
        )
        _status.report("requested", _current_step(), "waiting for the step boundary")
        request_checkpoint()
        return

    log("SIGUSR1 received.")
    _status.report("requested", _current_step(), "migration signal received")
    perform_checkpoint_and_exit(backend)


if hasattr(signal, "SIGUSR1"):
    signal.signal(signal.SIGUSR1, _sigusr1_handler)


# ---------------------------------------------------------------------------
# SIGUSR2: checkpoint and keep training
# ---------------------------------------------------------------------------
#
# The other checkpoint. SIGUSR1 saves and ends the Worker because a migration
# needs the GPU free; SIGUSR2 only records a request, and the optimizer-step
# hook takes a two-phase snapshot at the next boundary and persists it in the
# background while training continues (see ``fluidcr.twophase``). Nothing is
# touched from the handler itself: CUDA work from an asynchronous signal
# handler would land at an arbitrary point of the iteration.


def _checkpoint_continue_handler(signum: int, frame: Any) -> None:
    from fluidcr import twophase

    log("SIGUSR2 received: checkpoint at the next optimizer step, training continues.")
    twophase.request_snapshot()


if hasattr(signal, "SIGUSR2"):
    signal.signal(signal.SIGUSR2, _checkpoint_continue_handler)


# ---------------------------------------------------------------------------
# Install import hooks for all registered backends
# ---------------------------------------------------------------------------

for _backend in get_backends():
    install_hook(_backend.target_module, _backend.apply_patches)
