"""
fluidcr.deepspeed_integration -- DeepSpeed engines.

A DeepSpeed engine owns the training state FluidCR otherwise collects from the
tracked modules and optimizers. With ZeRO the fp32 master weights and the
optimizer state are partitioned over the data-parallel ranks as flat buffers;
the loss scaler and the LR scheduler live in the engine; and the basic
optimizer is stepped from inside ``engine.step()``, after gradient
accumulation, and not at all on an fp16 overflow. The generic payload would
hold the low-precision module weights and a partition of optimizer state that
fits no freshly built optimizer, and a save from the basic optimizer's step
would land between the update and ZeRO's all-gather of the new weights.

In a process that built an engine through ``deepspeed.initialize``:

- The step boundary is ``engine.step()`` returning with ``global_steps``
  advanced: an optimizer boundary, gradients reduced and zeroed, no collective
  in flight.
- With more than one rank, the ranks agree on a checkpoint there with one
  all-reduce (every ``FLUIDCR_DEEPSPEED_POLL_STEPS`` boundaries), so all of
  them enter the save's collectives at the same step. SIGUSR1 only records the
  request.
- With one rank, SIGUSR1 saves at once, or as soon as an ``engine.step()`` in
  progress returns (see fluidcr._safepoint). The data position saved is that of
  the last optimizer boundary: micro-batches of an unfinished
  gradient-accumulation window are done again after the restore.
- The save is ``engine.save_checkpoint`` (each rank writes its own ZeRO
  partition) into ``<checkpoint dir>/deepspeed/fluidcr-step<N>/``, next to a
  per-rank FluidCR file with the RNG states and the DataLoader position. Rank 0
  then points ``fluidcr-latest`` at that tag, after every rank is done, so a
  save cut short leaves the previous checkpoint the one that is loaded.
- The load is ``engine.load_checkpoint`` as soon as ``deepspeed.initialize``
  has built the engine, before the training loop.

The checkpoint directory must be shared by all ranks of the job
(``FLUIDCR_DEEPSPEED_DIR``; by default ``deepspeed/`` next to
``FLUIDCR_CHECKPOINT_PATH``, which is shared by the ranks of one Launcher).
Not covered: PipelineEngine (``train_batch`` steps the optimizer without
``engine.step()``) and a changed world size on restore.
"""

import functools
import os
import shutil
import threading
import weakref
from typing import Any, List, Optional, Tuple

from fluidcr import _safepoint
from fluidcr._config import log, release_checkpoint_handover, warn
from fluidcr.backends import AbstractBackend, register

# Pointer file naming the tag of the last complete checkpoint.
LATEST_FILE = "fluidcr-latest"
TAG_PREFIX = "fluidcr-step"

# Boundaries between two checks of the checkpoint request. Each check with more
# than one rank is a 4-byte all-reduce and a device sync; every rank must use
# the same value, which a shared environment guarantees.
POLL_STEPS: int = max(1, int(os.environ.get("FLUIDCR_DEEPSPEED_POLL_STEPS", "1") or 1))

# Watchdog for the save itself, armed when it starts. A sharded model written
# to a network volume takes longer than the generic 60 s.
SAVE_TIMEOUT: int = int(os.environ.get("FLUIDCR_DEEPSPEED_SAVE_TIMEOUT", "900") or 900)

_engines: List[weakref.ref] = []
_construction = threading.local()
_patched = False
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# State queries
# ---------------------------------------------------------------------------


def constructing_engine() -> bool:
    """True while a DeepSpeed engine is being built on this thread.

    Optimizers created then belong to the engine (basic optimizer, ZeRO's
    wrappers); the PyTorch backend leaves them alone.
    """
    return getattr(_construction, "depth", 0) > 0


def _live_engines() -> List[Tuple[int, Any]]:
    """``(index, engine)`` for every adopted engine still alive, in adoption order."""
    found = []
    for idx, ref in enumerate(_engines):
        engine = ref()
        if engine is not None:
            found.append((idx, engine))
    return found


def owns_checkpoint() -> bool:
    """True when this process trains with a DeepSpeed engine FluidCR adopted."""
    return bool(_live_engines())


def checkpoint_dir() -> str:
    """Directory holding the DeepSpeed checkpoints of this job (shared by its ranks)."""
    explicit = os.environ.get("FLUIDCR_DEEPSPEED_DIR", "")
    if explicit:
        return explicit
    from fluidcr._config import CHECKPOINT_PATH

    base = os.environ.get("FLUIDCR_CHECKPOINT_PATH", "") or CHECKPOINT_PATH
    return os.path.join(os.path.dirname(base), "deepspeed")


def _engine_dir(idx: int) -> str:
    root = checkpoint_dir()
    return root if idx == 0 else os.path.join(root, f"engine{idx}")


def _dist() -> Optional[Any]:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist
    except Exception:
        pass
    return None


def _rank() -> int:
    dist = _dist()
    if dist is not None:
        return dist.get_rank()
    try:
        return int(os.environ.get("RANK", "0") or 0)
    except ValueError:
        return 0


def _world_size() -> int:
    dist = _dist()
    return dist.get_world_size() if dist is not None else 1


def _accumulation_steps(engine: Any) -> int:
    gas = getattr(engine, "gradient_accumulation_steps", 1)
    try:
        return max(1, int(gas() if callable(gas) else gas))
    except Exception:
        return 1


def single_rank() -> bool:
    """True when the engines of this process have no peer rank."""
    return _world_size() <= 1


def _barrier() -> None:
    dist = _dist()
    if dist is not None and dist.get_world_size() > 1:
        dist.barrier()


def _read_latest(root: str) -> Optional[str]:
    try:
        with open(os.path.join(root, LATEST_FILE)) as fh:
            tag = fh.read().strip()
    except OSError:
        return None
    return tag or None


def _write_latest(root: str, tag: str) -> None:
    from fluidcr.distributed import _atomic_write

    _atomic_write(os.path.join(root, LATEST_FILE), tag, ".latest-")


def _side_path(root: str, tag: str, rank: int) -> str:
    return os.path.join(root, tag, f"fluidcr-rank{rank}.pt")


def meta_checkpoint_path(root: str, rank: int) -> str:
    """Path whose ``.meta.json`` sidecar reports *rank*'s saved step to ``fluidcr-ctrl status``."""
    return os.path.join(root, f"rank{rank}", "latest.pt")


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def _prune(root: str, keep: str) -> None:
    """Remove the tags of earlier rounds; *keep* is the one ``fluidcr-latest`` names."""
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        if name.startswith(TAG_PREFIX) and name != keep:
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)


def _save_engine(engine: Any, idx: int) -> None:
    """Write one engine's checkpoint. Every rank calls this at the same step."""
    import torch

    from fluidcr.backends import pytorch as _pt
    from fluidcr.distributed import write_checkpoint_meta

    root = _engine_dir(idx)
    rank = _rank()
    world = _world_size()
    global_steps = int(engine.global_steps)
    # Batches consumed up to the last optimizer boundary: a save between two
    # boundaries (one rank, see checkpoint_now) does not keep the gradients
    # accumulated since, so those micro-batches are done again.
    micro_steps = int(engine.micro_steps)
    micro_steps -= micro_steps % _accumulation_steps(engine)
    tag = f"{TAG_PREFIX}{global_steps}"
    os.makedirs(os.path.join(root, tag), exist_ok=True)

    # This rank's own state, before the engine's save: its final barrier then
    # also orders these files before the pointer below.
    side = {
        "global_steps": global_steps,
        "micro_steps": micro_steps,
        "rank": rank,
        "world_size": world,
        "rng_states": _pt._collect_rng_states(),
    }
    if idx == 0:
        side.update(_pt.resume_position_fields(micro_steps))
    path = _side_path(root, tag, rank)
    torch.save(side, path + ".tmp")
    os.replace(path + ".tmp", path)

    engine.save_checkpoint(root, tag=tag, save_latest=False)
    checkpoint_engine = getattr(engine, "checkpoint_engine", None)
    if checkpoint_engine is not None and checkpoint_engine.is_decoupled():
        # A decoupled engine writes in the background and commits at the next
        # step boundary, which this process never reaches.
        engine._commit_decoupled_checkpoint()

    write_checkpoint_meta(meta_checkpoint_path(root, rank), global_steps, [global_steps], rank=rank, world_size=world)
    if rank == 0:
        _write_latest(root, tag)
    # Nothing a rank still needs is written after this barrier, so a launcher
    # that kills the remaining ranks once the first one exits loses nothing.
    _barrier()
    if rank == 0:
        _prune(root, keep=tag)
    log(f"DeepSpeed rank {rank} saved global step {global_steps} to {os.path.join(root, tag)}")


def save_all() -> None:
    for idx, engine in _live_engines():
        _save_engine(engine, idx)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def _resume(engine: Any, idx: int) -> None:
    """Load the last complete checkpoint into a freshly built engine, if there is one."""
    import torch

    from fluidcr.backends import pytorch as _pt

    root = _engine_dir(idx)
    tag = _read_latest(root)
    if tag is None:
        log(f"DeepSpeed engine {idx}: no checkpoint under {root}; starting fresh.")
        return
    rank = _rank()
    side = None
    try:
        side = torch.load(_side_path(root, tag, rank), map_location="cpu", weights_only=False)
    except FileNotFoundError:
        warn(f"DeepSpeed checkpoint {root}/{tag} has no FluidCR state for rank {rank}; "
             "was it saved with another world size?")
    except Exception as exc:
        warn(f"could not read FluidCR state for rank {rank} in {root}/{tag}: {exc}")

    load_path, _client_state = engine.load_checkpoint(root, tag=tag)
    if load_path is None:
        warn(f"DeepSpeed could not load {root}/{tag}; starting fresh.")
        return

    if side is not None:
        engine.micro_steps = int(side.get("micro_steps", engine.micro_steps))
        if idx == 0:
            _pt.apply_resume_position(side, engine.micro_steps)
            rng = side.get("rng_states")
            if rng:
                try:
                    _pt._restore_rng_states(rng)
                except Exception as exc:
                    warn(f"RNG state restore failed: {exc}")
    log(f"DeepSpeed rank {rank} resuming from global step {int(engine.global_steps)} ({root}/{tag})")


def _adopt(engine: Any) -> None:
    """Track an engine returned by ``deepspeed.initialize`` and resume it."""
    if engine is None or not hasattr(engine, "save_checkpoint"):
        return
    if type(engine).__name__ == "PipelineEngine":
        warn("DeepSpeed PipelineEngine is not supported by FluidCR yet; "
             "it is left to the generic PyTorch hooks.")
        return
    with _lock:
        if any(e is engine for _, e in _live_engines()):
            return
        idx = len(_engines)
        _engines.append(weakref.ref(engine))
    # The generic handover is never read in a DeepSpeed process; whatever the
    # Launcher handed down would otherwise stay pinned for the whole run.
    release_checkpoint_handover()
    _resume(engine, idx)


# ---------------------------------------------------------------------------
# Step boundary
# ---------------------------------------------------------------------------


def _coordinate(engine: Any, requested: bool) -> bool:
    """True on every rank iff any rank asked for a checkpoint."""
    if _world_size() <= 1:
        return requested
    from fluidcr.backends.pytorch import _coordinate_checkpoint_request

    return _coordinate_checkpoint_request(engine.device, requested)


def _at_step_boundary(engine: Any) -> None:
    import fluidcr

    if POLL_STEPS > 1 and int(engine.global_steps) % POLL_STEPS:
        return
    try:
        pending = _coordinate(engine, fluidcr.checkpoint_requested())
    except Exception as exc:
        warn(f"DeepSpeed checkpoint coordination failed: {exc}")
        return
    if not pending:
        return
    log(f"DeepSpeed checkpoint at global step {int(engine.global_steps)} "
        f"(rank {_rank()} of {_world_size()}).")
    if _world_size() > 1:
        # The launcher process above this rank (torchrun, deepspeed's) may not
        # have been asked: make it wait for this exit (see fluidcr.agent).
        from fluidcr import agent

        agent.notify_parent()
    fluidcr.start_checkpoint_watchdog(SAVE_TIMEOUT)
    fluidcr.perform_checkpoint_and_exit(_BACKEND)


def checkpoint_now() -> None:
    """One rank: save the engines now and exit (outside ``engine.step()``)."""
    import fluidcr

    engines = _live_engines()
    step = int(engines[0][1].global_steps) if engines else 0
    log(f"DeepSpeed checkpoint now, one rank (global step {step}).")
    fluidcr.start_checkpoint_watchdog(SAVE_TIMEOUT)
    fluidcr.perform_checkpoint_and_exit(_BACKEND)


# ---------------------------------------------------------------------------
# Patches
# ---------------------------------------------------------------------------


def _apply_patches(module: Any) -> None:
    """Wrap ``DeepSpeedEngine.__init__``/``step`` and ``deepspeed.initialize``."""
    global _patched
    with _lock:
        if _patched:
            return
        _patched = True

    try:
        from deepspeed.runtime.engine import DeepSpeedEngine
    except Exception as exc:
        warn(f"DeepSpeed integration not installed: {exc}")
        return

    original_init = DeepSpeedEngine.__init__

    @functools.wraps(original_init)
    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        _construction.depth = getattr(_construction, "depth", 0) + 1
        try:
            original_init(self, *args, **kwargs)
        finally:
            _construction.depth -= 1

    DeepSpeedEngine.__init__ = _patched_init  # type: ignore[method-assign]

    original_step = DeepSpeedEngine.step

    @functools.wraps(original_step)
    def _patched_step(self: Any, *args: Any, **kwargs: Any) -> Any:
        before = self.global_steps
        _safepoint.enter_update()
        try:
            result = original_step(self, *args, **kwargs)
        finally:
            # Serves a one-rank checkpoint requested during this step.
            _safepoint.exit_update()
        if self.global_steps != before and any(e is self for _, e in _live_engines()):
            _at_step_boundary(self)
        return result

    DeepSpeedEngine.step = _patched_step  # type: ignore[method-assign]

    original_initialize = getattr(module, "initialize", None)
    if original_initialize is not None:

        @functools.wraps(original_initialize)
        def _patched_initialize(*args: Any, **kwargs: Any) -> Any:
            result = original_initialize(*args, **kwargs)
            engine = result[0] if isinstance(result, (tuple, list)) else result
            _adopt(engine)
            return result

        module.initialize = _patched_initialize

    log("Patches applied -- tracking DeepSpeed engines")


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


class DeepSpeedBackend(AbstractBackend):
    """Active in a process holding an adopted engine; ahead of the PyTorch backend."""

    @property
    def name(self) -> str:
        return "deepspeed"

    @property
    def target_module(self) -> str:
        return "deepspeed"

    def apply_patches(self, module: Any) -> None:
        _apply_patches(module)

    def save_checkpoint(self, path: str) -> None:
        save_all()

    def load_checkpoint(self, path: str) -> None:
        for idx, engine in _live_engines():
            _resume(engine, idx)

    def release_gpu(self) -> None:
        # The process exits right after; moving the model to the host first
        # (what the PyTorch backend does) would only add host memory and time.
        import torch

        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass

    def global_step(self, optimizer: Any = None) -> int:
        engines = _live_engines()
        return int(engines[0][1].global_steps) if engines else 0

    def is_active(self) -> bool:
        return owns_checkpoint()


_BACKEND = DeepSpeedBackend()
register(_BACKEND, first=True)
