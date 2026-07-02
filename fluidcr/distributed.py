"""Survivor-side helpers for partial migration (pause + NCCL/DDP rebuild).

Also owns the shared migration *manifest* -- the JSON file that declares which
ranks are targets for a coordinated action. The manifest is the single source of
truth for role assignment, replacing per-rank signal inference (which raced when
more than one rank was a target).
"""

import json
import os
import tempfile
import time
import weakref
from typing import Any, List, Tuple, Union

_MANIFEST_NAME = "migration-manifest.json"

# A parsed manifest target set: the sentinel "all" or an explicit list of ranks.
Targets = Union[str, List[int]]


def _base_dir() -> str:
    """Shared PVC root common to every rank (parent of the per-rank dirs).

    Prefers the explicit ``FLUIDCR_CHECKPOINT_DIR``; otherwise derives it from the
    per-rank ``FLUIDCR_CHECKPOINT_PATH`` (``<base>/rankN/latest.pt`` -> ``<base>``).
    """
    d = os.environ.get("FLUIDCR_CHECKPOINT_DIR")
    if d:
        return d
    ckpt = os.environ.get("FLUIDCR_CHECKPOINT_PATH")
    if ckpt:
        return os.path.dirname(os.path.dirname(ckpt))
    return "/checkpoint"


def manifest_path() -> str:
    """Absolute path to the shared migration manifest."""
    return os.path.join(_base_dir(), _MANIFEST_NAME)


def write_manifest(targets: Targets) -> str:
    """Atomically write the manifest declaring the target set.

    ``targets`` is either the string ``"all"`` or a list of rank ints. Writes to a
    temp file in the same directory, fsyncs, then ``os.replace`` so readers never
    observe a partial file. Returns the manifest path.
    """
    path = manifest_path()
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    payload = {"targets": "all" if targets == "all" else [int(r) for r in targets]}
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".manifest-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


def read_migration_targets() -> Targets:
    """Read the manifest. Returns ``"all"`` or a list of rank ints.

    A missing or unparseable manifest defaults to ``"all"`` (full checkpoint) --
    a bare trigger with no manifest means "everyone checkpoints".
    """
    try:
        with open(manifest_path()) as fh:
            data = json.load(fh)
    except (FileNotFoundError, ValueError):
        return "all"
    t = data.get("targets", "all")
    if t == "all":
        return "all"
    if isinstance(t, list):
        try:
            return [int(r) for r in t]
        except (TypeError, ValueError):
            return "all"
    return "all"


def rank_is_target(rank: int, targets: Targets) -> bool:
    """True if this rank should take the target (save+free+exit) path."""
    return targets == "all" or rank in targets


def is_full(targets: Targets, world_size: int) -> bool:
    """True if the target set covers the whole world (equivalent to full checkpoint).

    Ranks outside ``[0, world_size)`` are ignored so a typo cannot mask fullness.
    """
    if targets == "all":
        return True
    valid = {r for r in targets if 0 <= r < world_size}
    return valid >= set(range(world_size))


# Recorded DDP wrappers: (weakref to wrapper, positional args after module, kwargs)
_ddp_records: List[Tuple[Any, tuple, dict]] = []

# True while rebuild_tracked_ddp() is re-running DDP.__init__. The patched
# DDP.__init__ calls record_ddp(); without this guard each rebuild would
# re-append the same wrapper, growing _ddp_records every migration and
# re-initialising the same wrapper multiple times on later migrations.
_rebuilding = False


def record_ddp(wrapper: Any, args: tuple, kwargs: dict) -> None:
    """Record a DDP wrapper and its constructor arguments for later rebuild."""
    if _rebuilding:
        return
    _ddp_records.append((weakref.ref(wrapper), tuple(args), dict(kwargs)))


def rebuild_tracked_ddp() -> None:
    """Re-run DDP.__init__ on each live wrapper in place against the new PG.

    Object identity is preserved (the user's ``model`` variable keeps working);
    the inner module's parameters are untouched, so the optimizer stays valid.
    Dead weakrefs are pruned, and re-appends triggered by the patched
    ``DDP.__init__`` are suppressed via ``_rebuilding``.
    """
    global _rebuilding
    _rebuilding = True
    try:
        live: List[Tuple[Any, tuple, dict]] = []
        for ref, args, kwargs in list(_ddp_records):
            wrapper = ref()
            if wrapper is None:
                continue
            live.append((ref, args, kwargs))
            kw = dict(kwargs)
            kw.pop("process_group", None)  # MVP: rebind to the new default PG
            type(wrapper).__init__(wrapper, wrapper.module, *args, **kw)
        _ddp_records[:] = live
    finally:
        _rebuilding = False


def _pause_lock_path() -> str:
    """Path to this rank's pause-lock, next to its checkpoint file."""
    ckpt = os.environ.get("FLUIDCR_CHECKPOINT_PATH", "/checkpoint/latest.pt")
    return os.path.join(os.path.dirname(ckpt), "pause-lock")


def _write_pause_lock(path: str) -> None:
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(str(os.getpid()))


def _wait_for_pause_lock_removal(
    path: str, timeout: float = 1800.0, interval: float = 1.0
) -> None:
    """Block until the pause-lock is removed (the unpark signal).

    Raises TimeoutError after ``timeout`` seconds so a survivor cannot park
    forever (e.g. if the target never returns).
    """
    waited = 0.0
    while os.path.exists(path):
        if waited >= timeout:
            raise TimeoutError(f"pause-lock {path} not removed within {timeout}s")
        time.sleep(interval)
        waited += interval


def _destroy_pg_safely() -> None:
    """destroy_process_group(), falling back to abort() on hang/error."""
    import torch.distributed as dist

    try:
        dist.destroy_process_group()
        return
    except Exception as exc:  # pragma: no cover - defensive
        from fluidcr import warn

        warn(f"destroy_process_group failed ({exc}); attempting abort().")
    try:
        pg = dist.distributed_c10d._get_default_group()
        pg._abort()
    except Exception:  # pragma: no cover - defensive
        pass


def _reinit_process_group() -> None:
    """Re-create the default PG from the environment (same rendezvous)."""
    import torch.distributed as dist

    backend = "nccl" if dist.is_nccl_available() else "gloo"
    dist.init_process_group(backend=backend)


def survivor_pause_and_rebuild() -> None:
    """Tear down NCCL, park until unparked, then rebuild PG + DDP in place.

    Model and optimizer state remain resident in VRAM across the whole call.
    """
    from fluidcr import log, clear_migration_flags

    _destroy_pg_safely()
    lock = _pause_lock_path()
    _write_pause_lock(lock)
    log(f"Survivor parked (VRAM held). Waiting for unpark at {lock} ...")

    _wait_for_pause_lock_removal(lock)

    log("Unparked. Rebuilding process group and DDP wrappers ...")
    _reinit_process_group()
    rebuild_tracked_ddp()
    clear_migration_flags()
    log("Survivor rejoined. Resuming training.")
