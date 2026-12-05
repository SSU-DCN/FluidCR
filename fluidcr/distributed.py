"""Survivor-side helpers for partial migration (pause + NCCL/DDP rebuild).

Also owns the shared migration *manifest* -- the JSON file that declares which
ranks are targets for a coordinated action. The manifest is the single source of
truth for role assignment, replacing per-rank signal inference (which raced when
more than one rank was a target).

And the shared migration *generation* -- the counter that gives each round its own
rendezvous key namespace. See :func:`generation_scoped_store` for why that is not
optional.
"""

import glob
import json
import os
import tempfile
import time
import weakref
from typing import Any, Dict, List, Optional, Tuple, Union

_MANIFEST_NAME = "migration-manifest.json"
_GENERATION_NAME = "migration-generation"

# Suffix of the per-rank checkpoint metadata sidecar (see write_checkpoint_meta).
_META_SUFFIX = ".meta.json"

# Outermost store-key segment: "fluidcr-gen<N>". Bumping N moves the whole process
# group onto virgin keys. No trailing slash -- PrefixStore inserts the separator.
_STORE_PREFIX = "fluidcr-gen"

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


def _atomic_write(path: str, text: str, prefix: str) -> str:
    """Write *text* to *path* so readers never observe a partial file.

    Temp file in the same directory, fsync, then ``os.replace``. Returns *path*.
    """
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=prefix, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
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


def write_manifest(targets: Targets) -> str:
    """Atomically write the manifest declaring the target set.

    ``targets`` is either the string ``"all"`` or a list of rank ints. Returns the
    manifest path.
    """
    payload = {"targets": "all" if targets == "all" else [int(r) for r in targets]}
    return _atomic_write(manifest_path(), json.dumps(payload), ".manifest-")


# How long to wait for a manifest that must exist. Only used by callers that
# already know a round was declared (see read_migration_targets).
_MANIFEST_WAIT_SECONDS: float = float(
    os.environ.get("FLUIDCR_MANIFEST_WAIT_SECONDS", "15")
)


def _refresh_dir_cache(path: str) -> None:
    """Force a fresh directory lookup, defeating NFS negative-entry caching."""
    try:
        os.listdir(os.path.dirname(path) or ".")
    except OSError:
        pass


def read_migration_targets(wait_seconds: float = 0.0) -> Targets:
    """Read the manifest. Returns ``"all"`` or a list of rank ints.

    A missing or unparseable manifest defaults to ``"all"`` (full checkpoint) --
    a bare trigger with no manifest means "everyone checkpoints".

    ``wait_seconds`` exists because that default is also the most destructive
    reading, and on a multi-node cluster the manifest can be legitimately invisible
    for a moment: it is written by one pod and read by every other through an NFS
    client that caches directory lookups, including negative ones. A rank that
    reads too early sees no manifest, concludes "everyone checkpoints", drops its
    VRAM and reloads from disk -- turning a partial migration into a full one, and
    into a diverged world if that rank had no checkpoint to reload.

    Callers that already know a round is pending (the all-reduce told them) should
    therefore pass a timeout: the file must exist, so waiting is correct. Callers
    that are merely looking should not, and keep the immediate legacy answer.
    """
    path = manifest_path()
    deadline = time.time() + max(0.0, wait_seconds)
    waited = False
    while True:
        try:
            with open(path) as fh:
                data = json.load(fh)
            break
        except (FileNotFoundError, ValueError):
            if time.time() >= deadline:
                if waited:
                    from fluidcr._config import warn

                    warn(
                        f"migration manifest {path} never became readable after "
                        f"{wait_seconds:.0f}s -- falling back to a full checkpoint"
                    )
                return "all"
            waited = True
            _refresh_dir_cache(path)
            time.sleep(0.2)
    t = data.get("targets", "all")
    if t == "all":
        return "all"
    if isinstance(t, list):
        try:
            return [int(r) for r in t]
        except (TypeError, ValueError):
            return "all"
    return "all"


# ---------------------------------------------------------------------------
# Checkpoint metadata sidecar -- the training step a saved .pt corresponds to
# ---------------------------------------------------------------------------
#
# A .pt file only reveals its training step to a reader that can `torch.load` it,
# which no external controller (and no torch-free process) can do. Every save
# therefore drops a tiny JSON sidecar next to the .pt, and because the per-rank
# directories sit on the shared PVC, ONE pod can report the step of every rank in
# the world -- which is what makes a cross-rank consistency check possible at all.
#
# Ranks in a data-parallel job step in lockstep, so two ranks reporting different
# steps means their state diverged: one of them was restarted independently and
# reloaded (or failed to reload) on its own. DDP does not notice -- the gradient
# all_reduce only requires matching shapes -- so nothing downstream catches it.


def meta_path(checkpoint_path: str) -> str:
    """Absolute path of the metadata sidecar belonging to *checkpoint_path*."""
    return checkpoint_path + _META_SUFFIX


def write_checkpoint_meta(
    checkpoint_path: str,
    global_step: int,
    step_counts: Optional[List[int]] = None,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    payload_location: str = "file",
) -> str:
    """Record which training step this rank reached. Returns the sidecar path.

    This is the only way a torch-free reader -- ``fluidcr-ctrl``, the operator
    -- learns the step, and so the only way a restore can check that the ranks
    it is about to resume agree with each other. It is written atomically and
    AFTER the payload.

    ``payload_location`` says where that payload is: ``"file"`` next to this
    sidecar, or ``"handover"`` in the Launcher's memory, where there is no file
    to read. Without it a sidecar beside an empty directory would look like a
    complete checkpoint.
    """
    payload: Dict[str, Any] = {
        "global_step": int(global_step),
        "step_counts": [int(c) for c in (step_counts or [])],
        "payload": payload_location,
        "saved_at": time.time(),
        "generation": read_generation(),
    }
    resolved_rank = rank if rank is not None else _env_int("RANK")
    if resolved_rank is not None:
        payload["rank"] = int(resolved_rank)
    resolved_world = world_size if world_size is not None else _env_int("WORLD_SIZE")
    if resolved_world is not None:
        payload["world_size"] = int(resolved_world)
    return _atomic_write(meta_path(checkpoint_path), json.dumps(payload), ".meta-")


def read_checkpoint_meta(checkpoint_path: str) -> Optional[Dict]:
    """Parse the sidecar of *checkpoint_path*, or ``None`` when absent/unreadable."""
    try:
        with open(meta_path(checkpoint_path)) as fh:
            data = json.load(fh)
    except (FileNotFoundError, OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def world_checkpoint_steps(base: Optional[str] = None) -> Dict[str, int]:
    """Map per-rank directory name -> saved global step, for every visible sidecar.

    Keyed by directory basename (``rank1``) rather than by the rank number in the
    payload: the directory layout is what the operator addresses ranks by, and an
    older sidecar may predate the ``rank`` field.
    """
    root = base or _base_dir()
    out: Dict[str, int] = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "*" + _META_SUFFIX))):
        try:
            with open(path) as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or "global_step" not in data:
            continue
        try:
            out[os.path.basename(os.path.dirname(path))] = int(data["global_step"])
        except (TypeError, ValueError):
            continue
    return out


# ---------------------------------------------------------------------------
# Migration generation -- one rendezvous key namespace per round
# ---------------------------------------------------------------------------


def generation_path() -> str:
    """Absolute path to the shared migration generation counter."""
    return os.path.join(_base_dir(), _GENERATION_NAME)


def read_generation() -> int:
    """Current migration generation.

    Returns 0 when the file is missing or unreadable -- the pre-migration state,
    which is also what a freshly submitted job sees.
    """
    try:
        with open(generation_path()) as fh:
            return int(fh.read().strip() or 0)
    except (FileNotFoundError, ValueError):
        return 0


def bump_generation() -> int:
    """Atomically advance the generation and return the new value.

    Called by ``fluidcr-ctrl`` once per round, *before* the manifest is written, so
    every rank that later (re-)initialises its process group -- survivors at unpark
    and restored targets on their next launcher iteration -- reads the same value.

    Seeded from the wall clock rather than counting 1, 2, 3..., because the value
    must never land on a namespace that rank-0's *live* store server already holds.
    A small counter breaks that if the file is lost while rank 0 keeps running --
    wiping the PVC between rounds sends it back to 1, and generation 1's keys are
    still in that server. Seconds-since-epoch puts the next value above anything an
    earlier round used, so losing the file is harmless in practice: rounds are
    seconds-to-minutes apart (a round saves the full checkpoint and CRIU-restores a
    pod), while the seed advances every second.

    ``max(previous + 1, now)`` keeps it strictly increasing even across a backwards
    clock step or repeated bumps inside one second. The value stays a plain integer,
    so a mixed fleet of FluidCR versions reads it identically.
    """
    nxt = max(read_generation() + 1, int(time.time()))
    _atomic_write(generation_path(), str(nxt), ".generation-")
    return nxt


def generation_scoped_store(rank: int, world_size: int, timeout: Any = None) -> Any:
    """The rendezvous store for this generation, namespaced by generation.

    Why this exists -- without it a rebuilt process group silently reuses the
    *previous* round's store keys, and three PyTorch behaviours make that
    deterministic rather than merely likely:

      * ``rendezvous._create_c10d_store`` builds rank-0's ``TCPStore`` with
        ``multi_tenant=True``, so ``destroy_process_group()`` + re-init hands back
        the same server -- every key from the previous round is still set.
      * ``destroy_process_group()`` resets ``_world.group_count = 0``, so the
        rebuilt default PG gets the same ``PrefixStore`` name as the first one.
      * ``ProcessGroupNCCL``'s ``ncclCommCounter_`` restarts at 0, so the key
        holding the ``ncclUniqueId`` is byte-identical to the previous round's.

    ``broadcastUniqueNCCLID`` then finds that key already populated and ``get()``
    returns the *stale* ID instead of blocking for the new one. A non-root survivor
    bootstraps against the root's already-destroyed socket and dies with
    ``socketPollConnect: ... Connection refused`` -> ``ncclRemoteError``. The root
    itself is unaffected because it *writes* that key rather than reading it, which
    is why the failure looks like "only rank N is broken".

    Prefixing with the generation keeps each round's namespace virgin, restoring the
    blocking ``get()`` the rendezvous protocol assumes.
    """
    import torch.distributed as dist
    from torch.distributed.rendezvous import _create_c10d_store

    if timeout is None:
        from datetime import timedelta

        # How long a rank will block waiting for the root to publish the new
        # ncclUniqueId. Matches the survivor parking budget in
        # _wait_for_pause_lock_removal: a survivor waiting on a target that is still
        # being restored should not give up sooner than it was willing to park.
        timeout = timedelta(seconds=1800)

    host = os.environ.get("MASTER_ADDR", "127.0.0.1")
    port = int(os.environ.get("MASTER_PORT", "29500"))
    base = _create_c10d_store(host, port, rank, world_size, timeout)

    # Mirrors torch's own layering (``PrefixStore("default_pg", ...)`` in
    # init_process_group) with the generation as the outermost segment, so keys
    # read ``fluidcr-gen<N>/default_pg/...``.
    scoped = dist.PrefixStore(f"{_STORE_PREFIX}{read_generation()}", base)
    return dist.PrefixStore("default_pg", scoped)


def _env_int(name: str) -> Optional[int]:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return None


def scope_init_process_group_kwargs(args: tuple, kwargs: dict) -> Dict[str, Any]:
    """Return ``init_process_group`` kwargs carrying a generation-scoped store.

    Returns the kwargs unchanged (a plain no-op) unless every precondition holds:
    FluidCR distributed mode is on, the caller left peer discovery to the
    environment (no explicit ``store`` or ``init_method``), and RANK/WORLD_SIZE are
    both set. Anything else means the caller has its own rendezvous and we must not
    redirect it.

    Only ``backend`` may be positional. Past it the signature is
    ``(init_method, timeout, world_size, rank, store, ...)`` -- any of those given
    positionally would collide with the kwargs injected here, so bail out instead.
    """
    import fluidcr

    if not fluidcr.distributed_checkpoint_enabled():
        return kwargs
    if len(args) > 1:
        return kwargs
    if kwargs.get("store") is not None or kwargs.get("init_method") is not None:
        return kwargs

    rank = _env_int("RANK")
    world_size = _env_int("WORLD_SIZE")
    if rank is None or world_size is None:
        return kwargs

    scoped = dict(kwargs)
    scoped["store"] = generation_scoped_store(rank, world_size, kwargs.get("timeout"))
    scoped["rank"] = rank
    scoped["world_size"] = world_size
    return scoped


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


def rebind_fsdp2_process_groups() -> int:
    """Point every FSDP2 (``fully_shard``) module at the rebuilt process group.

    FSDP2 resolves its process group once, when ``fully_shard`` runs, and keeps
    the object in ``FSDPMeshInfo.shard_process_group``. After the survivor's
    ``destroy_process_group()`` that object is gone from the world map, and the
    first all-gather after the rebuild raises "is not initialized in the world
    group map". The DeviceMesh itself only stores group *names*; for a mesh over
    the default group the rebuilt default group is registered under the same
    name, so re-running ``__post_init__`` resolves the live group again. The
    sharded parameters and optimizer state are not touched.

    Returns the number of mesh infos rebound (0 when no FSDP2 module exists).
    """
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:  # torch without FSDP2
        return 0
    from fluidcr.backends import pytorch as pt

    infos: Dict[int, Any] = {}
    for module in pt._live_refs(pt._tracked_models):
        if not isinstance(module, FSDPModule):
            continue
        group = module._get_fsdp_state()._fsdp_param_group
        if group is None:  # a fully_shard'ed module that owns no parameters
            continue
        candidates = [group.mesh_info, group.post_forward_mesh_info]
        for param in group.fsdp_params:
            candidates += [param.mesh_info, param.post_forward_mesh_info]
        for info in candidates:
            if info is not None:
                infos[id(info)] = info
    for info in infos.values():
        try:
            info.__post_init__()
        except Exception as exc:
            raise RuntimeError(
                "could not rebind an FSDP2 mesh to the rebuilt process group "
                f"({exc}). Survivor rebuild supports meshes whose groups are the "
                "default process group (fully_shard over the whole world)."
            ) from exc
    return len(infos)


_PIPELINE_INIT_FLAGS = (
    "_stage_forward_initialized",
    "_stage_backward_initialized",
    "_stages_forward_initialized",
    "_stages_backward_initialized",
)


def reset_pipeline_schedules() -> int:
    """Make every ``torch.distributed.pipelining`` schedule initialize again.

    On its first ``step()`` a schedule exchanges a warm-up send/recv with the
    neighbouring stages and, for a stage built without ``input_args``, the
    activation shapes. A restored target of a partial migration builds a new
    schedule and runs that exchange; a survivor's schedule did it long ago and
    goes straight to sending activations, so both sides wait on each other.
    Clearing the init flags (and the shapes a stage inferred at runtime) makes
    the survivor run the same exchange as the target. Parameters, optimizer
    state and the stage's process group (None: the default group, looked up on
    every send) are not touched.

    Returns the number of schedules reset (0 when none exists).
    """
    from fluidcr.backends import pytorch as pt

    schedules = pt._live_refs(pt._tracked_pipeline_schedules)
    for schedule in schedules:
        for flag in _PIPELINE_INIT_FLAGS:
            if hasattr(schedule, flag):
                setattr(schedule, flag, False)
        stages = list(getattr(schedule, "_stages", None) or [])
        if getattr(schedule, "_stage", None) is not None:
            stages.append(schedule._stage)
        for stage in stages:
            if getattr(stage, "_fluidcr_runtime_shapes", False):
                stage.inputs_meta = None
                stage._outputs_meta = None
    return len(schedules)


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
    """Re-create the default PG on this generation's rendezvous namespace.

    Explicit rather than relying on the patched ``init_process_group``: the scoping
    is what keeps the rebuild off the destroyed communicator's store keys (see
    :func:`generation_scoped_store`), so it must not depend on patches being
    installed. Double-scoping is harmless -- the patch is a no-op once ``store`` is
    present.
    """
    import torch.distributed as dist

    backend = "nccl" if dist.is_nccl_available() else "gloo"
    kwargs = scope_init_process_group_kwargs((), {})
    dist.init_process_group(backend=backend, **kwargs)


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

    log("Unparked. Rebuilding process group and DDP/FSDP2 state ...")
    _reinit_process_group()
    rebuild_tracked_ddp()
    rebound = rebind_fsdp2_process_groups()
    if rebound:
        log(f"Rebound {rebound} FSDP2 mesh(es) to the rebuilt process group.")
    reset = reset_pipeline_schedules()
    if reset:
        log(f"Reset {reset} pipeline schedule(s): the first step re-runs the stage warm-up.")
    # The restored targets compare steps at their first rendezvous; this rank
    # must issue the same collectives, so its once-per-process check re-arms.
    from fluidcr.backends import pytorch as pt

    pt._resume_consensus_done = False
    clear_migration_flags()
    log("Survivor rejoined. Resuming training.")
