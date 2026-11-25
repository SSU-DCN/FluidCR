"""
fluidcr.ctrl -- External control CLI and REST shim.

This module provides:

- ``fluidcr-ctrl`` CLI with:
  - ``checkpoint`` subcommand to send SIGUSR1 to target PIDs or all
    GPU-using worker PIDs registered by running Launcher instances.
  - ``resume`` subcommand to remove lock files under ``/checkpoint/<PPID>/lock``
    for specific PPIDs or for all pending checkpoints.
- A lightweight HTTP server that exposes the same actions for external
  controllers to call via REST. The server is intended to run *inside* the
  training container; the controller talks to it over the Pod IP.
- A worker PID registry that Launcher instances use to advertise their
  current worker PID. The registry is stored as individual files under
  ``<FLUIDCR_CHECKPOINT_DIR>/.workers/<launcher_pid>``.
"""

import argparse
import glob
import json
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

from fluidcr import _gpu
from fluidcr._config import EXIT_CODE, REFUSED_FILE, log, warn
from fluidcr.hami import seed_shared_region

# Base directory for checkpoints (mirrors launcher.py behaviour).
_BASE_DIR: str = os.environ.get("FLUIDCR_CHECKPOINT_DIR", "/checkpoint")

# Default control port for the in-container REST API.
_DEFAULT_CTRL_PORT: int = int(os.environ.get("FLUIDCR_CTRL_PORT", "8298"))

# How long the controller should wait (in seconds) for checkpoint locks to
# appear after signalling workers.
_CHECKPOINT_WAIT_TIMEOUT: float = float(
    os.environ.get("FLUIDCR_CTRL_CHECKPOINT_TIMEOUT", "300")
)

# Poll interval used while waiting for locks.
_CHECKPOINT_WAIT_INTERVAL: float = float(
    os.environ.get("FLUIDCR_POLL_INTERVAL", "1")
)

_api_server: Optional[ThreadingHTTPServer] = None
_api_thread: Optional[threading.Thread] = None
_api_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Worker PID registry
# ---------------------------------------------------------------------------
#
# The registry must be POD-LOCAL.  The default path lives under
# ``FLUIDCR_CHECKPOINT_DIR`` for backwards compatibility with single-pod setups
# where ``/checkpoint`` is an emptyDir.  In distributed setups where
# ``/checkpoint`` is a shared NFS volume, all pods would share the same
# registry directory -- and because container entrypoints commonly all run as
# PID 1, registry entries collide across pods (each pod overwrites the
# other's entry and then prunes it as "stale" because the foreign PID isn't
# in its own ``/proc``).
#
# Set ``FLUIDCR_REGISTRY_DIR`` to a pod-local path (e.g. ``/tmp/fluidcr-workers``
# or an emptyDir mount) whenever ``FLUIDCR_CHECKPOINT_DIR`` points at shared
# storage.

_WORKER_REGISTRY_DIR: str = os.environ.get(
    "FLUIDCR_REGISTRY_DIR",
    os.path.join(_BASE_DIR, ".workers"),
)


def register_worker_pid(launcher_pid: int, worker_pid: int) -> None:
    """Record that *launcher_pid* is currently supervising *worker_pid*.

    Called by the Launcher each time it spawns (or respawns) a worker so
    that ``fluidcr-ctrl checkpoint --rank`` can discover active workers without
    relying on external tools like ``nvidia-smi`` or ``lsof``.
    """
    os.makedirs(_WORKER_REGISTRY_DIR, exist_ok=True)
    path = os.path.join(_WORKER_REGISTRY_DIR, str(launcher_pid))
    with open(path, "w") as fh:
        fh.write(str(worker_pid))


def unregister_worker_pid(launcher_pid: int) -> None:
    """Remove the registry entry for *launcher_pid*.

    Called when the worker exits (regardless of exit code) so stale PIDs
    are never left behind.
    """
    path = os.path.join(_WORKER_REGISTRY_DIR, str(launcher_pid))
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def registered_worker_pids() -> Dict[int, int]:
    """Return ``{launcher_pid: worker_pid}`` for every live registration.

    Stale entries (launcher no longer running) are cleaned up automatically.
    """
    result: Dict[int, int] = {}
    try:
        entries = os.listdir(_WORKER_REGISTRY_DIR)
    except FileNotFoundError:
        return result
    for name in entries:
        try:
            launcher_pid = int(name)
        except ValueError:
            continue
        # Prune if the launcher itself is gone.
        if not os.path.exists(os.path.join("/proc", str(launcher_pid))):
            unregister_worker_pid(launcher_pid)
            continue
        path = os.path.join(_WORKER_REGISTRY_DIR, name)
        try:
            with open(path, "r") as fh:
                worker_pid = int(fh.read().strip())
        except (FileNotFoundError, ValueError):
            continue
        # Prune if the worker itself is gone.
        if not os.path.exists(os.path.join("/proc", str(worker_pid))):
            continue
        result[launcher_pid] = worker_pid
    return result


# ---------------------------------------------------------------------------
# GPU usage check via /proc/<pid>/fd
# ---------------------------------------------------------------------------


def _pid_uses_gpu(pid: int) -> bool:
    """Check whether *pid* has any open file descriptor pointing to ``/dev/nvidia*``.

    Pure-Python, requires no external tools -- only reads ``/proc/<pid>/fd/``.
    Covers all standard NVIDIA device files (``nvidia0``, ``nvidiactl``,
    ``nvidia-uvm``, ``nvidia-modeset``, ``nvidia-caps/...``) since CUDA opens
    at least one of these at context init.
    """
    fd_dir = os.path.join("/proc", str(pid), "fd")
    try:
        fds = os.listdir(fd_dir)
    except (FileNotFoundError, PermissionError):
        return False
    for fd in fds:
        try:
            target = os.readlink(os.path.join(fd_dir, fd))
        except (FileNotFoundError, PermissionError, OSError):
            continue
        if target.startswith("/dev/nvidia"):
            return True
    return False


def _tree_uses_gpu(pid: int) -> bool:
    """True when *pid* or any process below it holds the GPU.

    A Ray driver never touches the GPU itself: its training workers are forked
    by the raylet it started, so they sit below it in the process tree.
    """
    if _pid_uses_gpu(pid):
        return True
    return any(_gpu.holds_gpu(child) for child in _gpu.descendants(pid))


def _is_ray_driver(pid: int) -> bool:
    """True when *pid* is a Ray driver; its training workers may run in other pods."""
    from fluidcr import ray_integration

    return ray_integration.is_ray_driver_pid(pid)


def _is_notebook_worker(pid: int) -> bool:
    """True when *pid* is a Jupyter kernel run in FluidCR notebook mode.

    Such a kernel is checkpointed for its namespace whether or not it ever
    touched the GPU, so it is never skipped as a worker holding no GPU.
    """
    try:
        with open(os.path.join("/proc", str(pid), "environ"), "rb") as fh:
            entries = fh.read().split(b"\0")
    except OSError:
        return False
    for entry in entries:
        if entry.startswith(b"FLUIDCR_NOTEBOOK="):
            return entry.split(b"=", 1)[1].strip().lower() in {b"1", b"true", b"yes"}
    return False


# ---------------------------------------------------------------------------
# Checkpoint / resume primitives
# ---------------------------------------------------------------------------


def _launcher_pid_for_worker(pid: int) -> Optional[int]:
    """Return the parent PID (Launcher) for a given worker PID, if available."""
    status_path = os.path.join("/proc", str(pid), "status")
    try:
        with open(status_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("PPid:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1])
                    break
    except FileNotFoundError:
        # Worker already exited.
        return None
    except Exception:
        return None
    return None


def _wait_for_parent_locks(parent_pids: List[int]) -> Dict[int, str]:
    """Block until lock files appear for all given parent PIDs or timeout.

    Returns a mapping of parent PID -> status string:
        - "lock-ready"            : lock file observed
        - "refused: <reason>"     : the worker declined and keeps running
        - "launcher-exited"       : parent process disappeared without a lock
        - "timeout-waiting-lock"  : timeout reached without lock or exit
    """
    statuses: Dict[int, str] = {}
    pending = set(parent_pids)
    deadline = time.time() + _CHECKPOINT_WAIT_TIMEOUT

    while pending and time.time() < deadline:
        finished: List[int] = []
        for ppid in list(pending):
            lock_path = _lock_path_for_ppid(ppid)
            if os.path.exists(lock_path):
                statuses[ppid] = "lock-ready"
                finished.append(ppid)
                continue

            reason = _read_refusal(ppid)
            if reason is not None:
                statuses[ppid] = f"refused: {reason}"
                finished.append(ppid)
                continue

            # If the Launcher is gone and no lock is present, treat as failure.
            if not os.path.exists(os.path.join("/proc", str(ppid))):
                statuses[ppid] = "launcher-exited"
                finished.append(ppid)

        for ppid in finished:
            pending.discard(ppid)

        if pending:
            time.sleep(_CHECKPOINT_WAIT_INTERVAL)

    for ppid in pending:
        statuses[ppid] = "timeout-waiting-lock"

    return statuses


def _lock_path_for_ppid(ppid: int) -> str:
    """Return the lock file path for a given parent PID.

    Mirrors the Launcher's logic in [launcher.py]: when ``FLUIDCR_CHECKPOINT_PATH``
    is set explicitly (e.g. for distributed training where each rank uses a
    different path on shared storage), the lock lives next to the checkpoint
    file, NOT at ``/checkpoint/<launcher_pid>/lock``.
    """
    explicit_path = os.environ.get("FLUIDCR_CHECKPOINT_PATH", "")
    if explicit_path:
        return os.path.join(os.path.dirname(explicit_path), "lock")
    return os.path.join(_BASE_DIR, str(ppid), "lock")


def _refusal_path_for_ppid(ppid: int) -> str:
    """Where a worker of *ppid* explains a declined checkpoint (next to the lock)."""
    return os.path.join(os.path.dirname(_lock_path_for_ppid(ppid)), REFUSED_FILE)


def _read_refusal(ppid: int) -> Optional[str]:
    try:
        with open(_refusal_path_for_ppid(ppid)) as fh:
            return str(json.load(fh).get("reason", "no reason given"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, AttributeError):
        return "unreadable refusal note"


def _clear_refusal(ppid: Optional[int]) -> None:
    """Drop the note of an earlier round, so only this round's refusal is read."""
    if ppid is None:
        return
    try:
        os.remove(_refusal_path_for_ppid(ppid))
    except OSError:
        pass


def checkpoint_pids(
    pids: List[int],
    worker_to_launcher: Optional[Dict[int, int]] = None,
) -> Dict[int, str]:
    """Send SIGUSR1 to each target PID and wait for checkpoints.

    *worker_to_launcher* is an optional pre-computed mapping of worker PID to
    its Launcher PID (as recorded in the worker registry).  When provided it
    takes precedence over the ``/proc`` parent-walk so that intermediate
    processes injected by virtual-GPU layers (e.g. HAMi) do not cause the
    wrong lock path to be polled.
    """
    # ``--pid`` means a full checkpoint of the whole world; write an "all"
    # manifest so a leftover partial manifest from an aborted round cannot make
    # this trigger act as a partial migration (spec: --pid degrades to full).
    from fluidcr.distributed import bump_generation, write_manifest

    bump_generation()
    write_manifest("all")

    results: Dict[int, str] = {}
    for pid in pids:
        _clear_refusal((worker_to_launcher or {}).get(pid) or _launcher_pid_for_worker(pid))
        try:
            os.kill(pid, signal.SIGUSR1)
            results[pid] = "signalled"
        except ProcessLookupError:
            results[pid] = "no-such-process"
        except PermissionError:
            results[pid] = "permission-denied"
        except Exception as exc:  # pragma: no cover - defensive
            results[pid] = f"error: {exc}"

    # Resolve the Launcher PID for each successfully signalled worker.
    # Prefer the registry mapping when available; fall back to /proc walk.
    parent_pids: List[int] = []
    pid_to_parent: Dict[int, int] = {}
    for pid, status in results.items():
        if status != "signalled":
            continue
        ppid = (worker_to_launcher or {}).get(pid) or _launcher_pid_for_worker(pid)
        if ppid is None:
            continue
        parent_pids.append(ppid)
        pid_to_parent[pid] = ppid

    if parent_pids:
        parent_statuses = _wait_for_parent_locks(sorted(set(parent_pids)))
        # Propagate parent lock statuses back to worker PIDs.
        for pid, ppid in pid_to_parent.items():
            p_status = parent_statuses.get(ppid)
            if p_status == "lock-ready":
                results[pid] = "checkpoint-ready"
            elif p_status is not None:
                results[pid] = f"signalled ({p_status})"

    return results


def _parse_rank_spec(spec: str):
    """Parse a --rank spec into the manifest target set.

    ``"all"`` (any case) -> the ``"all"`` sentinel; ``"1,2,3"`` -> ``[1, 2, 3]``.
    Raises ValueError on an empty spec.
    """
    s = spec.strip().lower()
    if s == "all":
        return "all"
    ranks = [int(x) for x in spec.split(",") if x.strip() != ""]
    if not ranks:
        raise ValueError("empty --rank spec")
    return ranks


def checkpoint_ranks(targets) -> Dict[int, str]:
    """Declare a coordinated action: write the manifest, then trigger it.

    ``targets`` is the ``"all"`` sentinel or a list of rank ints. Advances the shared
    generation and writes the manifest first (so every rank observes both), then
    sends SIGUSR1 to the local GPU worker(s) as the trigger. The signal need only
    reach one pod -- ``all_reduce`` propagates "pending" to the whole world and the
    manifest decides roles.

    Order matters: the generation must be on the PVC before any rank can act on the
    trigger, or a survivor could rebuild its process group on the outgoing
    generation's rendezvous keys.
    """
    from fluidcr.distributed import bump_generation, write_manifest

    bump_generation()
    write_manifest(targets)
    workers = registered_worker_pids()
    results: Dict[int, str] = {}
    for launcher_pid, worker_pid in workers.items():
        if (
            not _tree_uses_gpu(worker_pid)
            and not _is_notebook_worker(worker_pid)
            and not _is_ray_driver(worker_pid)
        ):
            results[worker_pid] = "skipped-no-gpu"
            continue
        _clear_refusal(launcher_pid)
        try:
            os.kill(worker_pid, signal.SIGUSR1)
            results[worker_pid] = "checkpoint-signalled"
        except ProcessLookupError:
            results[worker_pid] = "gone"
    return results


def await_signalled(workers: Dict[int, int], results: Dict[int, str]) -> Dict[int, str]:
    """Wait for every worker ``checkpoint_ranks`` signalled to park or decline.

    *workers* is the ``{launcher_pid: worker_pid}`` registry read before the
    signal: a worker that exits for its checkpoint unregisters itself.
    """
    signalled = {
        launcher: worker
        for launcher, worker in workers.items()
        if results.get(worker) == "checkpoint-signalled"
    }
    if not signalled:
        return results
    statuses = _wait_for_parent_locks(sorted(signalled))
    merged = dict(results)
    for launcher, worker in signalled.items():
        status = statuses.get(launcher, "timeout-waiting-lock")
        merged[worker] = "checkpoint-ready" if status == "lock-ready" else f"signalled ({status})"
    return merged


def safe_to_dump(results: Dict[int, str]) -> Tuple[bool, List[str]]:
    """Whether a container checkpoint may be taken now, with a line per problem.

    Every signalled worker must be parked at its lock, and no dumped process
    may still hold the GPU: such a dump would not restore.
    """
    problems = [
        f"PID {pid}: {status}"
        for pid, status in sorted(results.items())
        if status != "checkpoint-ready"
    ]
    if not results:
        problems.append("no worker to checkpoint")
    holders = _gpu.gpu_holders()
    if holders:
        problems.append(f"GPU still held by {_gpu.describe(holders)}")
    return not problems, problems


def pending_lock_paths() -> List[str]:
    """Return absolute path of every checkpoint lock file currently present.

    Works regardless of how the lock directory is named: a PID
    (``/checkpoint/1234/lock``) in single-pod mode, or a rank label
    (``/checkpoint/rank0/lock``) in distributed mode.
    """
    pattern = os.path.join(_BASE_DIR, "*", "lock")
    return sorted(glob.glob(pattern))


def pending_ppids() -> List[int]:
    """Return PPIDs that currently have a checkpoint lock file.

    Legacy: only finds locks under integer-named directories.  Lock dirs
    named like ``rank0`` (distributed mode) are silently skipped --
    use :func:`pending_lock_paths` for the general case.
    """
    ppids: List[int] = []
    for lock_path in pending_lock_paths():
        name = os.path.basename(os.path.dirname(lock_path))
        try:
            ppids.append(int(name))
        except ValueError:
            continue
    return sorted(set(ppids))


def resume_ppids(ppids: List[int]) -> Dict[int, str]:
    """Remove lock files for the given PPIDs to allow resume.

    Constructs the lock path directly from the PPID, ignoring
    ``FLUIDCR_CHECKPOINT_PATH``.  Use only for legacy single-pod setups
    where the lock lives at ``/checkpoint/<ppid>/lock``.
    """
    results: Dict[int, str] = {}
    for ppid in ppids:
        lock_path = os.path.join(_BASE_DIR, str(ppid), "lock")
        if not os.path.exists(lock_path):
            results[ppid] = "no-lock"
            continue
        try:
            os.remove(lock_path)
            results[ppid] = "lock-removed"
        except Exception as exc:  # pragma: no cover - defensive
            results[ppid] = f"error: {exc}"
    return results


def resume_all_pending() -> Dict[str, str]:
    """Remove every pending lock, pause-lock, refusal note, and the migration manifest.

    Globs under BOTH the ctrl base dir and the shared checkpoint base
    (``distributed._base_dir()``) so survivor ``pause-lock`` files -- which live
    next to the per-rank checkpoint path -- are always found even when
    ``FLUIDCR_CHECKPOINT_DIR`` is unset and the PVC is not rooted at
    ``/checkpoint``. One call from any pod unblocks the whole world and clears the
    manifest so a stale target set cannot leak into a later round.

    Deliberately leaves ``migration-generation`` in place: the counter must stay
    monotonic for the lifetime of the rank-0 store server. Resetting it would point
    the next rebuild back at generation 0's rendezvous keys -- which that server
    still holds -- reintroducing the stale-``ncclUniqueId`` failure this counter
    exists to prevent.

    Returns a mapping of removed path -> status.
    """
    from fluidcr.distributed import manifest_path, _base_dir

    bases: List[str] = []
    for base in (_BASE_DIR, _base_dir()):
        if base not in bases:
            bases.append(base)

    paths: List[str] = []
    for base in bases:
        for name in ("lock", "pause-lock", REFUSED_FILE):
            paths.extend(sorted(glob.glob(os.path.join(base, "*", name))))
    paths.append(manifest_path())

    results: Dict[str, str] = {}
    seen = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        try:
            os.remove(path)
            results[path] = "removed"
        except FileNotFoundError:
            results[path] = "already-gone"
    return results


# ---------------------------------------------------------------------------
# Status snapshot -- the readiness signal external controllers poll
# ---------------------------------------------------------------------------


def _status_base_dirs() -> List[str]:
    """Directories that may hold lock / pause-lock files, without duplicates.

    Mirrors :func:`resume_all_pending`: the ctrl base dir and the shared
    checkpoint base can differ when ``FLUIDCR_CHECKPOINT_DIR`` is unset and the
    PVC is not rooted at ``/checkpoint``.
    """
    from fluidcr.distributed import _base_dir

    bases: List[str] = []
    for base in (_BASE_DIR, _base_dir()):
        if base not in bases:
            bases.append(base)
    return bases


def _pending_paths(name: str) -> List[str]:
    """Absolute path of every ``<base>/*/<name>`` file currently present."""
    paths: List[str] = []
    for base in _status_base_dirs():
        paths.extend(glob.glob(os.path.join(base, "*", name)))
    return sorted(set(paths))


def _refusals() -> Dict[str, str]:
    """``{refusal note path: reason}`` for every note currently present."""
    found: Dict[str, str] = {}
    for path in _pending_paths(REFUSED_FILE):
        try:
            with open(path) as fh:
                found[path] = str(json.load(fh).get("reason", "no reason given"))
        except (OSError, ValueError, AttributeError):
            found[path] = "unreadable refusal note"
    return found


def _age_seconds(path: str) -> Optional[float]:
    """Seconds since *path* was last modified, or ``None`` if it does not exist.

    Reported as an age rather than a timestamp on purpose: the controller has to
    decide whether a lock belongs to the round it just declared, and comparing an
    in-pod age against its own elapsed time needs no clock agreement between the
    node and the controller.
    """
    try:
        return max(0.0, time.time() - os.path.getmtime(path))
    except OSError:
        return None


def _own_lock_dir() -> str:
    """Directory holding THIS rank's lock / pause-lock, or "" if unknown.

    In distributed mode every rank sets ``FLUIDCR_CHECKPOINT_PATH`` to
    ``<pvc>/rankN/latest.pt``, so the rank's own lock files sit next to it. In
    single-pod mode the lock dir is named after the launcher PID and there is no
    stable per-pod directory, hence the empty string.
    """
    explicit = os.environ.get("FLUIDCR_CHECKPOINT_PATH", "")
    if explicit:
        return os.path.dirname(explicit)
    return ""


def status_snapshot() -> Dict:
    """Report what an external controller needs to sequence a migration.

    The two fields that matter for automation are ``own_lock`` and
    ``gpu_workers_alive``: together they mean "this rank saved its state, freed
    its VRAM and its worker is gone, so the launcher is parked at the lock".
    That is the only safe moment to take a CRIU container checkpoint -- dumping
    earlier captures a process still holding GPU memory.

    ``own_pause_lock`` is the survivor-side equivalent: this rank kept its VRAM
    and is parked waiting to rebuild its process group.

    ``own_lock_age_seconds`` exists because those two fields alone are not proof.
    A lock left behind by an earlier, abandoned round satisfies ``own_lock``, and
    ``gpu_workers_alive`` also reads 0 in the gap between a worker exiting and the
    next one opening its GPU. Together those two make a stale lock look exactly
    like a fresh park, so a controller must additionally require the lock to be
    younger than its own request.

    ``checkpoint_steps`` maps each per-rank directory to the training step its
    saved ``.pt`` holds, for every rank visible on the shared PVC. Ranks in a
    data-parallel job move in lockstep, so disagreement there means the world
    diverged -- something DDP itself never reports.

    Only live registrations appear in ``workers``; :func:`registered_worker_pids`
    prunes entries whose launcher or worker has exited.
    """
    from fluidcr.distributed import (
        manifest_path,
        read_checkpoint_meta,
        read_generation,
        world_checkpoint_steps,
    )

    own_dir = _own_lock_dir()
    workers: List[Dict] = []
    gpu_workers_alive = 0
    for launcher_pid, worker_pid in sorted(registered_worker_pids().items()):
        uses_gpu = _tree_uses_gpu(worker_pid)
        if uses_gpu:
            gpu_workers_alive += 1
        workers.append(
            {
                "launcher_pid": launcher_pid,
                "worker_pid": worker_pid,
                "uses_gpu": uses_gpu,
            }
        )

    manifest: Optional[Dict] = None
    try:
        with open(manifest_path()) as fh:
            manifest = json.load(fh)
    except (FileNotFoundError, OSError, ValueError):
        manifest = None

    own_meta: Optional[Dict] = None
    own_step: Optional[int] = None
    checkpoint_path = os.environ.get("FLUIDCR_CHECKPOINT_PATH", "")
    if checkpoint_path:
        own_meta = read_checkpoint_meta(checkpoint_path)
        if own_meta is not None:
            try:
                own_step = int(own_meta["global_step"])
            except (KeyError, TypeError, ValueError):
                own_step = None

    # A Ray driver saves nothing itself: its training workers save one file
    # per rank under <checkpoint dir>/ray/. The job's step is the lowest one.
    ray_steps: Dict[str, int] = {}
    if own_dir:
        ray_steps = world_checkpoint_steps(os.path.join(own_dir, "ray"))
    if own_step is None and ray_steps:
        own_step = min(ray_steps.values())
        own_meta = read_checkpoint_meta(
            os.path.join(own_dir, "ray", min(ray_steps, key=ray_steps.get), "latest.pt")
        )

    # DeepSpeed ranks save one engine checkpoint together; each reports its
    # step under <checkpoint dir>/deepspeed/rank<N>/. The job's step is the lowest.
    ds_steps: Dict[str, int] = {}
    ds_dir = os.environ.get("FLUIDCR_DEEPSPEED_DIR", "") or (
        os.path.join(own_dir, "deepspeed") if own_dir else ""
    )
    if ds_dir:
        ds_steps = world_checkpoint_steps(ds_dir)
    if own_step is None and ds_steps:
        own_step = min(ds_steps.values())
        own_meta = read_checkpoint_meta(
            os.path.join(ds_dir, min(ds_steps, key=ds_steps.get), "latest.pt")
        )

    # Ranks below torchrun save one file each under <checkpoint dir>/torchrun/rank<N>/.
    torchrun_steps: Dict[str, int] = {}
    if own_dir:
        torchrun_steps = world_checkpoint_steps(os.path.join(own_dir, "torchrun"))
    if own_step is None and torchrun_steps:
        own_step = min(torchrun_steps.values())
        own_meta = read_checkpoint_meta(
            os.path.join(own_dir, "torchrun", min(torchrun_steps, key=torchrun_steps.get), "latest.pt")
        )

    return {
        "checkpoint_dir": own_dir,
        "own_lock": bool(own_dir) and os.path.exists(os.path.join(own_dir, "lock")),
        "own_lock_age_seconds": _age_seconds(os.path.join(own_dir, "lock"))
        if own_dir
        else None,
        "own_pause_lock": bool(own_dir)
        and os.path.exists(os.path.join(own_dir, "pause-lock")),
        "gpu_workers_alive": gpu_workers_alive,
        # Every dumped process holding the GPU, registered or not: a container
        # checkpoint restores only when this is empty.
        "gpu_holders": [{"pid": pid, "cmd": cmd} for pid, cmd in _gpu.gpu_holders()],
        # Workers that declined the last checkpoint and kept running.
        "checkpoint_refused": _refusals(),
        "workers": workers,
        "locks": _pending_paths("lock"),
        "pause_locks": _pending_paths("pause-lock"),
        "manifest": manifest,
        "generation": read_generation(),
        "own_global_step": own_step,
        "own_checkpoint_saved_at": (own_meta or {}).get("saved_at"),
        "checkpoint_steps": world_checkpoint_steps(),
        "ray_rank_steps": ray_steps,
        "deepspeed_rank_steps": ds_steps,
        "torchrun_rank_steps": torchrun_steps,
    }


# ---------------------------------------------------------------------------
# REST API server
# ---------------------------------------------------------------------------


class _CtrlRequestHandler(BaseHTTPRequestHandler):
    """Minimal JSON REST handler for FluidCR control."""

    server_version = "FluidCR-Ctrl/1.0"

    def _read_json(self) -> Dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if not length:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def _send_json(self, status: int, payload: Dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/checkpoint":
            self._handle_checkpoint()
        elif self.path == "/resume":
            self._handle_resume()
        else:
            self._send_json(404, {"error": "not-found"})

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/status":
            self._send_json(200, status_snapshot())
        else:
            self._send_json(404, {"error": "not-found"})

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        # Route access logs through FluidCR logger at DEBUG level.
        msg = format % args
        log(f"ctrl-http {self.address_string()}: {msg}", level="DEBUG")

    def _handle_checkpoint(self) -> None:
        payload = self._read_json()
        pids = payload.get("pids") or []
        ranks = payload.get("ranks")  # "all" | [ints] | None

        if pids and ranks is not None:
            self._send_json(
                400, {"error": "specify either 'pids' or 'ranks', not both"}
            )
            return

        if pids:
            try:
                pid_ints = [int(p) for p in pids]
            except Exception:
                self._send_json(400, {"error": "invalid 'pids' payload"})
                return
            results = checkpoint_pids(pid_ints)
        else:
            if isinstance(ranks, list) and not ranks:
                self._send_json(400, {"error": "empty 'ranks' list"})
                return
            targets = "all" if ranks in (None, "all") else [int(r) for r in ranks]
            results = checkpoint_ranks(targets)

        self._send_json(200, {"results": results})

    def _handle_resume(self) -> None:
        payload = self._read_json()
        ppids = payload.get("ppids") or []
        all_flag = bool(payload.get("all"))

        if ppids and all_flag:
            self._send_json(
                400, {"error": "specify either 'ppids' or 'all', not both"}
            )
            return

        if all_flag:
            results = resume_all_pending()
        else:
            try:
                ppid_ints = [int(p) for p in ppids]
            except Exception:
                self._send_json(400, {"error": "invalid 'ppids' payload"})
                return
            results = resume_ppids(ppid_ints)

        self._send_json(200, {"results": results})


def ensure_api_server_started(
    host: str = "0.0.0.0", port: int = _DEFAULT_CTRL_PORT
) -> Tuple[Optional[ThreadingHTTPServer], Optional[threading.Thread]]:
    """Start the control API server in the background if not already running.

    This is idempotent and safe to call from the Launcher. If the port is
    already in use, a warning is logged and no server is started (assumed to
    be running elsewhere in the container).
    """
    global _api_server, _api_thread

    with _api_lock:
        if _api_server is not None:
            return _api_server, _api_thread

        try:
            server = ThreadingHTTPServer((host, port), _CtrlRequestHandler)
        except OSError as exc:
            warn(f"control API server not started (port {port}): {exc}")
            return None, None

        thread = threading.Thread(
            target=server.serve_forever, name="fluidcr-ctrl-http", daemon=True
        )
        thread.start()

        _api_server = server
        _api_thread = thread

        log(f"control API server listening on {host}:{port}", level="INFO")
        return _api_server, _api_thread


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fluidcr-ctrl",
        description="FluidCR external control CLI (checkpoint / resume).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # checkpoint --------------------------------------------------------------
    p_checkpoint = subparsers.add_parser(
        "checkpoint", help="Trigger checkpoint via SIGUSR1."
    )
    p_checkpoint.add_argument(
        "-p",
        "--pid",
        dest="pids",
        type=int,
        nargs="+",
        help="Target worker PID(s) to signal.",
    )
    p_checkpoint.add_argument(
        "--rank",
        metavar="SPEC",
        help="Ranks to checkpoint/free: 'all' for a full checkpoint, or a comma "
        "list like '1,2,3' for partial migration (those ranks free their GPU; "
        "the rest keep VRAM and continue).",
    )
    p_checkpoint.add_argument(
        "--wait",
        action="store_true",
        help="Block until every signalled worker is parked at its lock, then "
        "check that no process in the container still holds the GPU. Exits "
        "non-zero, with the reason, when a container checkpoint must not be "
        "taken. Only with --pid or --rank all.",
    )

    # resume ------------------------------------------------------------------
    p_resume = subparsers.add_parser(
        "resume", help="Resume from checkpoints by removing lock files."
    )
    p_resume.add_argument(
        "-P",
        "--ppid",
        dest="ppids",
        type=int,
        nargs="+",
        help="Parent PID(s) whose lock files should be removed.",
    )
    p_resume.add_argument(
        "--all",
        action="store_true",
        help="Resume all pending checkpoints under the base directory.",
    )

    # status ------------------------------------------------------------------
    subparsers.add_parser(
        "status",
        help="Print this pod's control-API status snapshot as JSON (same "
        "payload as GET /status).",
    )

    # api-server --------------------------------------------------------------
    p_api = subparsers.add_parser(
        "api-server", help="Run the in-container REST control API server."
    )
    p_api.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind address for the REST server (default: 0.0.0.0).",
    )
    p_api.add_argument(
        "--port",
        type=int,
        default=_DEFAULT_CTRL_PORT,
        help=f"TCP port for the REST server (default: {_DEFAULT_CTRL_PORT}).",
    )

    return parser


def main_cli(argv: Optional[List[str]] = None) -> int:
    """Entry point for the ``fluidcr-ctrl`` console script."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "checkpoint":
        if args.pids and args.rank:
            parser.error("checkpoint: specify either --pid or --rank, not both")
        if args.rank is not None:
            try:
                targets = _parse_rank_spec(args.rank)
            except ValueError as exc:
                parser.error(f"checkpoint: {exc}")
            if args.wait and targets != "all":
                parser.error("checkpoint: --wait works with --pid or --rank all only")
            if targets != "all" and 0 in targets:
                print(
                    "WARNING: rank 0 hosts the rendezvous store; on resume, resume "
                    "rank 0 FIRST (or rely on TCPStore connect-retry)."
                )
            workers = registered_worker_pids()
            results = checkpoint_ranks(targets)
            if args.wait:
                results = await_signalled(workers, results)
            if not results:
                workers = registered_worker_pids()
                print(
                    "No GPU-using workers detected.\n"
                    f"  Registry dir : {_WORKER_REGISTRY_DIR}\n"
                    f"  Registered   : {workers if workers else '(none)'}\n"
                    "  Hint: if Registered is empty, the launcher hasn't "
                    "registered yet -- check that the running wheel knows "
                    "about FLUIDCR_REGISTRY_DIR.  If workers are listed but "
                    "excluded, the worker isn't holding a /dev/nvidia* "
                    "file descriptor open -- inspect with: "
                    "`ls -la /proc/<worker_pid>/fd/ | grep /dev/`."
                )
                return 1
        elif args.pids:
            results = checkpoint_pids(args.pids)
        else:
            parser.error("checkpoint: one of --pid/--rank is required")
        for pid, status in results.items():
            print(f"PID {pid}: {status}")
        if not args.wait:
            return 0
        ok, problems = safe_to_dump(results)
        if ok:
            print("Safe to take the container checkpoint.")
            return 0
        print("Do NOT take the container checkpoint:")
        for line in problems:
            print(f"  {line}")
        return 1

    if args.command == "resume":
        if args.ppids and args.all:
            parser.error("resume: specify either --ppid or --all, not both")
        if not (args.all or args.ppids):
            parser.error("resume: one of --ppid/--all is required")
        # Before any lock is released: a respawned worker that initialises CUDA
        # first would create the HAMi shared region with the checkpoint's limits.
        seed_shared_region()
        if args.all:
            results = resume_all_pending()
            if not results:
                print(f"No pending checkpoint locks under {_BASE_DIR}/*/lock.")
                return 0
            for path, status in results.items():
                print(f"{path}: {status}")
        elif args.ppids:
            ppid_results = resume_ppids(args.ppids)
            for ppid, status in ppid_results.items():
                print(f"PPID {ppid}: {status}")
        return 0

    if args.command == "status":
        print(json.dumps(status_snapshot(), indent=2, sort_keys=True))
        return 0

    if args.command == "api-server":
        server, _thread = ensure_api_server_started(args.host, args.port)
        if server is None:
            return 1
        try:
            # Block forever; serve_forever() is already running in a daemon
            # thread. This just keeps the process alive until interrupted.
            threading.Event().wait()
        except KeyboardInterrupt:
            return 0

    return 1


if __name__ == "__main__":  # pragma: no cover - manual invocation
    raise SystemExit(main_cli())

