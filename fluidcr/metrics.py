"""Prometheus metrics for one pod, served as ``GET /metrics`` by the Launcher.

The stage word of ``GET /status`` is a snapshot of the present; a scraper
that comes by every 15 to 60 s misses most stages, and never learns how long
a persist took. So the Worker records what happened (checkpoints taken,
their duration and size, the time training waited for snapshot copies) in a
counters file next to its stage note, and the Launcher renders that file
together with the current stage in the Prometheus text format.

* **The counters file** is ``metrics.<hostname>.json`` in the checkpoint
  directory. It lives on disk, not in a process, because the Worker exits
  at the end of every migration checkpoint; a new Worker reads the old
  totals first, so the counters keep growing across a park and a resume
  the way Prometheus counters must.
* **The rendering** needs no library: the text format is one line per
  sample, and the Launcher image carries no ``prometheus_client``.

Every recording call swallows errors: metrics never take the training
thread down.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from typing import Any, Callable, Dict, Optional

from fluidcr import status as _status
from fluidcr._config import CHECKPOINT_PATH, log

# Checkpoint kinds, as the ``kind`` label of the checkpoint counters.
KINDS = ("persist", "sync", "migration")

_lock = threading.Lock()
_counters: Optional[Dict[str, Any]] = None
_warned = False


def _defaults() -> Dict[str, Any]:
    return {
        "checkpoints": {kind: 0 for kind in KINDS},
        "checkpoint_seconds": {kind: 0.0 for kind in KINDS},
        "checkpoint_bytes": {kind: 0 for kind in KINDS},
        "persist_copy_wait_seconds": 0.0,
        "persist_write_seconds": 0.0,
        "snapshot_waits": 0,
        "snapshot_wait_seconds": 0.0,
        "last_snapshot_wait_seconds": 0.0,
        "snapshot_issues": 0,
        "snapshot_issue_seconds": 0.0,
        "last_snapshot_issue_seconds": 0.0,
        "last_checkpoint": None,  # kind, step, bytes, seconds, finished_at
        "last_by_kind": {},  # the same record, the most recent one of each kind
        "frequency": None,  # the automatic interval's state (fluidcr.frequency)
        "updated_at": 0.0,
    }


# ---------------------------------------------------------------------------
# The counters file
# ---------------------------------------------------------------------------


def counters_name() -> str:
    """``metrics.<hostname>.json``, unique per pod like the stage note."""
    name = os.environ.get("FLUIDCR_METRICS_NAME", "")
    if name:
        return name
    return f"metrics.{socket.gethostname()}.json"


def counters_path(checkpoint_path: Optional[str] = None) -> str:
    """Where the counters live: next to the checkpoint file and the note."""
    path = checkpoint_path or os.environ.get("FLUIDCR_CHECKPOINT_PATH", "") or CHECKPOINT_PATH
    return os.path.join(os.path.dirname(path), counters_name())


def read_counters(checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    """The counters as a dictionary; the defaults when the file is absent."""
    merged = _defaults()
    try:
        with open(counters_path(checkpoint_path), "r", encoding="utf-8") as fh:
            stored = json.load(fh)
    except (OSError, ValueError):
        return merged
    if not isinstance(stored, dict):
        return merged
    for key, value in stored.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    # A file written before ``last_by_kind`` existed still has its one record.
    last = merged.get("last_checkpoint")
    if not merged["last_by_kind"] and isinstance(last, dict) and last.get("kind") in KINDS:
        merged["last_by_kind"][last["kind"]] = dict(last)
    return merged


def _update(change: Callable[[Dict[str, Any]], None]) -> None:
    """Apply *change* to the counters and write them back. Never raises."""
    global _counters, _warned
    with _lock:
        try:
            if _counters is None:
                _counters = read_counters()
            change(_counters)
            _counters["updated_at"] = time.time()
            _status._write_atomic(counters_path(), _counters)
        except Exception as exc:
            if not _warned:
                _warned = True
                log(f"metrics not written to {counters_path()}: {exc}", level="DEBUG")


def reset() -> None:
    """Forget the in-memory counters; the next record reloads the file (tests)."""
    global _counters
    with _lock:
        _counters = None


# ---------------------------------------------------------------------------
# What the Worker records
# ---------------------------------------------------------------------------


def _record_checkpoint(kind: str, step: int, size: int, seconds: float) -> None:
    def change(c: Dict[str, Any]) -> None:
        c["checkpoints"][kind] += 1
        c["checkpoint_seconds"][kind] += float(seconds)
        c["checkpoint_bytes"][kind] += int(size)
        record = {
            "kind": kind,
            "step": int(step),
            "bytes": int(size),
            "seconds": float(seconds),
            "finished_at": time.time(),
        }
        c["last_checkpoint"] = record
        c["last_by_kind"][kind] = dict(record)

    _update(change)


def record_persist(step: int, size: int, copy_wait: float, write: float, total: float) -> None:
    """A two-phase persist finished: the background write of one snapshot."""

    def change(c: Dict[str, Any]) -> None:
        c["persist_copy_wait_seconds"] += float(copy_wait)
        c["persist_write_seconds"] += float(write)

    _update(change)
    _record_checkpoint("persist", step, size, total)


def record_sync(step: int, size: int, seconds: float) -> None:
    """A synchronous checkpoint finished (the baseline mode, training paused)."""
    _record_checkpoint("sync", step, size, seconds)


def record_migration(step: int, size: int, seconds: float) -> None:
    """The migration checkpoint is written; the Worker is about to release the GPU."""
    _record_checkpoint("migration", step, size, seconds)


def record_snapshot_issue(seconds: float) -> None:
    """A two-phase snapshot was issued; training was stopped for *seconds*.

    The first snapshot of a Worker also allocates the pinned host buffers,
    so it is much longer than the ones after it.
    """

    def change(c: Dict[str, Any]) -> None:
        c["snapshot_issues"] += 1
        c["snapshot_issue_seconds"] += float(seconds)
        c["last_snapshot_issue_seconds"] = float(seconds)

    _update(change)


def record_frequency(state: Dict[str, Any]) -> None:
    """The automatic interval changed; *state* is what a new Worker resumes from."""

    def change(c: Dict[str, Any]) -> None:
        c["frequency"] = dict(state)

    _update(change)


def record_snapshot_wait(seconds: float) -> None:
    """The training thread waited for snapshot copies before an optimizer step."""

    def change(c: Dict[str, Any]) -> None:
        c["snapshot_waits"] += 1
        c["snapshot_wait_seconds"] += float(seconds)
        c["last_snapshot_wait_seconds"] = float(seconds)

    _update(change)


# ---------------------------------------------------------------------------
# What the Launcher serves
# ---------------------------------------------------------------------------


def _escape(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _num(value: Any) -> str:
    if value is None:
        return "0"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    return repr(float(value))


class _Text:
    def __init__(self) -> None:
        self.lines: list = []

    def family(self, name: str, kind: str, help_text: str) -> None:
        self.lines.append(f"# HELP {name} {help_text}")
        self.lines.append(f"# TYPE {name} {kind}")

    def sample(self, name: str, value: Any, **labels: Any) -> None:
        label_text = ""
        if labels:
            label_text = "{" + ",".join(f'{k}="{_escape(v)}"' for k, v in labels.items()) + "}"
        self.lines.append(f"{name}{label_text} {_num(value)}")

    def render(self) -> str:
        return "\n".join(self.lines) + "\n"


def render(snapshot: Dict[str, Any], counters: Optional[Dict[str, Any]] = None) -> str:
    """The metrics page: *snapshot* is ``status_snapshot()``, *counters* the file."""
    c = counters if counters is not None else read_counters()
    out = _Text()

    status = snapshot.get("status") or "Unknown"
    out.family("fluidcr_stage", "gauge", "Checkpoint stage of this pod; 1 for the current stage, 0 for the others.")
    for word in _status.STATUSES:
        out.sample("fluidcr_stage", 1 if word == status else 0, stage=word)
    out.family("fluidcr_stage_age_seconds", "gauge", "Seconds since the worker last wrote its stage note.")
    out.sample("fluidcr_stage_age_seconds", snapshot.get("worker_stage_age_seconds") or 0.0)
    out.family("fluidcr_step", "gauge", "Optimizer steps completed, as of the last stage note.")
    out.sample("fluidcr_step", snapshot.get("worker_step") or 0)
    out.family("fluidcr_workers", "gauge", "Worker processes alive under this launcher.")
    out.sample("fluidcr_workers", len(snapshot.get("workers") or []))
    out.family("fluidcr_gpu_workers", "gauge", "Worker processes holding the GPU.")
    out.sample("fluidcr_gpu_workers", snapshot.get("gpu_workers_alive") or 0)
    out.family("fluidcr_parked", "gauge", "1 while the checkpoint is written and the GPU released (safe to dump).")
    out.sample("fluidcr_parked", 1 if status == "Parked" else 0)

    out.family("fluidcr_checkpoints_total", "counter", "Checkpoints finished, by kind: persist (two-phase, in the background), sync (training paused), migration (park).")
    for kind in KINDS:
        out.sample("fluidcr_checkpoints_total", c["checkpoints"].get(kind, 0), kind=kind)
    out.family("fluidcr_checkpoint_seconds_total", "counter", "Seconds spent writing checkpoints, by kind.")
    for kind in KINDS:
        out.sample("fluidcr_checkpoint_seconds_total", c["checkpoint_seconds"].get(kind, 0.0), kind=kind)
    out.family("fluidcr_checkpoint_bytes_total", "counter", "Bytes of checkpoints written, by kind.")
    for kind in KINDS:
        out.sample("fluidcr_checkpoint_bytes_total", c["checkpoint_bytes"].get(kind, 0), kind=kind)
    out.family("fluidcr_persist_copy_wait_seconds_total", "counter", "Seconds the persist thread waited for the GPU copies before writing.")
    out.sample("fluidcr_persist_copy_wait_seconds_total", c.get("persist_copy_wait_seconds", 0.0))
    out.family("fluidcr_persist_write_seconds_total", "counter", "Seconds the persist thread spent writing the file.")
    out.sample("fluidcr_persist_write_seconds_total", c.get("persist_write_seconds", 0.0))
    out.family("fluidcr_snapshot_issues_total", "counter", "Two-phase snapshots issued.")
    out.sample("fluidcr_snapshot_issues_total", c.get("snapshot_issues", 0))
    out.family("fluidcr_snapshot_issue_seconds_total", "counter", "Seconds training was stopped while snapshots were issued.")
    out.sample("fluidcr_snapshot_issue_seconds_total", c.get("snapshot_issue_seconds", 0.0))
    out.family("fluidcr_last_snapshot_issue_seconds", "gauge", "The most recent snapshot issue time; the first one of a worker includes allocating the buffers.")
    out.sample("fluidcr_last_snapshot_issue_seconds", c.get("last_snapshot_issue_seconds", 0.0))
    out.family("fluidcr_snapshot_waits_total", "counter", "Optimizer steps that waited for snapshot copies.")
    out.sample("fluidcr_snapshot_waits_total", c.get("snapshot_waits", 0))
    out.family("fluidcr_snapshot_wait_seconds_total", "counter", "Seconds training waited for snapshot copies (the two-phase stall).")
    out.sample("fluidcr_snapshot_wait_seconds_total", c.get("snapshot_wait_seconds", 0.0))
    out.family("fluidcr_last_snapshot_wait_seconds", "gauge", "The most recent wait for snapshot copies.")
    out.sample("fluidcr_last_snapshot_wait_seconds", c.get("last_snapshot_wait_seconds", 0.0))

    # One line per kind, so a migration does not hide the last persist; the
    # most recent checkpoint of any kind is the max() over the kinds.
    by_kind = c.get("last_by_kind") or {}
    out.family("fluidcr_last_checkpoint_seconds", "gauge", "Duration of the most recent checkpoint of each kind.")
    for kind in KINDS:
        out.sample("fluidcr_last_checkpoint_seconds", (by_kind.get(kind) or {}).get("seconds", 0.0), kind=kind)
    out.family("fluidcr_last_checkpoint_bytes", "gauge", "Size of the most recent checkpoint of each kind.")
    for kind in KINDS:
        out.sample("fluidcr_last_checkpoint_bytes", (by_kind.get(kind) or {}).get("bytes", 0), kind=kind)
    out.family("fluidcr_last_checkpoint_step", "gauge", "Step of the most recent checkpoint of each kind; work since the highest is lost if the pod dies now.")
    for kind in KINDS:
        out.sample("fluidcr_last_checkpoint_step", (by_kind.get(kind) or {}).get("step", 0), kind=kind)
    out.family("fluidcr_last_checkpoint_timestamp_seconds", "gauge", "Unix time the most recent checkpoint of each kind finished; 0 when none yet.")
    for kind in KINDS:
        out.sample("fluidcr_last_checkpoint_timestamp_seconds", (by_kind.get(kind) or {}).get("finished_at", 0.0), kind=kind)

    freq = c.get("frequency") if isinstance(c.get("frequency"), dict) else {}
    out.family("fluidcr_checkpoint_interval_steps", "gauge", "The two-phase checkpoint interval in steps; the chosen one in auto mode, else the setting; 0 while profiling or when periodic checkpoints are off.")
    if freq.get("interval"):
        out.sample("fluidcr_checkpoint_interval_steps", int(freq["interval"]))
    else:
        setting = os.environ.get("FLUIDCR_CHECKPOINT_INTERVAL", "0").strip().lower()
        out.sample("fluidcr_checkpoint_interval_steps", int(setting) if setting.isdigit() else 0)
    out.family("fluidcr_checkpoint_overhead_ratio", "gauge", "Training time lost to checkpointing over the policy's window, as a fraction (auto mode).")
    out.sample("fluidcr_checkpoint_overhead_ratio", float(freq.get("overhead") or 0.0))
    out.family("fluidcr_checkpoint_interval_changes_total", "counter", "Times the automatic interval was set, by reason.")
    from fluidcr import frequency as _frequency

    for reason in _frequency.REASONS:
        out.sample("fluidcr_checkpoint_interval_changes_total", int((freq.get("changes") or {}).get(reason, 0)), reason=reason)

    out.family("fluidcr_info", "gauge", "Checkpoint settings of this pod.")
    out.sample(
        "fluidcr_info",
        1,
        mode=os.environ.get("FLUIDCR_CHECKPOINT_MODE", "two-phase"),
        interval=os.environ.get("FLUIDCR_CHECKPOINT_INTERVAL", "0") or "0",
        snapshot_device=os.environ.get("FLUIDCR_SNAPSHOT_DEVICE", "cpu"),
        launcher_stage=snapshot.get("launcher_stage") or "",
    )
    return out.render()
