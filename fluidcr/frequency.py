"""
fluidcr.frequency -- Choose and adapt the two-phase checkpoint interval.

``FLUIDCR_CHECKPOINT_INTERVAL=N`` checkpoints every N steps, and N is a guess
made when the manifest is written. The right N depends on the step time, the
checkpoint size and the storage speed, and it changes when another job shares
the storage. This module lets the payload choose N itself, the way CheckFreq
(Mohan, Phanishayee, Chidambaram, FAST 2021) does with its systematic online
profiling and adaptive rate tuning, when the interval is set to ``auto``.

Two conditions give the interval k, in steps. Let t_step be the time of one
training step, t_stall the time the training thread loses per checkpoint
(issuing the snapshot, waiting for its copies, waiting for a previous
persist) and t_persist the background write:

* amortisation: ``t_stall / (k * t_step) <= p``, so the loop loses at most
  the fraction p (``FLUIDCR_CHECKPOINT_OVERHEAD``, 0.05 by default);
* one in flight: ``k * t_step >= MARGIN * (t_stall + t_persist)``, so the
  next snapshot is never due before the previous persist has finished.

k is the larger of the two, rounded up and clamped to
``FLUIDCR_CHECKPOINT_INTERVAL_MIN`` and ``_MAX``.

**Profiling.** The step hook feeds the time between consecutive steps; the
first ``WARMUP_STEPS`` are discarded (compilation, cache warm-up). At
``PROFILE_STEP`` one checkpoint is taken on purpose. Its persist gives a
provisional interval, but its stall is not representative (the first snapshot
allocates the pinned buffers), so the interval is taken from the second
checkpoint and that is the end of profiling.

**Adapting.** Every finished checkpoint appends a record to a window of the
last ``WINDOW`` checkpoints: its stall, its persist time, and the steps and
wall time since the previous checkpoint. From the window the observed
overhead is the summed stall over the summed wall time. The interval grows,
at most twofold per change, when the observed overhead is above p or the
mean persist is longer than ``PERSIST_SHARE`` of the interval's wall time.
It shrinks, at most by half, only when every record of a full window alone
asks for a shorter interval, so one fast persist does not pull the next
checkpoint into a stall.

**Across a migration.** The Worker exits at every migration checkpoint, so
the interval and the window are written into the counters file
(``fluidcr.metrics``) at every change, and a new Worker starts from them
instead of profiling again.

Every call here swallows its own errors: the policy must never take the
training thread or the persist thread down.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from fluidcr._config import log, warn

# ---------------------------------------------------------------------------
# Settings, read once at import. Tests override the module attributes.
# ---------------------------------------------------------------------------

AUTO: bool = os.environ.get("FLUIDCR_CHECKPOINT_INTERVAL", "0").strip().lower() == "auto"
OVERHEAD: float = float(os.environ.get("FLUIDCR_CHECKPOINT_OVERHEAD", "0.05") or 0.05)
MIN_INTERVAL: int = int(os.environ.get("FLUIDCR_CHECKPOINT_INTERVAL_MIN", "1") or 1)
MAX_INTERVAL: int = int(os.environ.get("FLUIDCR_CHECKPOINT_INTERVAL_MAX", "1000") or 1000)
PROFILE_STEP: int = int(os.environ.get("FLUIDCR_CHECKPOINT_PROFILE_STEP", "50") or 50)
WARMUP_STEPS: int = int(os.environ.get("FLUIDCR_CHECKPOINT_WARMUP_STEPS", "20") or 20)
WINDOW: int = int(os.environ.get("FLUIDCR_CHECKPOINT_WINDOW", "5") or 5)
MARGIN: float = float(os.environ.get("FLUIDCR_CHECKPOINT_MARGIN", "1.2") or 1.2)
PERSIST_SHARE: float = 0.8

# Why the interval last changed; the label of the change counter.
REASONS = ("profiling", "profiled", "overhead", "persist", "relaxed", "restored")

# ---------------------------------------------------------------------------
# The arithmetic
# ---------------------------------------------------------------------------


def bounds(step_s: float, stall_s: float, persist_s: float, overhead: Optional[float] = None,
           margin: Optional[float] = None) -> Tuple[int, int]:
    """The two bounds on the interval: (amortisation, one in flight), in steps."""
    p = OVERHEAD if overhead is None else overhead
    m = MARGIN if margin is None else margin
    step_s = max(float(step_s), 1e-6)
    amortisation = math.ceil(max(float(stall_s), 0.0) / (p * step_s)) if p > 0 else 1
    in_flight = math.ceil(m * (max(float(stall_s), 0.0) + max(float(persist_s), 0.0)) / step_s)
    return max(amortisation, 1), max(in_flight, 1)


def compute_interval(step_s: float, stall_s: float, persist_s: float, overhead: Optional[float] = None,
                     margin: Optional[float] = None) -> int:
    """The interval: the larger bound, clamped to the operator's limits."""
    amortisation, in_flight = bounds(step_s, stall_s, persist_s, overhead, margin)
    return _clamp(max(amortisation, in_flight))


def _clamp(k: int) -> int:
    return max(MIN_INTERVAL, min(MAX_INTERVAL, int(k)))


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_interval: Optional[int] = None
_reason: str = ""
_last_checkpoint_step: int = -1
_window: List[Dict[str, Any]] = []
_open: Optional[Dict[str, Any]] = None   # the checkpoint whose persist is in flight
_steps_since: int = 0                    # steps counted since the last checkpoint
_wall_since: float = 0.0                 # seconds they took
_last_step_at: Optional[float] = None
_changes: Dict[str, int] = {}
_overhead_observed: float = 0.0
_loaded = False


def reset() -> None:
    """Forget everything (tests)."""
    global _interval, _reason, _last_checkpoint_step, _window, _open
    global _steps_since, _wall_since, _last_step_at, _changes, _overhead_observed, _loaded
    with _lock:
        _interval = None
        _reason = ""
        _last_checkpoint_step = -1
        _window = []
        _open = None
        _steps_since = 0
        _wall_since = 0.0
        _last_step_at = None
        _changes = {}
        _overhead_observed = 0.0
        _loaded = False


def active() -> bool:
    return AUTO


def interval() -> Optional[int]:
    """The current interval in steps, None while profiling."""
    return _interval


def stats() -> Dict[str, Any]:
    """What the status note and the metrics page show."""
    with _lock:
        return {
            "interval": _interval,
            "reason": _reason,
            "overhead": round(_overhead_observed, 5),
            "last_checkpoint_step": _last_checkpoint_step,
            "window": len(_window),
            "changes": dict(_changes),
        }


def note_suffix() -> str:
    """Appended to the persist note's detail, for ``fluidcr-ctrl status --short``."""
    if not AUTO or _interval is None:
        return "; interval auto (profiling)" if AUTO else ""
    return f"; interval {_interval} (overhead {_overhead_observed * 100:.1f} %)"


# ---------------------------------------------------------------------------
# What the training thread reports
# ---------------------------------------------------------------------------


def observe_step(step: int, duration: Optional[float] = None) -> None:
    """One optimizer step completed; *duration* is measured here when not given."""
    global _steps_since, _wall_since, _last_step_at
    if not AUTO:
        return
    try:
        now = time.perf_counter()
        if duration is None:
            duration = 0.0 if _last_step_at is None else now - _last_step_at
        _last_step_at = now
        _ensure_loaded()
        if step <= WARMUP_STEPS or duration <= 0:
            return
        with _lock:
            _steps_since += 1
            _wall_since += float(duration)
    except Exception as exc:  # never into the training loop
        warn(f"checkpoint frequency: observe_step failed: {exc}")


def due(step: int) -> bool:
    """Is a checkpoint due at this step boundary?"""
    global _last_checkpoint_step
    if not AUTO:
        return False
    try:
        _ensure_loaded()
        with _lock:
            if _last_checkpoint_step > step:
                # Restored state from a later step than the one the training
                # resumed at: treat the resume point as the last checkpoint.
                _last_checkpoint_step = step
                return False
            if step == _last_checkpoint_step:
                return False
            if _interval is None:
                # Profiling: the first checkpoint, then wait for its persist.
                return _open is None and _last_checkpoint_step < 0 and step >= PROFILE_STEP
            return step >= _last_checkpoint_step + _interval
    except Exception as exc:
        warn(f"checkpoint frequency: due failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# What the two-phase module reports
# ---------------------------------------------------------------------------


def begin_checkpoint(step: int, previous_wait: float, issue: float) -> None:
    """A snapshot was issued at *step*; the training thread lost *previous_wait* + *issue*."""
    global _open, _steps_since, _wall_since, _last_checkpoint_step
    if not AUTO:
        return
    with _lock:
        _open = {
            "step": int(step),
            "steps": _steps_since,
            "wall": _wall_since,
            "stall": float(previous_wait) + float(issue),
            "persist": 0.0,
        }
        _steps_since = 0
        _wall_since = 0.0
        _last_checkpoint_step = int(step)


def copy_wait(seconds: float) -> None:
    """The training thread waited for the snapshot copies before the next step."""
    if not AUTO:
        return
    with _lock:
        if _open is not None:
            _open["stall"] += float(seconds)
        elif _window:
            _window[-1]["stall"] += float(seconds)


def finish_checkpoint(step: int, persist_seconds: float) -> None:
    """The persist of the checkpoint taken at *step* finished."""
    global _open
    if not AUTO:
        return
    try:
        with _lock:
            record = _open
            _open = None
            if record is None or record["step"] != int(step):
                return
            record["persist"] = float(persist_seconds)
            if record["steps"] <= 0 or record["wall"] <= 0:
                return
            record["step_s"] = (record["wall"] - min(record["stall"], record["wall"])) / record["steps"]
            _window.append(record)
            del _window[:-WINDOW]
            changed = _recompute()
        _publish()
        if changed:
            log(changed)
    except Exception as exc:
        warn(f"checkpoint frequency: finish_checkpoint failed: {exc}")


# ---------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------


def _record_interval(record: Dict[str, Any]) -> int:
    return compute_interval(record["step_s"], record["stall"], record["persist"])


def _window_summary() -> Dict[str, float]:
    steps = sum(r["steps"] for r in _window)
    wall = sum(r["wall"] for r in _window)
    stall = sum(r["stall"] for r in _window)
    persist = sum(r["persist"] for r in _window)
    n = len(_window)
    return {
        "step_s": (wall - min(stall, wall)) / steps if steps else 0.0,
        "stall_s": stall / n if n else 0.0,
        "persist_s": persist / n if n else 0.0,
        "overhead": stall / wall if wall else 0.0,
    }


def _recompute() -> Optional[str]:
    """Called under the lock with a new record in the window; returns the log line of a change."""
    global _interval, _reason, _overhead_observed, _window
    latest = _window[-1]
    if _interval is None or _reason == "profiling":
        # The first checkpoint's stall includes the buffer allocation; it
        # gives a provisional interval only. The second one is the profile.
        reason = "profiling" if _interval is None else "profiled"
        if reason == "profiled":
            _window = [latest]
            new = _record_interval(latest)
        else:
            # Only the persist is trusted from the first checkpoint; its
            # stall would ask for an interval far too long at a small p.
            new = _clamp(bounds(latest["step_s"], 0.0, latest["persist"])[1])
        summary = _window_summary()
        _overhead_observed = summary["overhead"]
        return _set(new, reason, summary)

    summary = _window_summary()
    _overhead_observed = summary["overhead"]
    candidate = compute_interval(summary["step_s"], summary["stall_s"], summary["persist_s"])
    current = _interval
    interval_wall = current * summary["step_s"]
    if candidate > current:
        too_slow = summary["persist_s"] > PERSIST_SHARE * interval_wall
        if summary["overhead"] > OVERHEAD or too_slow:
            new = _clamp(min(candidate, 2 * current))
            if new != current:
                return _set(new, "overhead" if summary["overhead"] > OVERHEAD else "persist", summary)
    elif candidate < current and len(_window) >= WINDOW:
        if all(_record_interval(r) < current for r in _window):
            new = _clamp(max(candidate, math.ceil(current / 2)))
            if new != current:
                return _set(new, "relaxed", summary)
    return None


def _set(new: int, reason: str, summary: Dict[str, float]) -> str:
    global _interval, _reason
    amortisation, in_flight = bounds(summary["step_s"], summary["stall_s"], summary["persist_s"])
    old = _interval
    _interval = new
    _reason = reason
    _changes[reason] = _changes.get(reason, 0) + 1
    return (
        f"Checkpoint interval {new} steps ({reason}"
        + (f", was {old}" if old is not None and old != new else "")
        + f"): step {summary['step_s']:.3f} s, stall {summary['stall_s']:.3f} s, "
        f"persist {summary['persist_s']:.1f} s, overhead {summary['overhead'] * 100:.2f} % "
        f"(bounds: amortisation {amortisation}, one in flight {in_flight})"
    )


# ---------------------------------------------------------------------------
# Across workers: the counters file and the stage note
# ---------------------------------------------------------------------------


def _state() -> Dict[str, Any]:
    return {
        "interval": _interval,
        "reason": _reason,
        "overhead": _overhead_observed,
        "last_checkpoint_step": _last_checkpoint_step,
        "window": [dict(r) for r in _window],
        "changes": dict(_changes),
    }


def _publish() -> None:
    """Write the state to the counters file and the stage note. Never raises."""
    try:
        from fluidcr import metrics as _metrics
        from fluidcr import status as _status

        with _lock:
            state = _state()
        _metrics.record_frequency(state)
        _status.set_extra("frequency", {
            "interval": state["interval"],
            "reason": state["reason"],
            "overhead": round(state["overhead"], 5),
        })
    except Exception as exc:
        warn(f"checkpoint frequency: state not published: {exc}")


def _ensure_loaded() -> None:
    """A new Worker starts from the interval the previous one chose."""
    global _loaded, _interval, _reason, _last_checkpoint_step, _window, _changes, _overhead_observed
    if _loaded:
        return
    _loaded = True
    try:
        from fluidcr import metrics as _metrics

        stored = _metrics.read_counters().get("frequency")
    except Exception:
        stored = None
    if not isinstance(stored, dict) or not stored.get("interval"):
        return
    with _lock:
        _interval = int(stored["interval"])
        _reason = "restored"
        _last_checkpoint_step = int(stored.get("last_checkpoint_step") or -1)
        _window = [dict(r) for r in stored.get("window") or [] if isinstance(r, dict)][-WINDOW:]
        _changes = dict(stored.get("changes") or {})
        _changes["restored"] = _changes.get("restored", 0) + 1
        _overhead_observed = float(stored.get("overhead") or 0.0)
    _publish()
    log(f"Checkpoint interval {_interval} steps (restored from the counters file)")
