# Multi-Rank Partial Migration (Manifest-Driven) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Repo rule:** Per `.claude/rules.md`, commits are left to the user. The `git commit` steps below are suggested commands to run manually, not autonomous actions.

**Goal:** Free an arbitrary set of K ranks' GPUs at once (survivors keep VRAM), unifying full checkpoint and partial migration behind one command (`fluidcr-ctrl checkpoint --rank <all|list>`) and one signal (SIGUSR1), with the target set declared in a shared manifest file to eliminate the multi-target signalling race.

**Architecture:** Every rank still `all_reduce(MAX)`es a 1-bit "coordinate now" trigger at the optimizer-step boundary (the lockstep barrier). When it fires, each rank reads a shared JSON manifest (`<BASE_DIR>/migration-manifest.json`) listing the target ranks and decides its role by set membership: target → save+free+exit; survivor → pause+rebuild. Full checkpoint is the emergent case where the target set covers the whole world. The single-target MVP's survivor pause/rebuild, launcher resume loop, and rendezvous are reused unchanged.

**Tech Stack:** Python, PyTorch (`torch.distributed`, DDP), pytest, gloo backend for CPU unit tests, JSON manifest on the shared PVC.

**Spec:** [docs/superpowers/specs/2026-07-02-multi-rank-partial-migration-design.md](../specs/2026-07-02-multi-rank-partial-migration-design.md)

---

## File Structure

- `fluidcr/distributed.py` (modify) — add manifest helpers: `_base_dir()`, `manifest_path()`, `write_manifest()`, `read_migration_targets()`, `rank_is_target()`, `is_full()`. Existing pause/park/rebuild code is unchanged.
- `fluidcr/__init__.py` (modify) — collapse to the single SIGUSR1 trigger flag: remove `_migrate_requested`, `request_migrate`, `migrate_requested`, `local_migration_intent`, `_sigusr2_handler` and its registration; simplify `clear_migration_flags` to the checkpoint flag only.
- `fluidcr/backends/pytorch.py` (modify) — rewrite `_maybe_coordinated_checkpoint` to trigger→read-manifest→diverge; remove `_coordinate_migration_mode`; drop the SIGUSR2 re-registration in `_apply_patches`.
- `fluidcr/ctrl.py` (modify) — add `_parse_rank_spec()` + `checkpoint_ranks()`; `checkpoint --rank` CLI (replaces `--all`); remove the `migrate` subcommand/`migrate_local`/`POST /migrate`; `resume_all_pending` also removes the manifest; `POST /checkpoint` gains a `ranks` field.
- `tests/test_partial_migration.py` (modify) — replace intent-code/SIGUSR2 tests with manifest + membership + role-divergence tests.
- `tests/test_coordinated_checkpoint.py` (modify only if it references the removed symbols) — keep Phase 1 full-path coverage green.
- `launcher.py` — no change.

---

## Task 1: Manifest helpers in `fluidcr/distributed.py`

**Files:**
- Modify: `fluidcr/distributed.py` (add helpers after the imports at the top, before `record_ddp`)
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_partial_migration.py` (keep the existing `import os, sys` header if present; otherwise add it):

```python
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_manifest_roundtrip_list(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import distributed as d

    assert d.manifest_path() == str(tmp_path / "migration-manifest.json")
    d.write_manifest([1, 2, 3])
    assert d.read_migration_targets() == [1, 2, 3]


def test_manifest_roundtrip_all(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import distributed as d

    d.write_manifest("all")
    assert d.read_migration_targets() == "all"


def test_manifest_missing_defaults_to_all(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import distributed as d

    # no file written
    assert d.read_migration_targets() == "all"


def test_base_dir_falls_back_to_checkpoint_path(tmp_path, monkeypatch):
    monkeypatch.delenv("FLUIDCR_CHECKPOINT_DIR", raising=False)
    monkeypatch.setenv(
        "FLUIDCR_CHECKPOINT_PATH", str(tmp_path / "rank0" / "latest.pt")
    )
    from fluidcr import distributed as d

    assert d._base_dir() == str(tmp_path)


def test_rank_is_target_and_is_full():
    from fluidcr import distributed as d

    assert d.rank_is_target(2, [1, 2, 3]) is True
    assert d.rank_is_target(0, [1, 2, 3]) is False
    assert d.rank_is_target(7, "all") is True

    assert d.is_full("all", 4) is True
    assert d.is_full([0, 1, 2, 3], 4) is True       # explicit enumeration == full
    assert d.is_full([1, 2], 4) is False
    # out-of-range ranks are ignored when judging fullness
    assert d.is_full([0, 1, 2, 3, 9], 4) is True
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py -k "manifest or base_dir or rank_is_target" -v`
Expected: FAIL — `AttributeError: module 'fluidcr.distributed' has no attribute 'manifest_path'`

- [ ] **Step 3: Add the helpers to `fluidcr/distributed.py`**

At the top of `fluidcr/distributed.py`, extend the imports and add the helpers. The current header is:

```python
"""Survivor-side helpers for partial migration (pause + NCCL/DDP rebuild)."""

import os
import time
import weakref
from typing import Any, List, Tuple
```

Change it to:

```python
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
    ckpt = os.environ.get("FLUIDCR_CHECKPOINT_PATH", "/checkpoint/latest.pt")
    return os.path.dirname(os.path.dirname(ckpt))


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
        return [int(r) for r in t]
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
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/test_partial_migration.py -k "manifest or base_dir or rank_is_target" -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit (suggested — user runs)**

```bash
git add fluidcr/distributed.py tests/test_partial_migration.py
git commit -m "feat(distributed): shared migration manifest helpers"
```

---

## Task 2: Collapse worker to a single SIGUSR1 trigger flag

**Files:**
- Modify: `fluidcr/__init__.py` (lines 476-507: the migrate flag block, `clear_migration_flags`, `local_migration_intent`; lines 593-618: `_sigusr2_handler` and its registration)
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_partial_migration.py`:

```python
def test_single_trigger_flag_lifecycle():
    import fluidcr

    fluidcr.clear_migration_flags()
    assert fluidcr.checkpoint_requested() is False

    fluidcr.request_checkpoint()
    assert fluidcr.checkpoint_requested() is True

    fluidcr.clear_migration_flags()
    assert fluidcr.checkpoint_requested() is False


def test_sigusr2_machinery_removed():
    import fluidcr

    # The two-signal / intent-code machinery is gone; only the SIGUSR1 trigger
    # remains.
    for name in (
        "_sigusr2_handler",
        "request_migrate",
        "migrate_requested",
        "local_migration_intent",
    ):
        assert not hasattr(fluidcr, name), f"{name} should be removed"
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py -k "single_trigger or sigusr2_machinery" -v`
Expected: FAIL — `test_sigusr2_machinery_removed` fails because `_sigusr2_handler` still exists.

- [ ] **Step 3: Remove the migrate flag block and `local_migration_intent`**

In `fluidcr/__init__.py`, delete the block currently at lines 476-507 (from the
`# Partial-migration target flag (set by SIGUSR2)...` comment through the end of
`local_migration_intent`) and replace it with a simplified `clear_migration_flags`:

```python
def clear_migration_flags() -> None:
    """Reset the coordination trigger after a coordinated action completes.

    Called by a survivor after it rebuilds so the trigger does not immediately
    re-fire on the next optimizer step.
    """
    _checkpoint_requested.clear()
```

(The `_checkpoint_requested` Event, `request_checkpoint`, and `checkpoint_requested`
at lines 463-473 stay exactly as they are — they are the single trigger.)

- [ ] **Step 4: Remove the SIGUSR2 handler and its registration**

In `fluidcr/__init__.py`, delete the entire block at lines 593-618 — the
`_sigusr2_handler` function and the trailing:

```python
if hasattr(signal, "SIGUSR2"):
    signal.signal(signal.SIGUSR2, _sigusr2_handler)
```

Leave the SIGUSR1 handler and its registration (lines 557-590) untouched.

- [ ] **Step 5: Run to verify it passes**

Run: `python -m pytest tests/test_partial_migration.py -k "single_trigger or sigusr2_machinery" -v`
Expected: PASS (2 tests)

- [ ] **Step 6: Commit (suggested — user runs)**

```bash
git add fluidcr/__init__.py tests/test_partial_migration.py
git commit -m "refactor(distributed): collapse to a single SIGUSR1 trigger flag"
```

---

## Task 3: Rewrite the step-boundary coordination (manifest-driven divergence)

**Files:**
- Modify: `fluidcr/backends/pytorch.py` (`_coordinate_migration_mode` lines 446-457 — remove; `_maybe_coordinated_checkpoint` lines 460-503 — rewrite; `_apply_patches` SIGUSR2 re-registration lines 570-575 — remove)
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing test (role divergence, mocked `torch.distributed`)**

> **Environment note:** the repo's existing distributed tests use `torch.multiprocessing.spawn` + gloo, whose TCPStore rendezvous hangs in some CI/sandbox environments. This test instead mocks `torch.distributed` so the role-divergence logic is verified single-process and deterministically (no networking). The trigger collective `_coordinate_checkpoint_request` is patched to simulate "pending" — that collective itself is unchanged from Phase 1 and is covered by the gloo integration tests.

Add to `tests/test_partial_migration.py` (the top-of-file `import torch` / `import torch.distributed as dist` already exist):

```python
def test_role_divergence_from_manifest(tmp_path, monkeypatch):
    import fluidcr
    from fluidcr.backends import pytorch as be
    from fluidcr import distributed as d

    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    d.write_manifest([1, 2])

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    # Simulate the all_reduce(MAX) trigger returning "pending" on every rank.
    monkeypatch.setattr(be, "_coordinate_checkpoint_request", lambda device, requested: True)

    class _Opt:
        param_groups = [{"params": [torch.zeros(1)]}]

    def _role_for(rank):
        calls = {"target": 0, "survivor": 0}
        monkeypatch.setattr(dist, "get_rank", lambda: rank)
        monkeypatch.setattr(
            fluidcr, "perform_checkpoint_and_exit",
            lambda *a, **k: calls.__setitem__("target", calls["target"] + 1),
        )
        monkeypatch.setattr(
            d, "survivor_pause_and_rebuild",
            lambda *a, **k: calls.__setitem__("survivor", calls["survivor"] + 1),
        )
        be._maybe_coordinated_checkpoint(_Opt())
        return (calls["target"], calls["survivor"])

    # manifest names ranks 1,2 -> target path; ranks 0,3 -> survivor path
    assert _role_for(1) == (1, 0)
    assert _role_for(2) == (1, 0)
    assert _role_for(0) == (0, 1)
    assert _role_for(3) == (0, 1)


def test_no_action_when_trigger_absent(tmp_path, monkeypatch):
    import fluidcr
    from fluidcr.backends import pytorch as be
    from fluidcr import distributed as d

    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    # Trigger did NOT fire: all_reduce(MAX) returns not-pending.
    monkeypatch.setattr(be, "_coordinate_checkpoint_request", lambda device, requested: False)

    n = {"calls": 0}
    monkeypatch.setattr(fluidcr, "perform_checkpoint_and_exit",
                        lambda *a, **k: n.__setitem__("calls", n["calls"] + 1))
    monkeypatch.setattr(d, "survivor_pause_and_rebuild",
                        lambda *a, **k: n.__setitem__("calls", n["calls"] + 1))

    class _Opt:
        param_groups = [{"params": [torch.zeros(1)]}]

    be._maybe_coordinated_checkpoint(_Opt())
    assert n["calls"] == 0
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py -k "role_divergence or no_action_when_trigger" -v`
Expected: FAIL — the current `_maybe_coordinated_checkpoint` uses `local_migration_intent` (removed in Task 2) and patches `be._coordinate_checkpoint_request`, which the old body does not call, so roles never diverge.

- [ ] **Step 3: Remove `_coordinate_migration_mode`**

In `fluidcr/backends/pytorch.py`, delete the whole `_coordinate_migration_mode`
function (lines 446-457). Keep `_coordinate_checkpoint_request` (lines 427-443) —
it is the trigger collective.

- [ ] **Step 4: Rewrite `_maybe_coordinated_checkpoint`**

Replace the body of `_maybe_coordinated_checkpoint` (lines 460-503) with:

```python
def _maybe_coordinated_checkpoint(opt: Any) -> None:
    """At each optimizer-step boundary, coordinate a manifest-driven action.

    Runs every step in distributed mode (the collective must be issued by every
    rank in lockstep). One tiny ``all_reduce(MAX)`` propagates the "coordinate
    now" trigger; when it fires, every rank reads the shared manifest and diverges
    by role:
      * target rank  -> save, free GPU, exit(99)   (full checkpoint if all ranks
                                                     are targets)
      * survivor     -> pause, keep VRAM, rebuild NCCL + DDP
    The manifest (not the signal) decides roles, so any number of targets is
    handled without a signalling race.
    """
    import fluidcr

    if not fluidcr.distributed_checkpoint_enabled():
        return

    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return

    device = _device_for_optimizer(opt)
    try:
        pending = _coordinate_checkpoint_request(device, fluidcr.checkpoint_requested())
    except Exception as exc:
        warn(f"checkpoint coordination all-reduce failed: {exc}")
        return

    if not pending:
        return

    from fluidcr.distributed import (
        is_full,
        rank_is_target,
        read_migration_targets,
        survivor_pause_and_rebuild,
    )

    targets = read_migration_targets()
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if rank_is_target(rank, targets):
        if is_full(targets, world_size):
            log("Coordinated full checkpoint: this rank saves and exits.")
        else:
            log(f"Partial migration: rank {rank} is a target -- save, free GPU, exit.")
        fluidcr.perform_checkpoint_and_exit(_active_backend_for_exit())
        return

    log(f"Partial migration: rank {rank} is a survivor -- pause and rebuild NCCL.")
    survivor_pause_and_rebuild()
```

- [ ] **Step 5: Remove the SIGUSR2 re-registration in `_apply_patches`**

In `fluidcr/backends/pytorch.py`, in the signal re-install block (lines 567-577),
delete the SIGUSR2 import and re-install so it reads:

```python
    try:
        import signal as _signal
        from fluidcr import _sigusr1_handler as _fluidcr_handler  # noqa: WPS433

        if hasattr(_signal, "SIGUSR1"):
            _signal.signal(_signal.SIGUSR1, _fluidcr_handler)
    except Exception as exc:  # pragma: no cover - defensive
        log(f"Could not re-install signal handlers: {exc}", level="DEBUG")
```

- [ ] **Step 6: Run to verify it passes**

Run: `python -m pytest tests/test_partial_migration.py -k "role_divergence or no_action_when_trigger" -v`
Expected: PASS (2 tests)

- [ ] **Step 7: Static-check Phase 1 compatibility (gloo suite runs on a gloo-capable host)**

The trigger collective `_coordinate_checkpoint_request` is unchanged, so the Phase 1
full path is preserved. `tests/test_coordinated_checkpoint.py` uses `mp.spawn` + gloo,
which does not run in the sandbox — do NOT block on it here. Instead confirm nothing
in it references a removed symbol:

Run: `grep -n "local_migration_intent\|_coordinate_migration_mode" tests/test_coordinated_checkpoint.py fluidcr/backends/pytorch.py`
Expected: no matches (the removed symbols are gone and nothing still imports them).
Flag to the human that `tests/test_coordinated_checkpoint.py` must be run on a
gloo-capable host to confirm the full-path integration.

- [ ] **Step 8: Commit (suggested — user runs)**

```bash
git add fluidcr/backends/pytorch.py tests/test_partial_migration.py
git commit -m "feat(distributed): manifest-driven role divergence at step boundary"
```

---

## Task 4: ctrl `checkpoint --rank` writes the manifest + signals

**Files:**
- Modify: `fluidcr/ctrl.py` (add `_parse_rank_spec`/`checkpoint_ranks` near `checkpoint_all_gpu` line 307; remove `migrate_local` lines 288-304; `resume_all_pending` lines 386-409; `_build_parser` lines 549-570; `main_cli` checkpoint branch lines 614-641; `do_POST`/`_handle_checkpoint` lines 440-476)
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_partial_migration.py`:

```python
def test_parse_rank_spec():
    from fluidcr import ctrl

    assert ctrl._parse_rank_spec("all") == "all"
    assert ctrl._parse_rank_spec("ALL") == "all"
    assert ctrl._parse_rank_spec("1,2,3") == [1, 2, 3]
    import pytest
    with pytest.raises(ValueError):
        ctrl._parse_rank_spec("")


def test_checkpoint_ranks_writes_manifest_and_signals(tmp_path, monkeypatch):
    import signal as _signal
    from fluidcr import ctrl
    from fluidcr import distributed as d

    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    sent = []
    monkeypatch.setattr(ctrl, "registered_worker_pids", lambda: {111: 222})
    monkeypatch.setattr(ctrl, "_pid_uses_gpu", lambda pid: True)
    monkeypatch.setattr(ctrl.os, "kill", lambda pid, sig: sent.append((pid, sig)))

    results = ctrl.checkpoint_ranks([1, 2])

    assert d.read_migration_targets() == [1, 2]      # manifest written
    assert sent == [(222, _signal.SIGUSR1)]          # trigger is SIGUSR1
    assert results[222] == "checkpoint-signalled"


def test_resume_all_removes_manifest(tmp_path, monkeypatch):
    from fluidcr import ctrl
    from fluidcr import distributed as d

    monkeypatch.setattr(ctrl, "_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))

    (tmp_path / "rank0").mkdir()
    (tmp_path / "rank1").mkdir()
    (tmp_path / "rank0" / "lock").write_text("1")
    (tmp_path / "rank1" / "pause-lock").write_text("2")
    d.write_manifest([1])

    ctrl.resume_all_pending()
    assert not (tmp_path / "rank0" / "lock").exists()
    assert not (tmp_path / "rank1" / "pause-lock").exists()
    assert not os.path.exists(d.manifest_path())


def test_migrate_command_removed():
    from fluidcr import ctrl

    assert not hasattr(ctrl, "migrate_local")
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py -k "parse_rank or checkpoint_ranks or removes_manifest or migrate_command" -v`
Expected: FAIL — `AttributeError: module 'fluidcr.ctrl' has no attribute '_parse_rank_spec'`

- [ ] **Step 3: Replace `migrate_local` with `_parse_rank_spec` + `checkpoint_ranks`**

In `fluidcr/ctrl.py`, delete `migrate_local` (lines 288-304) and add in its place:

```python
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

    ``targets`` is the ``"all"`` sentinel or a list of rank ints. Writes the shared
    manifest first (so every rank observes it), then sends SIGUSR1 to the local GPU
    worker(s) as the trigger. The signal need only reach one pod -- ``all_reduce``
    propagates "pending" to the whole world and the manifest decides roles.
    """
    from fluidcr.distributed import write_manifest

    write_manifest(targets)
    workers = registered_worker_pids()
    results: Dict[int, str] = {}
    for _launcher_pid, worker_pid in workers.items():
        if not _pid_uses_gpu(worker_pid):
            results[worker_pid] = "skipped-no-gpu"
            continue
        try:
            os.kill(worker_pid, signal.SIGUSR1)
            results[worker_pid] = "checkpoint-signalled"
        except ProcessLookupError:
            results[worker_pid] = "gone"
    return results
```

- [ ] **Step 4: Extend `resume_all_pending` to remove the manifest**

In `fluidcr/ctrl.py`, replace the body of `resume_all_pending` (lines 386-409) with:

```python
def resume_all_pending() -> Dict[str, str]:
    """Remove every pending lock, pause-lock, and the migration manifest.

    Works for any lock-dir naming convention. In distributed mode with shared
    checkpoint storage, one call from any pod unblocks the whole world: each
    launcher polls its own ``lock``, survivors poll their ``pause-lock``, and the
    manifest is cleared so a stale target set cannot leak into a later round.

    Returns a mapping of removed path -> status.
    """
    from fluidcr.distributed import manifest_path

    results: Dict[str, str] = {}
    patterns = [
        os.path.join(_BASE_DIR, "*", "lock"),
        os.path.join(_BASE_DIR, "*", "pause-lock"),
    ]
    paths = []
    for pattern in patterns:
        paths.extend(sorted(glob.glob(pattern)))
    paths.append(manifest_path())
    for path in paths:
        try:
            os.remove(path)
            results[path] = "removed"
        except FileNotFoundError:
            results[path] = "already-gone"
    return results
```

- [ ] **Step 5: Run to verify the function-level tests pass**

Run: `python -m pytest tests/test_partial_migration.py -k "parse_rank or checkpoint_ranks or removes_manifest or migrate_command" -v`
Expected: PASS (4 tests)

- [ ] **Step 6: Swap the CLI `--all` flag for `--rank` and drop the `migrate` subcommand**

In `fluidcr/ctrl.py` `_build_parser`, replace the `--all` argument on the
`checkpoint` subparser (lines 560-564) with a `--rank` argument, and delete the
`migrate` subparser block (lines 566-570):

```python
    p_checkpoint.add_argument(
        "--rank",
        metavar="SPEC",
        help="Ranks to checkpoint/free: 'all' for a full checkpoint, or a comma "
        "list like '1,2,3' for partial migration (those ranks free their GPU; "
        "the rest keep VRAM and continue).",
    )
```

- [ ] **Step 7: Update the `main_cli` checkpoint branch**

In `fluidcr/ctrl.py` `main_cli`, replace the checkpoint branch (lines 614-641) with:

```python
    if args.command == "checkpoint":
        if args.pids and args.rank:
            parser.error("checkpoint: specify either --pid or --rank, not both")
        if args.rank is not None:
            try:
                targets = _parse_rank_spec(args.rank)
            except ValueError as exc:
                parser.error(f"checkpoint: {exc}")
            if targets != "all" and 0 in targets:
                print(
                    "WARNING: rank 0 hosts the rendezvous store; on resume, resume "
                    "rank 0 FIRST (or rely on TCPStore connect-retry)."
                )
            results = checkpoint_ranks(targets)
            if not results:
                print("No GPU-using workers detected to signal.")
                return 1
        elif args.pids:
            results = checkpoint_pids(args.pids)
        else:
            parser.error("checkpoint: one of --pid/--rank is required")
        for pid, status in results.items():
            print(f"PID {pid}: {status}")
        return 0
```

Then delete the `migrate` command branch in `main_cli` (the
`if args.command == "migrate":` block near line 661).

- [ ] **Step 8: Update the REST surface**

In `fluidcr/ctrl.py` `do_POST`, remove the `/migrate` route (lines 445-446) so it
reads:

```python
    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/checkpoint":
            self._handle_checkpoint()
        elif self.path == "/resume":
            self._handle_resume()
        else:
            self._send_json(404, {"error": "not-found"})
```

Replace `_handle_checkpoint` (lines 455-476) with a version that accepts `ranks`:

```python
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
            targets = "all" if ranks in (None, "all") else [int(r) for r in ranks]
            results = checkpoint_ranks(targets)

        self._send_json(200, {"results": results})
```

- [ ] **Step 9: Run the ctrl suite**

Run: `python -m pytest tests/test_partial_migration.py -k "parse_rank or checkpoint_ranks or removes_manifest or migrate_command" -v`
Expected: PASS (still 4 — CLI/REST wiring adds no new unit tests but must not break these)

- [ ] **Step 10: Commit (suggested — user runs)**

```bash
git add fluidcr/ctrl.py tests/test_partial_migration.py
git commit -m "feat(ctrl): checkpoint --rank writes manifest + SIGUSR1; drop migrate/--all"
```

---

## Task 5: Prune obsolete tests and confirm the whole suite is green

**Files:**
- Modify: `tests/test_partial_migration.py` (remove tests exercising removed APIs)
- Modify: `tests/test_coordinated_checkpoint.py` (only if it references removed symbols)

- [ ] **Step 1: Remove obsolete single-target / intent-code tests**

In `tests/test_partial_migration.py`, delete any tests that reference the removed
API: `local_migration_intent`, `request_migrate`, `migrate_requested`,
`_coordinate_migration_mode`, `_sigusr2_handler`, `migrate_local`, and the mode
helpers `_run_modes`/`_mode_worker` (e.g. `test_local_migration_intent_precedence`,
`test_sigusr2_handler_*`, `test_mode_*`). The behaviour they covered is now covered
by Task 1 (`rank_is_target`/`is_full`), Task 2 (`test_sigusr2_machinery_removed`),
and Task 3 (`test_role_divergence_from_manifest`). Keep the unchanged MVP tests that
still pass (`test_ddp_rebuild_*`, pause-lock tests) — they exercise code this change
does not touch.

- [ ] **Step 2: Check `test_coordinated_checkpoint.py` for removed symbols**

Run: `grep -n "local_migration_intent\|_coordinate_migration_mode\|migrate_requested\|_sigusr2_handler\|migrate_local" tests/test_coordinated_checkpoint.py`
Expected: no matches. If any appear, update those tests to the single-trigger API
(`request_checkpoint` / `checkpoint_requested` / `_coordinate_checkpoint_request`).

- [ ] **Step 3: Run the sandbox-runnable suite (gloo `mp.spawn` tests run on a gloo host)**

The gloo `mp.spawn` tests (in `test_coordinated_checkpoint.py` and the retained MVP
`test_ddp_rebuild_*` / `test_*` gloo tests) hang in sandboxes without working
loopback rendezvous — do NOT run the whole `tests/` blindly there or it will hang.

Run the non-spawn subset explicitly:
`python -m pytest tests/test_partial_migration.py -k "manifest or base_dir or rank_is_target or single_trigger or sigusr2_machinery or role_divergence or no_action_when_trigger or parse_rank or checkpoint_ranks or removes_manifest or migrate_command" -v`
Expected: PASS (all manifest/trigger/role/ctrl unit tests from Tasks 1-4).

Then verify no import-time breakage across the whole file (collection only, no run):
`python -m pytest tests/ --collect-only -q`
Expected: collects with no errors.

Flag to the human: run `python -m pytest tests/` on a gloo-capable host to confirm
the `mp.spawn` integration tests pass end-to-end.

- [ ] **Step 4: Commit (suggested — user runs)**

```bash
git add tests/
git commit -m "test(distributed): drop obsolete single-target tests; suite green"
```

---

## Manual integration validation (on a real cluster)

Not a unit test — run after the tasks land, per spec §8 / §11:

1. Deploy `examples/ray/with-fluidcr` (N ≥ 4), `FLUIDCR_DISTRIBUTED=1`, shared PVC.
2. From any pod: `fluidcr-ctrl checkpoint --rank 1,2`. Confirm ranks 1,2 GPUs free
   (`nvidia-smi`) and ranks 0,3 log "survivor -- pause and rebuild"; survivor VRAM
   must NOT drop to near-zero (model/optimizer stay resident — a VRAM sentinel
   persists across the pause).
3. Resume: `fluidcr-ctrl resume --all` in each pod (removes lock/pause-lock/manifest).
   Confirm loss continues continuously across the pause.
4. Repeat with a target set including rank 0 (e.g. `--rank 0,2`): resume rank 0
   first, per the CLI warning, and confirm the world re-forms.
5. `fluidcr-ctrl checkpoint --rank all` reproduces the full-job checkpoint (every
   rank saves and exits).

---

## Self-Review (completed during authoring)

- **Spec coverage:** §3 one-signal + manifest → Tasks 2,3; §3.1 per-step coordination
  → Task 3; §3.2 full emergent (`is_full`) → Tasks 1,3; §4 manifest format/location/
  lifecycle → Tasks 1 (`write/read/path`), 4 (`resume` cleanup); §5 control surface
  (`checkpoint --rank`, drop `migrate`/`--all`, REST `ranks`) → Task 4; §6 worker
  changes → Tasks 2,3; §7 rendezvous reuse + rank-0 warning → Task 4 (warning) +
  unchanged `distributed.py`; §9 file inventory → all tasks; §10 backward compat →
  Tasks 2,4; §11 tests → Tasks 1-5.
- **Placeholder scan:** none — every code step contains full code and exact commands.
- **Type consistency:** `write_manifest(targets)` / `read_migration_targets() -> "all"|list`
  / `rank_is_target(rank, targets)` / `is_full(targets, world_size)` used identically
  in `distributed.py` (Task 1), `pytorch.py` (Task 3), and `ctrl.py` (Task 4);
  `_parse_rank_spec` returns the same `"all"|list` shape that `checkpoint_ranks`
  forwards to `write_manifest`; the trigger uses the pre-existing
  `_coordinate_checkpoint_request(device, bool) -> bool`.
- **Known MVP gaps (intentional, per spec §12):** explicit `process_group=` to DDP
  not replayed; no coordinator CLI / automatic policy; not elastic (targets respawn
  in place, `WORLD_SIZE` stays N); NFS manifest visibility relies on atomic
  write + the ≥1-step gap between the trigger signal and the `all_reduce` result.
```
