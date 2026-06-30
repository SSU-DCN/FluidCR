# Partial Migration (Survivor Pause) — MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Repo rule:** Per `.claude/rules.md`, commits are left to the user. The `git commit` steps below are suggested commands to run manually, not autonomous actions.

**Goal:** Free one rank's GPU (the target) while the other ranks keep their model/optimizer in VRAM, then resume in-place — without changing the user's DDP `train.py`.

**Architecture:** SIGUSR1 stays full-job (everyone exits, Phase 1). New SIGUSR2 marks a rank as the partial-migration *target*. At the `optimizer.step()` boundary every rank `all_reduce(MAX)`es a small intent code (0=none, 1=full, 2=partial); on partial the target saves+frees+exits while survivors `destroy_process_group()` (keeping model/optimizer VRAM), park on a `pause-lock`, then re-init and rebuild their DDP wrapper in place. The launcher's existing exit(99)→wait-lock→respawn loop handles the target; rendezvous reuses the existing master-svc.

**Tech Stack:** Python, PyTorch (`torch.distributed`, DDP), pytest, gloo backend for CPU unit tests.

**Spec:** [docs/superpowers/specs/2026-06-30-partial-migration-survivor-pause-design.md](../specs/2026-06-30-partial-migration-survivor-pause-design.md)

---

## File Structure

- `fluidcr/__init__.py` (modify) — migration intent flags (`_migrate_requested`), `_sigusr2_handler`, accessors `request_migrate` / `migrate_requested` / `local_migration_intent` / `clear_migration_flags`, SIGUSR2 registration.
- `fluidcr/backends/pytorch.py` (modify) — `_coordinate_migration_mode()`, extend `_maybe_coordinated_checkpoint()` for full/partial/survivor divergence, patch `DistributedDataParallel.__init__`, re-register SIGUSR2 after torch import.
- `fluidcr/distributed.py` (create) — DDP record/rebuild (`record_ddp`, `rebuild_tracked_ddp`), `survivor_pause_and_rebuild()`, pause-lock helpers, optional `pause_point()`.
- `fluidcr/ctrl.py` (modify) — `migrate` CLI subcommand + `migrate_local()` + `POST /migrate` (sends SIGUSR2 to local GPU workers); `resume` also removes `pause-lock`.
- `tests/test_partial_migration.py` (create) — unit tests over gloo/CPU + filesystem.
- `launcher.py` — no change (existing resume loop reused).

---

## Task 1: Migration intent flags + SIGUSR2 handler

**Files:**
- Modify: `fluidcr/__init__.py` (near the existing `_checkpoint_requested` block, ~line 463, and the SIGUSR1 registration, ~line 555)
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_partial_migration.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_local_migration_intent_precedence():
    import fluidcr
    fluidcr.clear_migration_flags()
    assert fluidcr.local_migration_intent() == 0

    fluidcr.request_checkpoint()                 # SIGUSR1 -> full
    assert fluidcr.local_migration_intent() == 1

    fluidcr.clear_migration_flags()
    fluidcr.request_migrate()                     # SIGUSR2 -> partial target
    assert fluidcr.local_migration_intent() == 2

    fluidcr.request_checkpoint()                  # both set -> migrate(2) wins
    assert fluidcr.local_migration_intent() == 2

    fluidcr.clear_migration_flags()
    assert fluidcr.local_migration_intent() == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py::test_local_migration_intent_precedence -v`
Expected: FAIL — `AttributeError: module 'fluidcr' has no attribute 'request_migrate'`

- [ ] **Step 3: Implement the flags and accessors**

In `fluidcr/__init__.py`, directly after the existing
`_checkpoint_requested = threading.Event()` and its `request_checkpoint` /
`checkpoint_requested` functions, add:

```python
# Partial-migration target flag (set by SIGUSR2). A rank with this flag is the
# rank whose GPU will be freed; every other rank becomes a survivor (inferred).
_migrate_requested = threading.Event()


def request_migrate() -> None:
    """Record that SIGUSR2 marked this rank as the partial-migration target."""
    _migrate_requested.set()


def migrate_requested() -> bool:
    """True if SIGUSR2 marked this rank as the partial-migration target."""
    return _migrate_requested.is_set()


def clear_migration_flags() -> None:
    """Reset both migration flags (used after a coordinated action completes)."""
    _checkpoint_requested.clear()
    _migrate_requested.clear()


def local_migration_intent() -> int:
    """This rank's intent code: 0=none, 1=full checkpoint, 2=partial target.

    Partial (2) takes precedence over full (1) so a doubly-signalled rank is
    treated as a target rather than silently exiting.
    """
    if _migrate_requested.is_set():
        return 2
    if _checkpoint_requested.is_set():
        return 1
    return 0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_partial_migration.py::test_local_migration_intent_precedence -v`
Expected: PASS

- [ ] **Step 5: Add the SIGUSR2 handler and register it**

In `fluidcr/__init__.py`, after `_sigusr1_handler` and its registration block, add:

```python
def _sigusr2_handler(signum: int, frame: Any) -> None:
    """Partial migration: mark this rank as the target, defer to step boundary.

    Like SIGUSR1 in distributed mode, this only sets a flag. The optimizer-step
    hook performs the coordinated drain/save/exit once all ranks agree. Partial
    migration is only meaningful in distributed mode.
    """
    if not distributed_checkpoint_enabled():
        log(
            "SIGUSR2 received but FLUIDCR_DISTRIBUTED is not set -- ignoring "
            "(partial migration requires distributed training)."
        )
        return
    backend = get_active()
    if backend is None:
        log("SIGUSR2 received but no ML framework imported -- ignoring.")
        return
    log(
        "SIGUSR2 received. Marked as partial-migration target; deferring to the "
        "next optimizer-step boundary."
    )
    request_migrate()


if hasattr(signal, "SIGUSR2"):
    signal.signal(signal.SIGUSR2, _sigusr2_handler)
```

- [ ] **Step 6: Write the handler test**

```python
def test_sigusr2_handler_sets_flag_in_distributed_mode(monkeypatch):
    import fluidcr
    fluidcr.clear_migration_flags()
    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")
    monkeypatch.setattr(fluidcr, "get_active", lambda: object())
    fluidcr._sigusr2_handler(0, None)
    assert fluidcr.migrate_requested() is True
    fluidcr.clear_migration_flags()


def test_sigusr2_handler_noop_when_not_distributed(monkeypatch):
    import fluidcr
    fluidcr.clear_migration_flags()
    monkeypatch.delenv("FLUIDCR_DISTRIBUTED", raising=False)
    fluidcr._sigusr2_handler(0, None)
    assert fluidcr.migrate_requested() is False
```

- [ ] **Step 7: Run the tests**

Run: `python -m pytest tests/test_partial_migration.py -v`
Expected: PASS (3 tests)

- [ ] **Step 8: Commit (suggested — user runs)**

```bash
git add fluidcr/__init__.py tests/test_partial_migration.py
git commit -m "feat(distributed): SIGUSR2 partial-migration target flag"
```

---

## Task 2: Intent-code coordination + role divergence

**Files:**
- Modify: `fluidcr/backends/pytorch.py` (`_coordinate_checkpoint_request` region ~line 427; `_maybe_coordinated_checkpoint` ~line 446)
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing test (gloo, multi-rank mode computation)**

```python
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _mode_worker(rank, world_size, intents, ret):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29560"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    from fluidcr.backends.pytorch import _coordinate_migration_mode
    ret[rank] = _coordinate_migration_mode(torch.device("cpu"), intents[rank])
    dist.barrier()
    dist.destroy_process_group()


def _run_modes(intents):
    mgr = mp.Manager(); ret = mgr.dict()
    mp.spawn(_mode_worker, args=(len(intents), intents, ret),
             nprocs=len(intents), join=True)
    return dict(ret)


def test_mode_partial_when_one_target():
    # rank 1 is the partial target (intent 2); everyone agrees mode == 2
    assert all(v == 2 for v in _run_modes({0: 0, 1: 2}).values())


def test_mode_full_when_checkpoint_only():
    assert all(v == 1 for v in _run_modes({0: 0, 1: 1}).values())


def test_mode_none_when_idle():
    assert all(v == 0 for v in _run_modes({0: 0, 1: 0}).values())
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py::test_mode_partial_when_one_target -v`
Expected: FAIL — `ImportError: cannot import name '_coordinate_migration_mode'`

- [ ] **Step 3: Add `_coordinate_migration_mode`**

In `fluidcr/backends/pytorch.py`, next to `_coordinate_checkpoint_request`
(keep that function — the Phase 1 tests still use it), add:

```python
def _coordinate_migration_mode(device: Any, intent_local: int) -> int:
    """All-reduce(MAX) the per-rank migration intent code.

    intent_local / return value: 0=none, 1=full checkpoint, 2=partial migration.
    Issued at the optimizer-step boundary so every rank calls it in lockstep.
    """
    import torch
    import torch.distributed as dist

    code = torch.tensor([int(intent_local)], device=device, dtype=torch.int32)
    dist.all_reduce(code, op=dist.ReduceOp.MAX)
    return int(code.item())
```

- [ ] **Step 4: Run the three mode tests**

Run: `python -m pytest tests/test_partial_migration.py -k mode -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Rewrite `_maybe_coordinated_checkpoint` for divergence**

Replace the body of `_maybe_coordinated_checkpoint` in
`fluidcr/backends/pytorch.py` with:

```python
def _maybe_coordinated_checkpoint(opt: Any) -> None:
    """At each optimizer-step boundary, agree across ranks on the action.

    Runs every step in distributed mode (the collective must be issued by every
    rank in lockstep). Modes: 0=continue, 1=full (all save+exit, Phase 1),
    2=partial (the target saves+frees+exits; survivors pause and rebuild NCCL
    while keeping model/optimizer in VRAM).
    """
    import fluidcr

    if not fluidcr.distributed_checkpoint_enabled():
        return

    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return

    device = _device_for_optimizer(opt)
    intent_local = fluidcr.local_migration_intent()
    try:
        mode = _coordinate_migration_mode(device, intent_local)
    except Exception as exc:
        warn(f"migration coordination all-reduce failed: {exc}")
        return

    if mode == 0:
        return

    if mode == 1:
        log("Coordinated full checkpoint: all ranks save and exit together.")
        fluidcr.perform_checkpoint_and_exit(_active_backend_for_exit())
        return

    # mode == 2: partial migration
    if intent_local == 2:
        log("Partial migration: this rank is the target -- save, free GPU, exit.")
        fluidcr.perform_checkpoint_and_exit(_active_backend_for_exit())
        return

    log("Partial migration: this rank is a survivor -- pause and rebuild NCCL.")
    from fluidcr.distributed import survivor_pause_and_rebuild

    survivor_pause_and_rebuild()
```

- [ ] **Step 6: Verify Phase 1 backward compatibility**

Run: `python -m pytest tests/test_coordinated_checkpoint.py -v`
Expected: PASS (existing Phase 1 tests still pass — full mode unchanged)

- [ ] **Step 7: Commit (suggested — user runs)**

```bash
git add fluidcr/backends/pytorch.py tests/test_partial_migration.py
git commit -m "feat(distributed): intent-code coordination, partial vs full divergence"
```

---

## Task 3: DDP record + rebuild in place

**Files:**
- Create: `fluidcr/distributed.py`
- Modify: `fluidcr/backends/pytorch.py` (`_apply_patches`, ~line 530)
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing test**

```python
def _ddp_rebuild_worker(rank, world_size, ret):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29561"
    os.environ["FLUIDCR_DISTRIBUTED"] = "1"
    os.environ["FLUIDCR_DISABLE_EPOCH_RANGE_PATCH"] = "1"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    import fluidcr  # installs DDP.__init__ patch
    from torch.nn.parallel import DistributedDataParallel as DDP
    from fluidcr.distributed import rebuild_tracked_ddp

    model = torch.nn.Linear(4, 4)
    ddp = DDP(model)                      # recorded by the patch
    before_wrapper_id = id(ddp)
    before_param_ids = [id(p) for p in ddp.parameters()]

    dist.destroy_process_group()
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    rebuild_tracked_ddp()

    after_param_ids = [id(p) for p in ddp.parameters()]
    out = ddp(torch.randn(2, 4))          # forward must work on the new PG
    ret[rank] = (before_wrapper_id == id(ddp),
                 before_param_ids == after_param_ids,
                 tuple(out.shape))
    dist.barrier(); dist.destroy_process_group()


def test_ddp_rebuild_in_place_preserves_identity():
    mgr = mp.Manager(); ret = mgr.dict()
    mp.spawn(_ddp_rebuild_worker, args=(2, ret), nprocs=2, join=True)
    for r in (0, 1):
        same_wrapper, same_params, shape = ret[r]
        assert same_wrapper, f"rank {r}: DDP object identity changed"
        assert same_params, f"rank {r}: optimizer param tensors changed"
        assert shape == (2, 4)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py::test_ddp_rebuild_in_place_preserves_identity -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fluidcr.distributed'`

- [ ] **Step 3: Create `fluidcr/distributed.py` with the DDP registry**

```python
"""Survivor-side helpers for partial migration (pause + NCCL/DDP rebuild)."""

import weakref
from typing import Any, List, Tuple

# Recorded DDP wrappers: (weakref to wrapper, positional args after module, kwargs)
_ddp_records: List[Tuple[Any, tuple, dict]] = []


def record_ddp(wrapper: Any, args: tuple, kwargs: dict) -> None:
    """Record a DDP wrapper and its constructor arguments for later rebuild."""
    _ddp_records.append((weakref.ref(wrapper), tuple(args), dict(kwargs)))


def rebuild_tracked_ddp() -> None:
    """Re-run DDP.__init__ on each live wrapper in place against the new PG.

    Object identity is preserved (the user's `model` variable keeps working);
    the inner module's parameters are untouched, so the optimizer stays valid.
    """
    for ref, args, kwargs in _ddp_records:
        wrapper = ref()
        if wrapper is None:
            continue
        kw = dict(kwargs)
        kw.pop("process_group", None)  # MVP: rebind to the new default PG
        type(wrapper).__init__(wrapper, wrapper.module, *args, **kw)
```

- [ ] **Step 4: Patch `DistributedDataParallel.__init__` in `_apply_patches`**

In `fluidcr/backends/pytorch.py`, inside `_apply_patches`, after the
`nn.Module.__init__` patch block, add:

```python
    # -- DistributedDataParallel.__init__ (record for survivor rebuild) ------
    import torch.nn.parallel as _parallel

    _DDP = _parallel.DistributedDataParallel
    _original_ddp_init = _DDP.__init__

    @functools.wraps(_original_ddp_init)
    def _patched_ddp_init(self: Any, module: Any, *args: Any, **kwargs: Any) -> None:
        _original_ddp_init(self, module, *args, **kwargs)
        from fluidcr.distributed import record_ddp

        record_ddp(self, args, kwargs)

    _DDP.__init__ = _patched_ddp_init  # type: ignore[method-assign]
```

- [ ] **Step 5: Run the rebuild test**

Run: `python -m pytest tests/test_partial_migration.py::test_ddp_rebuild_in_place_preserves_identity -v`
Expected: PASS

- [ ] **Step 6: Commit (suggested — user runs)**

```bash
git add fluidcr/distributed.py fluidcr/backends/pytorch.py tests/test_partial_migration.py
git commit -m "feat(distributed): record DDP wrappers and rebuild in place"
```

---

## Task 4: Survivor pause / park / rebuild

**Files:**
- Modify: `fluidcr/distributed.py`
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing test for pause-lock lifecycle**

```python
import threading, time


def test_pause_lock_write_and_wait(tmp_path, monkeypatch):
    ckpt = tmp_path / "rank0" / "latest.pt"
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(ckpt))
    from fluidcr import distributed as d

    lock = d._pause_lock_path()
    assert lock == str(tmp_path / "rank0" / "pause-lock")

    d._write_pause_lock(lock)
    assert os.path.exists(lock)

    # remove it from another thread after a short delay; wait must return
    def _remover():
        time.sleep(0.3)
        os.remove(lock)

    t = threading.Thread(target=_remover); t.start()
    d._wait_for_pause_lock_removal(lock, timeout=5.0, interval=0.05)
    t.join()
    assert not os.path.exists(lock)


def test_pause_lock_wait_times_out(tmp_path, monkeypatch):
    ckpt = tmp_path / "rank0" / "latest.pt"
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(ckpt))
    from fluidcr import distributed as d
    lock = d._pause_lock_path()
    d._write_pause_lock(lock)
    import pytest
    with pytest.raises(TimeoutError):
        d._wait_for_pause_lock_removal(lock, timeout=0.3, interval=0.05)
    os.remove(lock)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py -k pause_lock -v`
Expected: FAIL — `AttributeError: module 'fluidcr.distributed' has no attribute '_pause_lock_path'`

- [ ] **Step 3: Add pause-lock helpers + `survivor_pause_and_rebuild` to `fluidcr/distributed.py`**

```python
import os
import time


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

    Raises TimeoutError after `timeout` seconds so a survivor cannot park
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

    dist.init_process_group(backend=dist.Backend.NCCL
                            if dist.is_nccl_available() else "gloo")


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
```

Note: the test calls `_reinit_process_group` indirectly only in the integration
path; the unit tests above exercise only the lock helpers (no NCCL needed).

- [ ] **Step 4: Run the pause-lock tests**

Run: `python -m pytest tests/test_partial_migration.py -k pause_lock -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit (suggested — user runs)**

```bash
git add fluidcr/distributed.py tests/test_partial_migration.py
git commit -m "feat(distributed): survivor pause/park/rebuild path"
```

---

## Task 5: ctrl `migrate` subcommand + `resume` removes pause-lock

**Files:**
- Modify: `fluidcr/ctrl.py` (`checkpoint_pids`/`checkpoint_all_gpu` region ~line 238-316; `resume_all_pending` ~line 371; `_build_parser`/`main_cli` ~line 515-640; `do_POST` ~line 417)
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing test for `migrate_local` (signals with SIGUSR2)**

```python
def test_migrate_local_sends_sigusr2(monkeypatch):
    import signal as _signal
    from fluidcr import ctrl

    sent = []
    monkeypatch.setattr(ctrl, "registered_worker_pids", lambda: {111: 222})
    monkeypatch.setattr(ctrl, "_pid_uses_gpu", lambda pid: True)
    monkeypatch.setattr(ctrl.os, "kill", lambda pid, sig: sent.append((pid, sig)))

    ctrl.migrate_local()
    assert sent == [(222, _signal.SIGUSR2)]
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py::test_migrate_local_sends_sigusr2 -v`
Expected: FAIL — `AttributeError: module 'fluidcr.ctrl' has no attribute 'migrate_local'`

- [ ] **Step 3: Add `migrate_local()` to `fluidcr/ctrl.py`**

Add near `checkpoint_all_gpu`:

```python
def migrate_local() -> Dict[int, str]:
    """Send SIGUSR2 to local GPU worker(s) -- mark this pod's rank as the
    partial-migration target. Survivors on other pods are inferred; they need
    no signal.
    """
    workers = registered_worker_pids()
    results: Dict[int, str] = {}
    for _launcher_pid, worker_pid in workers.items():
        if not _pid_uses_gpu(worker_pid):
            results[worker_pid] = "skipped-no-gpu"
            continue
        try:
            os.kill(worker_pid, signal.SIGUSR2)
            results[worker_pid] = "migrate-signalled"
        except ProcessLookupError:
            results[worker_pid] = "gone"
    return results
```

- [ ] **Step 4: Run the migrate test**

Run: `python -m pytest tests/test_partial_migration.py::test_migrate_local_sends_sigusr2 -v`
Expected: PASS

- [ ] **Step 5: Write the failing test for resume removing pause-lock**

```python
def test_resume_all_removes_pause_lock(tmp_path, monkeypatch):
    from fluidcr import ctrl
    monkeypatch.setattr(ctrl, "_BASE_DIR", str(tmp_path))

    (tmp_path / "rank0").mkdir()
    (tmp_path / "rank1").mkdir()
    (tmp_path / "rank0" / "lock").write_text("1")          # target respawn lock
    (tmp_path / "rank1" / "pause-lock").write_text("2")    # survivor park lock

    results = ctrl.resume_all_pending()
    assert not (tmp_path / "rank0" / "lock").exists()
    assert not (tmp_path / "rank1" / "pause-lock").exists()
    assert len(results) == 2
```

- [ ] **Step 6: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py::test_resume_all_removes_pause_lock -v`
Expected: FAIL — the `pause-lock` is not removed (resume only handles `lock`)

- [ ] **Step 7: Extend `resume_all_pending` to also remove pause-locks**

In `fluidcr/ctrl.py`, change the glob in `resume_all_pending` so it covers both
lock kinds. Locate the existing implementation (it removes `*/lock`) and make it
iterate both patterns:

```python
def resume_all_pending() -> Dict[str, str]:
    """Remove every pending lock and pause-lock under the base directory."""
    results: Dict[str, str] = {}
    patterns = [
        os.path.join(_BASE_DIR, "*", "lock"),
        os.path.join(_BASE_DIR, "*", "pause-lock"),
    ]
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            try:
                os.remove(path)
                results[path] = "removed"
            except FileNotFoundError:
                results[path] = "already-gone"
    return results
```

- [ ] **Step 8: Run the resume test**

Run: `python -m pytest tests/test_partial_migration.py::test_resume_all_removes_pause_lock -v`
Expected: PASS

- [ ] **Step 9: Wire the `migrate` CLI subcommand + REST route**

In `_build_parser`, add after the `checkpoint` subparser:

```python
    # migrate ----------------------------------------------------------------
    subparsers.add_parser(
        "migrate",
        help="Mark this pod's rank as the partial-migration target (SIGUSR2).",
    )
```

In `main_cli`, add a branch before the `api-server` branch:

```python
    if args.command == "migrate":
        results = migrate_local()
        if not results:
            print("No GPU-using workers detected to migrate.")
            return 1
        for pid, status in results.items():
            print(f"PID {pid}: {status}")
        return 0
```

In `do_POST`, add a route:

```python
        elif self.path == "/migrate":
            self._send_json(200, {"results": migrate_local()})
```

- [ ] **Step 10: Run the full ctrl-related test set**

Run: `python -m pytest tests/test_partial_migration.py -k "migrate or resume" -v`
Expected: PASS

- [ ] **Step 11: Commit (suggested — user runs)**

```bash
git add fluidcr/ctrl.py tests/test_partial_migration.py
git commit -m "feat(ctrl): migrate subcommand (SIGUSR2) and resume removes pause-lock"
```

---

## Task 6: Re-register SIGUSR2 after torch import

**Files:**
- Modify: `fluidcr/backends/pytorch.py` (`_apply_patches`, where SIGUSR1 is re-installed, ~line 546)
- Test: `tests/test_partial_migration.py`

- [ ] **Step 1: Write the failing test**

```python
def test_sigusr2_handler_reinstalled_after_torch(monkeypatch):
    import signal as _signal
    import fluidcr
    from fluidcr.backends import pytorch as be

    installed = {}
    monkeypatch.setattr(_signal, "signal",
                        lambda s, h: installed.__setitem__(s, h))
    be._patched = False                      # force re-apply
    be._apply_patches(None)
    assert installed.get(_signal.SIGUSR2) is fluidcr._sigusr2_handler
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_partial_migration.py::test_sigusr2_handler_reinstalled_after_torch -v`
Expected: FAIL — SIGUSR2 not in `installed`

- [ ] **Step 3: Re-install SIGUSR2 alongside SIGUSR1 in `_apply_patches`**

In `fluidcr/backends/pytorch.py`, find the block that re-installs the SIGUSR1
handler after torch import and extend it:

```python
    try:
        import signal as _signal
        from fluidcr import _sigusr1_handler as _fluidcr_handler  # noqa: WPS433
        from fluidcr import _sigusr2_handler as _fluidcr_handler2  # noqa: WPS433

        if hasattr(_signal, "SIGUSR1"):
            _signal.signal(_signal.SIGUSR1, _fluidcr_handler)
        if hasattr(_signal, "SIGUSR2"):
            _signal.signal(_signal.SIGUSR2, _fluidcr_handler2)
    except Exception as exc:  # pragma: no cover - defensive
        log(f"Could not re-install signal handlers: {exc}", level="DEBUG")
```

- [ ] **Step 4: Run the test**

Run: `python -m pytest tests/test_partial_migration.py::test_sigusr2_handler_reinstalled_after_torch -v`
Expected: PASS

- [ ] **Step 5: Run the whole suite**

Run: `python -m pytest tests/ -v`
Expected: PASS (new partial-migration tests + existing Phase 1 + others)

- [ ] **Step 6: Commit (suggested — user runs)**

```bash
git add fluidcr/backends/pytorch.py tests/test_partial_migration.py
git commit -m "feat(distributed): re-install SIGUSR2 handler after torch import"
```

---

## Manual integration validation (on a real cluster)

Not a unit test — run after the tasks land, per spec §9 / §12:

1. Deploy the existing `examples/ray/with-fluidcr` job (N≥4), `FLUIDCR_DISTRIBUTED=1`.
2. `kubectl exec` into rank 2's pod: `fluidcr-ctrl migrate`. Confirm rank 2's GPU
   frees (`nvidia-smi`) and ranks 0,1,3 log "Survivor parked". Survivor GPU memory
   must NOT drop to near-zero (model/optimizer stay resident).
3. Resume target: `kubectl exec RANK2 -- fluidcr-ctrl resume --all`.
4. Unpark survivors: `fluidcr-ctrl resume --all` in each survivor pod.
5. Confirm loss continues continuously across the pause; repeat with target=rank 0.

---

## Self-Review (completed during authoring)

- **Spec coverage:** §2 target/survivor split → Tasks 2,4; §5 protocol/intent codes
  → Tasks 1,2; §6 survivor rebuild → Tasks 3,4; §6.1 DDP in-place → Task 3; §8
  control surface → Task 5; SIGUSR2 robustness → Task 6; §7 rendezvous reuse →
  `_reinit_process_group` (Task 4) + manual validation. §12 tests → all task tests.
- **Placeholder scan:** none — every code step contains full code.
- **Type consistency:** `local_migration_intent()` (int 0/1/2) feeds
  `_coordinate_migration_mode(device, intent)`; `record_ddp(wrapper, args, kwargs)`
  matches `rebuild_tracked_ddp` unpacking `(ref, args, kwargs)`; `migrate_local()`
  used by CLI, REST, and test consistently.
- **Known MVP gaps (intentional):** explicit `process_group=` to DDP not replayed
  (dropped → default PG); `pause_point()` escape hatch deferred; no coordinator CLI.
