import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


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


def test_rebuild_does_not_duplicate_records():
    """Rebuilding re-runs the patched DDP.__init__, which calls record_ddp; the
    _rebuilding guard must prevent it from re-appending (no unbounded growth /
    double re-init across migrations)."""
    from fluidcr import distributed as d

    saved = list(d._ddp_records)
    d._ddp_records.clear()
    try:
        class FakeDDP:
            def __init__(self, module):
                self.module = module
                d.record_ddp(self, (), {})  # mimics the patched DDP.__init__

        w = FakeDDP(object())  # bound so the weakref stays alive (like user's `model`)
        assert w is not None and len(d._ddp_records) == 1
        d.rebuild_tracked_ddp()             # re-runs FakeDDP.__init__
        assert len(d._ddp_records) == 1, "rebuild must not duplicate records"
        d.rebuild_tracked_ddp()             # idempotent across repeated migrations
        assert len(d._ddp_records) == 1
    finally:
        d._ddp_records[:] = saved


import threading as _threading
import time as _time


def test_pause_lock_write_and_wait(tmp_path, monkeypatch):
    ckpt = tmp_path / "rank0" / "latest.pt"
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(ckpt))
    from fluidcr import distributed as d

    lock = d._pause_lock_path()
    assert lock == str(tmp_path / "rank0" / "pause-lock")

    d._write_pause_lock(lock)
    assert os.path.exists(lock)

    def _remover():
        _time.sleep(0.3)
        os.remove(lock)

    t = _threading.Thread(target=_remover); t.start()
    d._wait_for_pause_lock_removal(lock, timeout=5.0, interval=0.05)
    t.join()
    assert not os.path.exists(lock)


def test_pause_lock_wait_times_out(tmp_path, monkeypatch):
    import pytest
    ckpt = tmp_path / "rank0" / "latest.pt"
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(ckpt))
    from fluidcr import distributed as d
    lock = d._pause_lock_path()
    d._write_pause_lock(lock)
    with pytest.raises(TimeoutError):
        d._wait_for_pause_lock_removal(lock, timeout=0.3, interval=0.05)
    os.remove(lock)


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
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 2)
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


def test_full_checkpoint_all_ranks_are_targets(tmp_path, monkeypatch):
    import fluidcr
    from fluidcr.backends import pytorch as be
    from fluidcr import distributed as d

    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    d.write_manifest("all")

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(be, "_coordinate_checkpoint_request", lambda device, requested: True)

    class _Opt:
        param_groups = [{"params": [torch.zeros(1)]}]

    for rank in range(4):
        calls = {"target": 0, "survivor": 0}
        monkeypatch.setattr(dist, "get_rank", lambda r=rank: r)
        monkeypatch.setattr(fluidcr, "perform_checkpoint_and_exit",
                            lambda *a, **k: calls.__setitem__("target", 1))
        monkeypatch.setattr(d, "survivor_pause_and_rebuild",
                            lambda *a, **k: calls.__setitem__("survivor", 1))
        be._maybe_coordinated_checkpoint(_Opt())
        assert calls == {"target": 1, "survivor": 0}, f"rank {rank} must be a target under 'all'"


def test_empty_manifest_is_noop(tmp_path, monkeypatch):
    import fluidcr
    from fluidcr.backends import pytorch as be
    from fluidcr import distributed as d

    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    d.write_manifest([])   # empty target list

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(be, "_coordinate_checkpoint_request", lambda device, requested: True)

    n = {"calls": 0}
    monkeypatch.setattr(fluidcr, "perform_checkpoint_and_exit",
                        lambda *a, **k: n.__setitem__("calls", n["calls"] + 1))
    monkeypatch.setattr(d, "survivor_pause_and_rebuild",
                        lambda *a, **k: n.__setitem__("calls", n["calls"] + 1))

    class _Opt:
        param_groups = [{"params": [torch.zeros(1)]}]

    be._maybe_coordinated_checkpoint(_Opt())
    assert n["calls"] == 0   # empty manifest -> no-op, no hang


def _run_coord_as_rank(monkeypatch, tmp_path, rank, targets):
    """Drive _maybe_coordinated_checkpoint as one rank; return the watchdog
    cancel-call count. perform_checkpoint_and_exit / survivor_pause_and_rebuild
    are stubbed so the target/survivor branch does not actually exit or park."""
    import fluidcr
    from fluidcr.backends import pytorch as be
    from fluidcr import distributed as d

    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    d.write_manifest(targets)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(be, "_coordinate_checkpoint_request", lambda device, requested: True)

    cancelled = {"n": 0}
    monkeypatch.setattr(fluidcr, "cancel_checkpoint_watchdog",
                        lambda: cancelled.__setitem__("n", cancelled["n"] + 1))
    monkeypatch.setattr(fluidcr, "perform_checkpoint_and_exit", lambda *a, **k: None)
    monkeypatch.setattr(d, "survivor_pause_and_rebuild", lambda *a, **k: None)

    class _Opt:
        param_groups = [{"params": [torch.zeros(1)]}]

    be._maybe_coordinated_checkpoint(_Opt())
    return cancelled["n"]


def test_survivor_cancels_watchdog(tmp_path, monkeypatch):
    # rank 0 is a survivor under manifest [1,2]; it parks indefinitely, so it MUST
    # disarm the fire-and-forget SIGUSR1 watchdog or be force-exited after 60s.
    assert _run_coord_as_rank(monkeypatch, tmp_path, rank=0, targets=[1, 2]) == 1


def test_target_keeps_watchdog(tmp_path, monkeypatch):
    # a target exits promptly; the watchdog must stay armed to guard save/exit.
    assert _run_coord_as_rank(monkeypatch, tmp_path, rank=1, targets=[1, 2]) == 0


def test_empty_manifest_noop_cancels_watchdog(tmp_path, monkeypatch):
    # empty target set is a no-op that returns to training, so the signalled rank
    # must disarm its watchdog too.
    assert _run_coord_as_rank(monkeypatch, tmp_path, rank=0, targets=[]) == 1


def test_watchdog_cancel_prevents_force_exit(monkeypatch):
    import fluidcr
    import time as _t

    monkeypatch.setattr(fluidcr, "_SIGUSR1_WATCHDOG_TIMEOUT", 1)
    fluidcr._start_watchdog_thread()
    assert fluidcr._active_watchdog_cancel is not None
    fluidcr.cancel_checkpoint_watchdog()
    assert fluidcr._active_watchdog_cancel.is_set()
    # Outlive the (now-cancelled) 1s timeout: if cancellation were broken the
    # watchdog would os._exit(99) here and crash the test process.
    _t.sleep(1.3)
