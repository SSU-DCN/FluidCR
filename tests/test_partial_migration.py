import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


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
    assert all(v == 2 for v in _run_modes({0: 0, 1: 2}).values())


def test_mode_full_when_checkpoint_only():
    assert all(v == 1 for v in _run_modes({0: 0, 1: 1}).values())


def test_mode_none_when_idle():
    assert all(v == 0 for v in _run_modes({0: 0, 1: 0}).values())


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


def test_migrate_local_sends_sigusr2(monkeypatch):
    import signal as _signal
    from fluidcr import ctrl

    sent = []
    monkeypatch.setattr(ctrl, "registered_worker_pids", lambda: {111: 222})
    monkeypatch.setattr(ctrl, "_pid_uses_gpu", lambda pid: True)
    monkeypatch.setattr(ctrl.os, "kill", lambda pid, sig: sent.append((pid, sig)))

    ctrl.migrate_local()
    assert sent == [(222, _signal.SIGUSR2)]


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
