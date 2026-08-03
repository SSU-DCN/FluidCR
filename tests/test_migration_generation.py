"""Generation-scoped rendezvous namespace for post-migration PG rebuilds.

Background -- the bug these tests lock down:

A survivor rank rebuilds its process group after a partial migration
(``survivor_pause_and_rebuild``).  Three PyTorch behaviours conspire to make the
rebuilt PG land on the *previous* round's store keys:

  * ``rendezvous.py`` creates the rank-0 ``TCPStore`` with ``multi_tenant=True``,
    so ``destroy_process_group()`` + re-init hands back the *same* server -- every
    key from the previous round is still there.
  * ``destroy_process_group()`` resets ``_world.group_count = 0``, so the rebuilt
    default PG gets the same ``PrefixStore`` name as the first one.
  * ``ProcessGroupNCCL``'s ``ncclCommCounter_`` restarts at 0, so the key holding
    the ``ncclUniqueId`` is byte-identical to the previous round's.

The result: ``broadcastUniqueNCCLID``'s ``store->get(key)`` finds the key already
populated and returns the *stale* ID instead of blocking for the new one.  The
non-root survivor then bootstraps against rank-0's destroyed socket and dies with
``socketPollConnect: ... Connection refused`` / ``ncclRemoteError``.

Scoping the store by a shared, monotonic migration *generation* keeps every
round's key namespace virgin, so ``get()`` blocks as intended.

These tests are single-process on purpose (no ``mp.spawn``): they exercise the
store namespacing and the counter, which is where the bug lives.
"""

import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_TIMEOUT = timedelta(seconds=10)


# ---------------------------------------------------------------------------
# The hazard being defended against
# ---------------------------------------------------------------------------


def test_raw_store_reuse_keeps_previous_round_keys():
    """torch's multi-tenant TCPStore returns the same server on re-creation.

    This is why an unscoped key namespace is *deterministically* reused across a
    destroy/re-init cycle -- not merely racy.
    """
    from torch.distributed.rendezvous import _create_c10d_store

    first = _create_c10d_store("127.0.0.1", 45872, 0, 1, _TIMEOUT)
    first.set("default_pg/0/0", b"round-1-nccl-unique-id")

    # What `init_process_group` does again after `destroy_process_group()`.
    second = _create_c10d_store("127.0.0.1", 45872, 0, 1, _TIMEOUT)

    assert second.check(["default_pg/0/0"]), (
        "expected torch's multi_tenant TCPStore to hand back the same server; "
        "if this fails the premise of the generation scoping changed"
    )


# ---------------------------------------------------------------------------
# Generation counter
# ---------------------------------------------------------------------------


def test_generation_defaults_to_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import distributed as d

    assert d.generation_path() == str(tmp_path / "migration-generation")
    assert d.read_generation() == 0


def test_generation_bumps_monotonically(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import distributed as d

    seen = [d.bump_generation() for _ in range(3)]

    assert seen == sorted(set(seen)), f"not strictly increasing: {seen}"
    assert d.read_generation() == seen[-1]


def test_generation_survives_a_lost_counter_file(tmp_path, monkeypatch):
    """Losing the file must not send the namespace back onto used keys.

    Wiping the PVC while rank 0 keeps running would send a plain 1,2,3 counter back
    to 1 -- and rank-0's still-live store server holds generation 1's keys, which is
    the stale-ncclUniqueId failure all over again. Rounds are seconds-to-minutes
    apart, so a clock-seeded value clears every namespace an earlier round used.
    """
    import time

    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import distributed as d

    now = int(time.time())
    used_by_earlier_rounds = {now - 600, now - 300, now - 5}

    assert not os.path.exists(d.generation_path())  # the PVC wipe
    assert d.read_generation() == 0

    after_wipe = d.bump_generation()
    assert after_wipe > max(used_by_earlier_rounds), (
        f"generation {after_wipe} reuses a namespace from "
        f"{sorted(used_by_earlier_rounds)}"
    )


def test_generation_recovers_from_a_backwards_clock(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import distributed as d

    far_future = int(2**31)
    with open(d.generation_path(), "w") as fh:
        fh.write(str(far_future))

    assert d.bump_generation() == far_future + 1


def test_generation_unreadable_defaults_to_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import distributed as d

    with open(d.generation_path(), "w") as fh:
        fh.write("not-a-number")

    assert d.read_generation() == 0


def test_generation_bump_recovers_from_corrupt_file(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import distributed as d

    with open(d.generation_path(), "w") as fh:
        fh.write("garbage")

    assert d.bump_generation() > 0
    assert d.read_generation() > 0


def test_clear_keeps_the_generation_counter(tmp_path, monkeypatch):
    """``fluidcr-ctrl clear`` drops the manifest but must keep the generation.

    Resetting it to 0 would put the next rebuild back on the first generation's
    store keys -- reintroducing the stale-ncclUniqueId failure.
    """
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    from fluidcr import ctrl
    from fluidcr import distributed as d

    d.write_manifest([1])
    generation = d.bump_generation()

    ctrl.resume_all_pending()

    assert not os.path.exists(d.manifest_path())
    assert d.read_generation() == generation


# ---------------------------------------------------------------------------
# Generation-scoped store
# ---------------------------------------------------------------------------


def test_scoped_store_hides_previous_generation_keys(tmp_path, monkeypatch):
    """The regression test: a rebuilt PG must not see the old ncclUniqueId."""
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "45873")
    from fluidcr import distributed as d

    gen0 = d.generation_scoped_store(0, 1, _TIMEOUT)
    gen0.set("default_pg/0/0", b"round-1-nccl-unique-id")
    assert gen0.check(["default_pg/0/0"])

    d.bump_generation()
    gen1 = d.generation_scoped_store(0, 1, _TIMEOUT)

    assert not gen1.check(["default_pg/0/0"]), (
        "the rebuilt process group can still read the previous generation's "
        "ncclUniqueId -- get() would return a dead bootstrap address"
    )


def test_scoped_store_get_blocks_instead_of_returning_stale(tmp_path, monkeypatch):
    """The mechanism, stated as the rendezvous protocol assumes it.

    ``broadcastUniqueNCCLID`` relies on ``get()`` *waiting* for the root to publish
    the new ID. Under a reused namespace it returned immediately with the previous
    round's dead bootstrap address; under a scoped one it waits.
    """
    import pytest

    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "45880")
    from fluidcr import distributed as d

    gen0 = d.generation_scoped_store(0, 1, _TIMEOUT)
    gen0.set("default_pg/0/0", b"round-1-nccl-unique-id")
    assert gen0.get("default_pg/0/0") == b"round-1-nccl-unique-id"

    d.bump_generation()
    gen1 = d.generation_scoped_store(0, 1, _TIMEOUT)
    gen1.set_timeout(timedelta(milliseconds=300))

    with pytest.raises(Exception):
        gen1.get("default_pg/0/0")


def test_patched_init_process_group_scopes_a_real_backend(tmp_path, monkeypatch):
    """End-to-end through the patched entry point with a live gloo PG."""
    import torch
    import torch.distributed as dist

    _distributed_env(monkeypatch, tmp_path, port="45881")
    import fluidcr  # noqa: F401 -- installs the init_process_group patch
    from fluidcr import distributed as d

    d.bump_generation()
    assert dist.init_process_group.__wrapped__ is not None  # patch is installed

    dist.init_process_group(backend="gloo")
    try:
        assert dist.is_initialized()
        t = torch.ones(1)
        dist.all_reduce(t)
        assert t.item() == 1.0

        # The PG's keys live under this generation, not the bare default namespace.
        scoped = d.generation_scoped_store(0, 1, _TIMEOUT)
        scoped.set("probe", b"1")
        from torch.distributed.rendezvous import _create_c10d_store

        raw = _create_c10d_store("127.0.0.1", 45881, 0, 1, _TIMEOUT)
        assert raw.check([f"fluidcr-gen{d.read_generation()}/default_pg/probe"])
        assert not raw.check(["default_pg/probe"])
    finally:
        dist.destroy_process_group()


def test_scoped_store_is_stable_within_a_generation(tmp_path, monkeypatch):
    """Ranks that build the store separately in the same round must agree."""
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "45874")
    from fluidcr import distributed as d

    d.bump_generation()
    a = d.generation_scoped_store(0, 1, _TIMEOUT)
    a.set("shared", b"v")
    b = d.generation_scoped_store(0, 1, _TIMEOUT)

    assert b.check(["shared"])
    assert b.get("shared") == b"v"


# ---------------------------------------------------------------------------
# init_process_group kwargs scoping
# ---------------------------------------------------------------------------


def _distributed_env(monkeypatch, tmp_path, port="45875"):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", port)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def test_scope_kwargs_injects_store_rank_and_world_size(tmp_path, monkeypatch):
    _distributed_env(monkeypatch, tmp_path)
    from fluidcr import distributed as d

    kwargs = d.scope_init_process_group_kwargs((), {})

    assert kwargs["rank"] == 0
    assert kwargs["world_size"] == 1
    assert kwargs["store"] is not None


def test_scope_kwargs_noop_when_not_distributed(tmp_path, monkeypatch):
    _distributed_env(monkeypatch, tmp_path, port="45876")
    monkeypatch.delenv("FLUIDCR_DISTRIBUTED")
    from fluidcr import distributed as d

    assert d.scope_init_process_group_kwargs((), {}) == {}


def test_scope_kwargs_respects_a_caller_supplied_store(tmp_path, monkeypatch):
    _distributed_env(monkeypatch, tmp_path, port="45877")
    from fluidcr import distributed as d

    sentinel = object()
    kwargs = d.scope_init_process_group_kwargs((), {"store": sentinel})

    assert kwargs["store"] is sentinel


def test_scope_kwargs_respects_an_explicit_init_method(tmp_path, monkeypatch):
    _distributed_env(monkeypatch, tmp_path, port="45878")
    from fluidcr import distributed as d

    kwargs = d.scope_init_process_group_kwargs((), {"init_method": "tcp://h:1"})

    assert "store" not in kwargs


def test_scope_kwargs_noop_without_rank_env(tmp_path, monkeypatch):
    _distributed_env(monkeypatch, tmp_path, port="45879")
    monkeypatch.delenv("RANK")
    from fluidcr import distributed as d

    assert d.scope_init_process_group_kwargs((), {}) == {}
