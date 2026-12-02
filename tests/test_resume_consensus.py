"""Ranks agree on whether they are resuming, and from where.

Each rank reads its own checkpoint. A rank that finds none carries on from step
zero, which is right for a fresh job and wrong for one rank of a migration: its
peers resume at step N, it starts over, and from then on they issue different
numbers of collectives. The job does not fail -- it hangs, or trains one rank
from scratch, and says nothing.

Runs over gloo on CPU.

    pytest tests/test_resume_consensus.py
"""

import os
import sys

import pytest

torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _worker(rank, world_size, steps_by_rank, port, ret):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["FLUIDCR_DISTRIBUTED"] = "1"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    from fluidcr.backends.pytorch import check_resume_consensus

    try:
        check_resume_consensus(steps_by_rank[rank])
        ret[rank] = "agreed"
    except Exception as exc:
        ret[rank] = f"{type(exc).__name__}: {exc}"
    dist.barrier()
    dist.destroy_process_group()


def _run(steps_by_rank, port):
    mgr = mp.Manager()
    ret = mgr.dict()
    mp.spawn(_worker, args=(len(steps_by_rank), steps_by_rank, port, ret),
             nprocs=len(steps_by_rank), join=True)
    return dict(ret)


def test_ranks_that_resumed_from_the_same_step_agree():
    assert set(_run([12, 12], 29731).values()) == {"agreed"}


def test_a_rank_that_found_no_checkpoint_stops_the_job():
    results = _run([12, 0], 29732)

    assert all("RuntimeError" in r for r in results.values()), results
    assert any("0" in r and "12" in r for r in results.values()), results


def test_a_fresh_job_where_no_rank_resumed_is_not_disturbed():
    assert set(_run([0, 0], 29733).values()) == {"agreed"}


def _partial_worker(rank, world_size, port, ret):
    """Only one rank restarts; the other survives in place, as in a partial migration."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["FLUIDCR_DISTRIBUTED"] = "1"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    from fluidcr.backends import pytorch as pt

    try:
        if rank == 0:
            # The migrating rank rebuilds and reads its checkpoint. A survivor
            # is mid-flight here and issues nothing, so this must not be a
            # collective -- it would block on a peer that is not coming.
            pt._checkpoint_loaded = False
            pt._try_load_checkpoint()
        ret[rank] = "reached the rendezvous"
    except Exception as exc:
        ret[rank] = f"{type(exc).__name__}: {exc}"
    dist.barrier()
    dist.destroy_process_group()


def test_reading_a_checkpoint_is_not_a_collective():
    """A survivor never re-reads one, so the restore path must not wait on peers."""
    mgr = mp.Manager()
    ret = mgr.dict()
    mp.spawn(_partial_worker, args=(2, 29734, ret), nprocs=2, join=True)

    assert set(dict(ret).values()) == {"reached the rendezvous"}, dict(ret)
