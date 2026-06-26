"""Test the coordinated-checkpoint rendezvous (the fix for the Phase-1 NCCL
drain bug -- see examples/ray/with-fluidcr/README.md).

The core guarantee: at the optimizer-step boundary, all ranks all-reduce(MAX)
the per-rank "checkpoint requested" flag, so if *any* rank was asked to
checkpoint, *every* rank agrees -- without issuing a barrier from the async
signal handler (which raced the in-flight DDP gradient all-reduce and produced
"message truncated: receiving N bytes instead of M").

Runs over the gloo backend on CPU, so no GPU/NCCL is required. Requires torch.

    python tests/test_coordinated_checkpoint.py     # direct
    pytest tests/test_coordinated_checkpoint.py      # if pytest available
"""

import os
import sys

try:
    import pytest

    torch = pytest.importorskip("torch")
except ImportError:  # allow direct execution without pytest installed
    import torch

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _worker(rank: int, world_size: int, requested_by_rank, expected: bool, ret) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29555"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    from fluidcr.backends.pytorch import _coordinate_checkpoint_request

    device = torch.device("cpu")
    result = _coordinate_checkpoint_request(device, requested_by_rank[rank])

    # Every rank must reach the same decision.
    ret[rank] = result
    dist.barrier()
    dist.destroy_process_group()
    assert result == expected, (
        f"rank {rank}: got {result}, expected {expected} "
        f"(requested={requested_by_rank})"
    )


def _run_case(requested_by_rank, expected):
    world_size = len(requested_by_rank)
    mgr = mp.Manager()
    ret = mgr.dict()
    mp.spawn(
        _worker,
        args=(world_size, requested_by_rank, expected, ret),
        nprocs=world_size,
        join=True,
    )
    assert all(ret[r] == expected for r in range(world_size)), dict(ret)


def test_one_rank_requests_all_checkpoint():
    """Rank 1 alone asks -> both ranks agree to checkpoint (the original
    'only one rank got SIGUSR1' hang is gone -- the flag propagates)."""
    _run_case({0: False, 1: True}, expected=True)


def test_no_rank_requests_none_checkpoint():
    """Steady state: nobody asked, nobody checkpoints."""
    _run_case({0: False, 1: False}, expected=False)


def test_all_ranks_request_all_checkpoint():
    """Both got SIGUSR1 (the README's parallel-exec case) -> both checkpoint."""
    _run_case({0: True, 1: True}, expected=True)


def _integration_worker(rank, world_size, requested_by_rank, ret):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29556"
    os.environ["FLUIDCR_DISTRIBUTED"] = "1"
    # Unrelated to this fix: FluidCR's builtins.range patch trips torch._dynamo's
    # `slice | range` annotation on torch>=2.12 (range is no longer a type).
    # backward() lazily imports _dynamo, so disable that patch for this test.
    os.environ["FLUIDCR_DISABLE_EPOCH_RANGE_PATCH"] = "1"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    import fluidcr  # installs the optimizer.step patch

    # Stub the terminal save+exit so the step wrapper is observable.
    fired = {"n": 0}
    fluidcr.perform_checkpoint_and_exit = lambda backend=None: fired.__setitem__(
        "n", fired["n"] + 1
    )

    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    # A few "clean" steps: nobody requested -> wrapper must NOT trigger a save.
    for _ in range(3):
        opt.zero_grad()
        model(torch.randn(2, 4)).sum().backward()
        opt.step()
    clean = fired["n"]

    if requested_by_rank[rank]:
        fluidcr.request_checkpoint()

    # One more step after the (possibly one-sided) request: ranks must agree.
    opt.zero_grad()
    model(torch.randn(2, 4)).sum().backward()
    opt.step()

    ret[rank] = (clean, fired["n"])
    dist.barrier()
    dist.destroy_process_group()


def test_step_wrapper_triggers_coordinated_save_on_one_sided_request():
    """End-to-end through optimizer.step(): rank 1 alone requests; both ranks'
    wrappers must invoke the save path exactly once, and not before."""
    world_size = 2
    mgr = mp.Manager()
    ret = mgr.dict()
    mp.spawn(
        _integration_worker,
        args=(world_size, {0: False, 1: True}, ret),
        nprocs=world_size,
        join=True,
    )
    for r in range(world_size):
        clean, after = ret[r]
        assert clean == 0, f"rank {r} saved during clean steps ({clean})"
        assert after == 1, f"rank {r} expected exactly one save, got {after}"


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    test_no_rank_requests_none_checkpoint()
    print("PASS: no request -> no checkpoint")
    test_one_rank_requests_all_checkpoint()
    print("PASS: one request -> all checkpoint")
    test_all_ranks_request_all_checkpoint()
    print("PASS: all request -> all checkpoint")
    test_step_wrapper_triggers_coordinated_save_on_one_sided_request()
    print("PASS: optimizer.step() wrapper triggers coordinated save (one-sided request)")
    print("ALL TESTS PASSED")
