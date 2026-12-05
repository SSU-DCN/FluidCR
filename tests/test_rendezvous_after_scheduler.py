"""The coordinated rendezvous waits for the update to be fully recorded.

The rendezvous used to run at the end of optimizer.step(). A hand-written loop
steps its LR scheduler after that, so a rank that checkpointed there resumed
with the scheduler one step behind its optimizer -- while a survivor of the
same partial migration went on to step its scheduler. Measured on a 4-rank
FSDP2 job (ranks 2,3 migrated at step 80): the survivors logged global step 85
where the restored ranks logged 84, at the same batch.

Also: FSDP2 state is one rank's shard, so a payload is refused on another rank.

    pytest tests/test_rendezvous_after_scheduler.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

import fluidcr  # noqa: E402,F401
from fluidcr import _safepoint  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402


@pytest.fixture
def rendezvous(monkeypatch):
    """Record (optimizer steps, scheduler steps) at every rendezvous."""
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(_safepoint, "_depth", 0)
    monkeypatch.setattr(_safepoint, "_deferred", None)
    seen = []
    monkeypatch.setattr(pt, "_maybe_coordinated_checkpoint", lambda opt: seen.append(opt))
    return seen


def build(schedule="per-update"):
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    if schedule == "per-update":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0 / (1 + step))
    else:
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    return model, opt, sched


def update(model, opt):
    model(torch.randn(2, 4)).sum().backward()
    opt.step()
    opt.zero_grad()


def test_the_rendezvous_happens_after_the_scheduler_has_stepped(rendezvous):
    model, opt, sched = build()
    counts = []
    rendezvous_at = lambda o: counts.append((o._fluidcr_step, sched.last_epoch))  # noqa: E731
    pt._maybe_coordinated_checkpoint = rendezvous_at
    for _ in range(5):
        update(model, opt)
        sched.step()
    assert counts == [(n, n) for n in range(1, 6)]


def test_a_scheduler_that_steps_per_epoch_still_meets_once_per_update(rendezvous):
    model, opt, sched = build("per-epoch")
    for epoch in range(2):
        for _ in range(3):
            update(model, opt)
        sched.step()
    # One rendezvous per update: the first one waits for the scheduler and
    # gives up at the next update; after that the hold is never taken again.
    assert len(rendezvous) == 6
    assert _safepoint._depth == 0


def test_without_a_scheduler_the_rendezvous_is_at_the_optimizer_step(rendezvous):
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for n in range(1, 4):
        update(model, opt)
        assert len(rendezvous) == n


class FakeShard:
    """Duck-types a DTensor for _holds_sharded_state."""

    device_mesh = object()
    placements = ()


def test_a_sharded_payload_is_refused_on_another_rank(monkeypatch):
    monkeypatch.setattr(pt, "_dist_identity", lambda: {"rank": 3, "world_size": 4})
    monkeypatch.setattr(pt, "_strict_resume", lambda: True)
    ckpt = {
        "dist": {"rank": 2, "world_size": 4},
        "models": [{"idx": 0, "cls": "FSDPNet", "state_dict": {"w": FakeShard()}}],
    }
    with pytest.raises(RuntimeError, match=r"shards \(FSDP2/tensor parallel\) of rank 2 of 4"):
        pt._apply_checkpoint_payload(ckpt)


def test_an_unsharded_payload_may_move_between_ranks(monkeypatch):
    monkeypatch.setattr(pt, "_dist_identity", lambda: {"rank": 3, "world_size": 4})
    ckpt = {"dist": {"rank": 2, "world_size": 4}, "models": [{"state_dict": {"w": torch.zeros(1)}}]}
    assert not pt._holds_sharded_state(ckpt)


def test_a_cycled_momentum_is_restored_with_the_learning_rate(monkeypatch):
    """OneCycleLR schedules betas[0] too; building it after a restore reset it to step 0."""
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(pt, "_collect_rng_states", lambda: {})
    monkeypatch.setattr(pt, "_maybe_coordinated_checkpoint", lambda opt: None)

    def build():
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 4)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        return model, opt

    model, opt = build()
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=100)
    for _ in range(10):
        update(model, opt)
        sched.step()
    saved = [dict(g, params=None) for g in opt.param_groups]
    payload = pt._checkpoint_payload()

    pt._tracked_models[:] = []
    pt._tracked_optimizers[:] = []
    pt._tracked_schedulers[:] = []
    model2, opt2 = build()
    pt._apply_checkpoint_payload(payload)
    torch.optim.lr_scheduler.OneCycleLR(opt2, max_lr=1e-3, total_steps=100)
    assert [dict(g, params=None) for g in opt2.param_groups] == saved
