"""An FSDP-wrapped model is checkpointed through FSDP, not around it.

_unwrap_model strips every ``.module`` it finds, which takes an
FullyShardedDataParallel wrapper off and calls state_dict() on the module
underneath. FSDP has replaced that module's parameters with one flat tensor, so
what comes back is ``{'_flat_param': ...}`` -- and under FULL_SHARD it is only
this rank's half of it, under a key that says nothing about which half.
Measured on two V100s: 65792 of the model's 131584 elements per rank.

    pytest tests/test_fsdp_checkpoint.py
"""

import os
import sys
import weakref

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

import fluidcr  # noqa: E402,F401
from fluidcr.backends import pytorch as pt  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="FSDP needs a device and a process group"
)


@pytest.fixture
def one_rank_group(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29599")
    already = dist.is_initialized()
    if not already:
        dist.init_process_group("nccl", rank=0, world_size=1)
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(pt, "_tracked_scalers", [])
    monkeypatch.setattr(pt, "_collect_rng_states", lambda: {})
    yield
    if not already and dist.is_initialized():
        dist.destroy_process_group()


def build_wrapped():
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32)
    ).cuda()
    expected = sorted(model.state_dict())
    wrapped = FSDP(model, device_id=torch.cuda.current_device())
    pt._tracked_models = [weakref.ref(wrapped)]
    return wrapped, expected


def test_the_checkpoint_holds_the_models_own_parameters(one_rank_group):
    wrapped, expected = build_wrapped()

    payload = pt._checkpoint_payload()

    saved = payload["models"][0]["state_dict"]
    assert sorted(saved) == expected
    assert "_flat_param" not in saved
    assert wrapped is not None


def test_the_checkpoint_holds_the_whole_model(one_rank_group):
    wrapped, _expected = build_wrapped()
    whole = sum(p.numel() for p in wrapped.parameters())

    payload = pt._checkpoint_payload()

    saved = payload["models"][0]["state_dict"]
    assert sum(v.numel() for v in saved.values()) == whole
