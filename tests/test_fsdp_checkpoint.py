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


def test_a_lora_model_under_fsdp_is_saved_through_fsdp(one_rank_group):
    """accelerate wraps the PEFT model in FSDP, so FSDP is the outer one.

    The adapter-only shortcut must not be taken there: it reads
    model.parameters(), which under sharding is a flat local shard rather than
    the adapter.
    """
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    config = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
    )
    inner = peft.get_peft_model(
        transformers.AutoModelForCausalLM.from_config(config).cuda(),
        peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                        task_type="CAUSAL_LM"),
    )
    # use_orig_params is what a real LoRA run needs: FSDP1 refuses to flatten a
    # group whose parameters do not agree on requires_grad, and a PEFT model's
    # frozen base sits next to its trainable adapter.
    wrapped = FSDP(inner, device_id=torch.cuda.current_device(), use_orig_params=True)

    state, fmt = pt._model_state_dict(wrapped)

    assert fmt is None
    assert "_flat_param" not in state
    assert any("lora" in key for key in state)


def test_the_resume_consensus_runs_on_the_backends_own_device(one_rank_group, monkeypatch):
    """NCCL refuses a CPU tensor, and the collective must not pick one.

    This is the same trap device_map="auto" sets for the checkpoint rendezvous:
    taking the device from the first parameter can hand NCCL a CPU tensor,
    which raises on every step and is then swallowed.
    """
    monkeypatch.setenv("FLUIDCR_DISTRIBUTED", "1")

    pt.check_resume_consensus(5)  # one rank, so it must agree with itself


def test_the_collective_device_matches_an_nccl_group(one_rank_group):
    device = pt.collective_device()

    assert device.type == "cuda"
