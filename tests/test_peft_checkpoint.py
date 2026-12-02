"""A LoRA run checkpoints its adapter, not the base model it is frozen onto.

PeftModel.state_dict() returns everything, frozen base weights included, so a
migration moved the whole model when the trained delta was a rounding error
next to it -- on an 8B model, 16 GB per round for ~40 MB of adapter. The base
comes back from wherever the training script loads it, exactly as it did on the
first run.

    pytest tests/test_peft_checkpoint.py
"""

import os
import sys
import weakref

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

import fluidcr  # noqa: E402,F401
from fluidcr.backends import pytorch as pt  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(pt, "_tracked_scalers", [])
    monkeypatch.setattr(pt, "_steps_per_epoch", None)
    monkeypatch.setattr(pt, "_collect_rng_states", lambda: {})
    yield


def base_model():
    config = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
    )
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(config)


def lora_model():
    config = peft.LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    )
    model = peft.get_peft_model(base_model(), config)
    pt._tracked_models = [weakref.ref(model)]
    return model


def saved_state(model):
    return pt._checkpoint_payload()["models"][0]["state_dict"]


def test_the_checkpoint_holds_the_adapter_and_not_the_base_model():
    model = lora_model()
    whole = sum(p.numel() for p in model.parameters())
    adapter = sum(p.numel() for p in model.parameters() if p.requires_grad)

    saved = saved_state(model)

    assert sum(v.numel() for v in saved.values()) == adapter
    assert adapter < whole / 10


def test_the_adapter_comes_back_as_it_was_saved():
    model = lora_model()
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p))
    trained = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    payload = pt._checkpoint_payload()

    fresh = lora_model()
    entry = payload["models"][0]
    pt._load_model_state_dict(fresh, entry["state_dict"], entry.get("format"))

    for name, value in fresh.named_parameters():
        if value.requires_grad:
            assert torch.equal(value, trained[name]), name


def test_a_base_parameter_left_trainable_is_not_dropped():
    """Off the usual LoRA contract, but silently losing it would be worse."""
    model = lora_model()
    base_param = model.base_model.model.model.embed_tokens.weight
    base_param.requires_grad_(True)

    saved = saved_state(model)

    assert sum(v.numel() for v in saved.values()) >= sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
