"""What the Hugging Face Trainer knows about the run, across a checkpoint.

The weights come back; TrainerState does not. The loss curve restarts empty,
the first loss logged after a restore is divided by the wrong number of steps,
and anything keyed off the history -- early stopping, best-model tracking,
the reported train_loss -- starts over.

    pytest tests/test_hf_trainer_state_resume.py
"""

import os
import sys
import weakref

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import fluidcr  # noqa: E402,F401
from fluidcr import hf_integration  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(pt, "_tracked_scalers", [])
    monkeypatch.setattr(pt, "_dataloader_skip", 0)
    monkeypatch.setattr(pt, "_steps_per_epoch", None)
    monkeypatch.setattr(pt, "_saved_epoch", 0)
    monkeypatch.setattr(hf_integration, "_pending_trainer_state", None)
    yield


class Blocks(torch.utils.data.Dataset):
    def __init__(self, n=64, seq=8, vocab=64):
        g = torch.Generator().manual_seed(0)
        self.data = torch.randint(0, vocab, (n, seq), generator=g)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, i):
        ids = self.data[i]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}


def tiny_llm():
    """A randomly initialised Llama small enough to train in a test, built offline."""
    config = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
    )
    return transformers.AutoModelForCausalLM.from_config(config)


def make_trainer(tmp_path, max_steps=6):
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=2,
        max_steps=max_steps,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
    )
    return transformers.Trainer(model=tiny_llm(), args=args, train_dataset=Blocks())


def test_checkpoint_carries_the_trainer_state(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.train()

    payload = pt._checkpoint_payload()

    saved = payload["extras"]["hf_trainer_state"]
    assert saved["global_step"] == 6
    assert len(saved["log_history"]) >= 6


def test_the_loss_curve_continues_instead_of_restarting(tmp_path):
    first = make_trainer(tmp_path)
    first.train()
    payload = pt._checkpoint_payload()
    history_before = len(first.state.log_history)

    resumed = make_trainer(tmp_path / "second")
    pt._tracked_models = [weakref.ref(resumed.model)]
    pt._tracked_optimizers = []
    hf_integration.adopt_trainer_state(payload["extras"]["hf_trainer_state"], resumed)

    assert len(resumed.state.log_history) == history_before
    assert resumed.state.global_step == 6


def test_the_first_loss_logged_after_a_restore_is_not_divided_by_the_whole_run(tmp_path):
    """HF divides the running loss by (global_step - _globalstep_last_logged).

    The running loss itself is a local of the training loop, so it starts at
    zero in the new process. The denominator has to start there too, whatever
    a checkpoint happens to carry -- and one written by an older FluidCR does
    carry a value, taken between the step counter moving and that step being
    logged, so it is routinely behind.
    """
    first = make_trainer(tmp_path)
    first.train()
    saved = pt._checkpoint_payload()["extras"]["hf_trainer_state"]
    saved["_globalstep_last_logged"] = saved["global_step"] - 1

    resumed = make_trainer(tmp_path / "second")
    hf_integration.adopt_trainer_state(saved, resumed)

    assert resumed._globalstep_last_logged == resumed.state.global_step


def test_the_manual_callback_restores_the_trainer_state_too(tmp_path):
    """The manual entry point is the escape hatch; it must not restore less."""
    first = make_trainer(tmp_path)
    first.train()
    payload = pt._checkpoint_payload()
    history_before = len(first.state.log_history)

    resumed = make_trainer(tmp_path / "second")
    hf_integration.park_trainer_state(payload["extras"]["hf_trainer_state"])
    callback = hf_integration.get_fluidcr_callback()
    callback.trainer = resumed
    callback.on_train_begin(resumed.args, resumed.state, transformers.TrainerControl())

    assert len(resumed.state.log_history) == history_before
    assert resumed.state.global_step == 6


def test_the_integration_does_not_build_a_second_train_dataloader(tmp_path, monkeypatch):
    """Building one means another sampler, collator and worker pool, every run.

    The Trainer already hands its own dataloader to set_initial_training_values,
    which is where the epoch length can be read instead.
    """
    trainer = make_trainer(tmp_path, max_steps=2)
    built = []
    original = type(trainer).get_train_dataloader
    monkeypatch.setattr(
        type(trainer),
        "get_train_dataloader",
        lambda self: (built.append(1), original(self))[1],
    )

    trainer.train()

    assert len(built) == 1
