"""A restore deserializes the checkpoint once, not once per reader.

The Hugging Face Trainer asks for the saved epoch before the optimizer that
triggers the real restore exists, so the checkpoint used to be deserialized
twice. For an MLP that is free; for an LLM it is the whole payload -- weights
and AdamW state -- read, allocated and thrown away before the read that counts.

    pytest tests/test_restore_reads_once.py
"""

import os
import sys
import weakref

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

import fluidcr  # noqa: E402,F401
from fluidcr import _config  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402


@pytest.fixture
def saved_checkpoint(tmp_path, monkeypatch):
    """A real checkpoint on disk, and a process that has not read it yet."""
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(pt, "_tracked_scalers", [])
    monkeypatch.setattr(pt, "_steps_per_epoch", 10)
    monkeypatch.setattr(pt, "_batches_consumed", 0)
    monkeypatch.setattr(pt, "_batches_at_last_update", 30)
    monkeypatch.setattr(pt, "_saved_epoch", 0)
    monkeypatch.setattr(pt, "inherited_fd", lambda name: None)

    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    pt._tracked_models = [weakref.ref(model)]
    pt._tracked_optimizers = [weakref.ref(opt)]
    path = str(tmp_path / "latest.pt")
    pt._save_checkpoint(path)

    monkeypatch.setattr(_config, "CHECKPOINT_PATH", path)
    monkeypatch.setattr(pt, "_checkpoint_loaded", False)
    monkeypatch.setattr(pt, "_cached_checkpoint", None, raising=False)
    return model, opt


def test_the_peek_and_the_restore_share_one_read(saved_checkpoint, monkeypatch):
    reads = []
    original = pt._read_checkpoint
    monkeypatch.setattr(
        pt, "_read_checkpoint", lambda: (reads.append(1), original())[1]
    )

    assert pt.peek_checkpoint_epoch_resume() == (3, 0)
    pt._try_load_checkpoint()

    assert len(reads) == 1


def test_the_restore_still_works_without_a_peek(saved_checkpoint):
    pt._try_load_checkpoint()

    assert pt._saved_epoch == 3
