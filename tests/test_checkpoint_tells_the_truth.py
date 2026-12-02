"""The metadata beside a checkpoint describes the checkpoint that exists.

Two ways it did not. The sidecar was written against the shared-volume path
even when the payload went into the Launcher's memory, so a file that was never
written had a .meta.json claiming a step -- and that sidecar is what the
controller reads to check the ranks agree before a restore. And the Launcher
accepted any non-empty descriptor, so a save cut short by the watchdog or by
memory pressure was handed to the next Worker as if it were whole.

    pytest tests/test_checkpoint_tells_the_truth.py
"""

import json
import os
import sys
import weakref

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

import fluidcr  # noqa: E402,F401
from fluidcr import _config, launcher  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_schedulers", [])
    monkeypatch.setattr(pt, "_tracked_scalers", [])
    monkeypatch.setattr(pt, "_collect_rng_states", lambda: {})
    model = torch.nn.Linear(8, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    pt._tracked_models = [weakref.ref(model)]
    pt._tracked_optimizers = [weakref.ref(opt)]
    yield model, opt


def test_the_sidecar_says_the_payload_is_not_a_file_here(fresh_state, tmp_path, monkeypatch):
    """On the handover path the payload is in memory, not at this path.

    The sidecar is the only way a torch-free reader -- fluidcr-ctrl, the
    operator -- learns which step this rank reached, so it is still written.
    What it must not do is let anyone read it as proof that a checkpoint file
    is there.
    """
    fd = launcher._memfd_create("fluidcr-test-save")
    monkeypatch.setenv(_config.SAVE_FD_ENV, str(fd))
    path = str(tmp_path / "latest.pt")

    pt._save_checkpoint(path)

    assert not os.path.exists(path)
    with open(path + ".meta.json") as fh:
        meta = json.load(fh)
    assert meta["payload"] == "handover"
    assert meta["global_step"] == 0


def test_a_checkpoint_on_the_volume_says_so(fresh_state, tmp_path, monkeypatch):
    monkeypatch.delenv(_config.SAVE_FD_ENV, raising=False)
    monkeypatch.setattr(pt, "inherited_fd", lambda name: None)
    path = str(tmp_path / "latest.pt")

    pt._save_checkpoint(path)

    with open(path + ".meta.json") as fh:
        assert json.load(fh)["payload"] == "file"


def test_a_checkpoint_on_the_volume_still_gets_its_sidecar(fresh_state, tmp_path, monkeypatch):
    monkeypatch.delenv(_config.SAVE_FD_ENV, raising=False)
    monkeypatch.setattr(pt, "inherited_fd", lambda name: None)
    path = str(tmp_path / "latest.pt")

    pt._save_checkpoint(path)

    assert os.path.exists(path)
    with open(path + ".meta.json") as fh:
        assert "global_step" in json.load(fh)


def test_a_truncated_handover_is_not_offered_to_the_next_worker(tmp_path):
    whole = launcher._memfd_create("fluidcr-test-whole")
    os.write(whole, b"a payload and its trailer")
    launcher._seal_checkpoint(whole)
    truncated = launcher._memfd_create("fluidcr-test-cut")
    os.write(truncated, b"a payload cut short")

    assert launcher._checkpoint_held(whole) is True
    assert launcher._checkpoint_held(truncated) is False

    launcher._strip_seal(whole)
    os.lseek(whole, 0, os.SEEK_SET)
    assert os.read(whole, 1024) == b"a payload and its trailer", (
        "the next Worker must be handed exactly what was saved"
    )
