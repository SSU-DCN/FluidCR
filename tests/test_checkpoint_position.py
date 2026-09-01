"""Test that a checkpoint records the position of the run that is training.

A script process trains once and exits, so the first optimizer it creates is
also the only one. A notebook worker is long-lived: it executes the training
cell again when the user re-runs it, and once more for every replay after a
migration. Each execution builds a fresh model and optimizer, so by the second
run the process is tracking two optimizers -- and the old one is not
collected promptly, because the step() wrapper makes every optimizer part of a
reference cycle.

The checkpoint has to describe the run that is actually training. Taking the
first tracked optimizer instead records the finished run's position, which on
resume is either out of range (the epoch loop runs zero iterations) or points
into an epoch that was already trained.

    python tests/test_checkpoint_position.py     # direct
    pytest tests/test_checkpoint_position.py     # if pytest available
"""

import json
import os
import subprocess
import sys
import tempfile

try:
    import pytest

    pytest.importorskip("torch")
except ImportError:  # allow direct execution without pytest installed
    import torch  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_STEPS_PER_EPOCH = 60
_FINISHED_RUN_STEPS = 300  # 5 full epochs: the run that already completed
_LIVE_RUN_STEPS = 66  # epoch 1, step 6: the run that is training now


def _run_child(body, checkpoint_path):
    """Run *body* in a child process with the payload active.

    The payload patches builtins, so it must never be imported into the test
    runner itself.
    """
    env = dict(os.environ)
    env["FLUIDCR_CHECKPOINT_PATH"] = checkpoint_path
    env["FLUIDCR_LOG_LEVEL"] = "QUIET"
    env.pop("FLUIDCR_INERT", None)
    env.pop("FLUIDCR_NOTEBOOK_MODE", None)
    env["PYTHONPATH"] = _ROOT + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.run(
        [sys.executable, "-c", body],
        env=env,
        cwd=_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=300,
    )
    if proc.returncode != 0:
        raise AssertionError(
            "child failed (%d)\nstdout:\n%s\nstderr:\n%s"
            % (proc.returncode, proc.stdout.decode(), proc.stderr.decode())
        )
    last = [ln for ln in proc.stdout.decode().splitlines() if ln.startswith("{")]
    assert last, "child printed no result\nstdout:\n%s" % proc.stdout.decode()
    return json.loads(last[-1])


_SAVE_BODY = """
import json
import fluidcr
import torch
import torch.nn as nn
from fluidcr.backends import pytorch as backend

backend.set_steps_per_epoch(%(steps_per_epoch)d)

# A training run that ran to completion earlier in this process.
finished_model = nn.Linear(4, 1)
finished_opt = torch.optim.SGD(finished_model.parameters(), lr=0.1)
for _ in range(%(finished)d):
    finished_opt.step()

# The run that is training now. The notebook rebinds the names, but the old
# optimizer is still tracked; %(keep)s decides whether it is also still
# reachable from user code.
model = nn.Linear(4, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(%(live)d):
    optimizer.step()

if not %(keep)s:
    finished_model = None
    finished_opt = None

backend._save_checkpoint(%(path)r)
saved = torch.load(%(path)r, map_location="cpu", weights_only=False)
print(json.dumps({
    "epoch": saved.get("epoch"),
    "step_in_epoch": saved.get("step_in_epoch"),
    "steps_per_epoch": saved.get("steps_per_epoch"),
    "step_counts": saved.get("step_counts"),
    "current_optimizer": saved.get("current_optimizer"),
}))
"""

_LOAD_BODY = """
import json
import fluidcr
import torch
import torch.nn as nn
from fluidcr.backends import pytorch as backend

# A fresh process, as after a migration: one model, one optimizer, and the
# checkpoint is loaded when that optimizer is created.
model = nn.Linear(4, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

print(json.dumps({
    "restored_step": getattr(optimizer, "_fluidcr_step", None),
    "saved_epoch": backend._saved_epoch,
    "dataloader_skip": backend._dataloader_skip,
    "steps_per_epoch": backend._steps_per_epoch,
}))
"""


def _save(keep_reference, checkpoint_path):
    body = _SAVE_BODY % {
        "steps_per_epoch": _STEPS_PER_EPOCH,
        "finished": _FINISHED_RUN_STEPS,
        "live": _LIVE_RUN_STEPS,
        "keep": "True" if keep_reference else "False",
        "path": checkpoint_path,
    }
    return _run_child(body, checkpoint_path)


def test_position_comes_from_the_live_run_not_the_finished_one():
    """The decisive case: the finished run's optimizer is still reachable."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "latest.pt")
        saved = _save(True, path)

        assert saved["steps_per_epoch"] == _STEPS_PER_EPOCH
        # 66 steps at 60 steps/epoch is epoch 1, step 6 -- not epoch 5, step 0.
        assert saved["epoch"] == _LIVE_RUN_STEPS // _STEPS_PER_EPOCH, saved
        assert saved["step_in_epoch"] == _LIVE_RUN_STEPS % _STEPS_PER_EPOCH, saved


def test_position_is_right_when_the_finished_run_is_unreachable():
    """The plain notebook case: the cell rebound the names, nothing else holds them."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "latest.pt")
        saved = _save(False, path)

        assert saved["epoch"] == _LIVE_RUN_STEPS // _STEPS_PER_EPOCH, saved
        assert saved["step_in_epoch"] == _LIVE_RUN_STEPS % _STEPS_PER_EPOCH, saved


def test_the_respawned_process_resumes_the_live_run_step_count():
    """A fresh worker must adopt the live run's count, not the finished run's."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "latest.pt")
        _save(True, path)
        loaded = _run_child(_LOAD_BODY, path)

        assert loaded["restored_step"] == _LIVE_RUN_STEPS, loaded
        assert loaded["saved_epoch"] == _LIVE_RUN_STEPS // _STEPS_PER_EPOCH, loaded
        assert loaded["dataloader_skip"] == _LIVE_RUN_STEPS % _STEPS_PER_EPOCH, loaded


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS %s" % name)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print("FAIL %s: %s" % (name, exc))
    sys.exit(1 if failures else 0)
