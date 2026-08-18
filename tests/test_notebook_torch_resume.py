"""Test that a torch training loop in a notebook cell resumes at the right step.

This is the claim the notebook integration exists to make good on. In the script
case a respawned worker re-runs train.py and the patched enumerate() skips the
batches the checkpoint already covers. A notebook has no script, so the replay
log re-runs the recorded cells instead -- and this test checks that the handover
to the normal FluidCR resume machinery actually happens.

The loop must continue from the saved step rather than restart from zero. The
assertion is deliberately blunt: batch 0 may be trained exactly once across the
whole run, no matter how many times the cell is replayed.

Runs on CPU: the checkpoint/skip path is device-agnostic, and killing the process
is what a real migration does to the CUDA context anyway.

    python tests/test_notebook_torch_resume.py     # direct
    pytest tests/test_notebook_torch_resume.py     # if pytest available
"""

import os
import sys
import time

try:
    import pytest

    torch = pytest.importorskip("torch")
except ImportError:  # allow direct execution without pytest installed
    import torch  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr.notebook.protocol import STATUS_DONE  # noqa: E402
from tests.test_notebook_migration import _Harness, _read_lines  # noqa: E402

_TOTAL_STEPS = 60
_JOB_TIMEOUT = 300.0

_TRAIN_CELL = """
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

STEP_LOG = %(step_log)r

class Ramp(Dataset):
    def __len__(self):
        return %(samples)d

    def __getitem__(self, index):
        # Scaled to keep the loss finite; this test is about step accounting,
        # but a diverging loss makes the output useless for debugging.
        value = float(index) / %(samples)d
        return torch.full((4,), value), torch.tensor([value])

model = nn.Linear(4, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
loader = DataLoader(Ramp(), batch_size=%(batch)d)

for step, (x, y) in enumerate(loader):
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()
    with open(STEP_LOG, "a") as fh:
        fh.write("%%d\\n" %% step)
    print("step", step, "loss", loss.detach().item(), flush=True)
    time.sleep(0.08)

print("TRAIN_DONE", flush=True)
"""


def test_training_cell_resumes_at_saved_step_after_migration():
    with _Harness() as h:
        h.session.start(wait=60.0)
        step_log = os.path.join(h.tmpdir, "steps.txt")

        cell = _TRAIN_CELL % {
            "step_log": step_log,
            "samples": _TOTAL_STEPS * 4,
            "batch": 4,
        }
        submitted = h.session.submit(cell, tag="train")
        job_id = submitted["job_id"]

        # Let it train far enough that a restart-from-zero would be obvious.
        deadline = time.time() + 120
        while time.time() < deadline and len(_read_lines(step_log)) < 8:
            time.sleep(0.1)
        steps_before = _read_lines(step_log)
        assert len(steps_before) >= 8, "training loop never got going: %r" % steps_before

        generation = h.migrate()
        assert generation == 2, generation

        collected = []
        result = h.session.follow(
            job_id,
            offset=0,
            writer=collected.append,
            timeout=_JOB_TIMEOUT,
            notify=lambda text: None,
        )
        output = "".join(collected)
        assert result["status"] == STATUS_DONE, (result, output[-800:])
        assert "TRAIN_DONE" in output, output[-800:]

        steps = [int(line) for line in _read_lines(step_log)]

        # The loop finished the full range.
        assert max(steps) == _TOTAL_STEPS - 1, (max(steps), len(steps))

        # The heart of it: the replayed cell picked the loop back up instead of
        # starting over, so no batch was trained twice.
        assert steps.count(0) == 1, (
            "batch 0 was trained %d times -- the dataloader restarted instead of "
            "resuming (first 25 steps: %r)" % (steps.count(0), steps[:25])
        )
        assert len(steps) == _TOTAL_STEPS, (
            "expected %d steps total, got %d (duplicates mean a partial restart): %r"
            % (_TOTAL_STEPS, len(steps), steps)
        )

        # FluidCR reports the skip it performed on resume.
        assert "skipping" in output, output[:1500]


def _run_all():
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        started = time.time()
        try:
            fn()
            print("PASS %s (%.1fs)" % (name, time.time() - started))
        except AssertionError as exc:
            failures += 1
            print("FAIL %s: %s" % (name, exc))
        except Exception as exc:  # noqa: BLE001 - surface harness errors too
            failures += 1
            print("ERROR %s: %s: %s" % (name, type(exc).__name__, exc))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
