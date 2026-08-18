"""Training cell for the FluidCR checkpoint demo.

Paste the body below into a notebook cell prefixed with ``%%fluidcr`` (or paste it
as-is when the pod sets ``notebook-auto``, which routes every cell to the worker).

It is plain PyTorch with no FluidCR calls at all -- that is the point. The loop is
made observable rather than made resumable: every step appends to a file on the
checkpoint volume, so after a checkpoint/resume cycle it can be proven that no
batch was trained twice. run_checkpoint_test.py reads that file.

The loop is deliberately slow (SLEEP_PER_STEP) so there is time to trigger a
checkpoint while it is running.
"""

import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# On the checkpoint volume so it survives alongside the checkpoint itself.
STEP_LOG = "/checkpoint/demo-steps.txt"

EPOCHS = 5
STEPS_PER_EPOCH = 60
BATCH_SIZE = 32
SLEEP_PER_STEP = 0.25

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("worker device:", device, flush=True)
if device.type == "cuda":
    print("gpu:", torch.cuda.get_device_name(0), flush=True)
    print("arch list:", torch.cuda.get_arch_list(), flush=True)


class SyntheticDataset(Dataset):
    """Cheap deterministic data: the demo is about migration, not accuracy."""

    def __init__(self, samples, dim=128):
        self.samples, self.dim = samples, dim

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        x = torch.randn(self.dim, generator=generator)
        return x, x.sum().unsqueeze(0)


os.makedirs(os.path.dirname(STEP_LOG), exist_ok=True)

model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
loader = DataLoader(
    SyntheticDataset(STEPS_PER_EPOCH * BATCH_SIZE), batch_size=BATCH_SIZE
)

print(
    "starting: %d epochs x %d steps (%.2fs/step)"
    % (EPOCHS, STEPS_PER_EPOCH, SLEEP_PER_STEP),
    flush=True,
)

# Unchanged user code. After a migration the patched range()/enumerate() resume the
# epoch and skip the batches the restored checkpoint already covers.
for epoch in range(EPOCHS):
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

        # One line per optimizer step, appended immediately: the process is killed
        # with os._exit() on checkpoint, so buffered output would be lost.
        with open(STEP_LOG, "a") as fh:
            fh.write("%d %d\n" % (epoch, step))

        if step % 10 == 0:
            print(
                "epoch %d step %d loss %.4f" % (epoch, step, loss.detach().item()),
                flush=True,
            )
        time.sleep(SLEEP_PER_STEP)

print("TRAINING_COMPLETE", flush=True)
