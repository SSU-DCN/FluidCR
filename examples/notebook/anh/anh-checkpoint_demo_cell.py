import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

STEP_LOG = "/checkpoint/demo-steps.txt"

EPOCHS = 30
STEPS_PER_EPOCH = 60
BATCH_SIZE = 2048          # was 32 -> more rows means more matmul work per step
SLEEP_PER_STEP = 0.25

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("worker device:", device, flush=True)
if device.type == "cuda":
    print("gpu:", torch.cuda.get_device_name(0), flush=True)
    print("arch list:", torch.cuda.get_arch_list(), flush=True)


class SyntheticDataset(Dataset):
    def __init__(self, samples, dim=128):
        self.samples, self.dim = samples, dim

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        x = torch.randn(self.dim, generator=generator)
        return x, x.sum().unsqueeze(0)


os.makedirs(os.path.dirname(STEP_LOG), exist_ok=True)

# Wider + deeper network: 4 hidden layers of width 4096 instead of a
# single 256-wide layer. This turns each forward/backward pass from a
# sub-millisecond op into something that actually keeps SMs busy.
model = nn.Sequential(
    nn.Linear(128, 4096), nn.ReLU(),
    nn.Linear(4096, 4096), nn.ReLU(),
    nn.Linear(4096, 4096), nn.ReLU(),
    nn.Linear(4096, 4096), nn.ReLU(),
    nn.Linear(4096, 1),
).to(device)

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

for epoch in range(EPOCHS):
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

        with open(STEP_LOG, "a") as fh:
            fh.write("%d %d\n" % (epoch, step))

        if step % 10 == 0:
            print(
                "epoch %d step %d loss %.4f" % (epoch, step, loss.detach().item()),
                flush=True,
            )
        time.sleep(SLEEP_PER_STEP)

print("TRAINING_COMPLETE", flush=True)