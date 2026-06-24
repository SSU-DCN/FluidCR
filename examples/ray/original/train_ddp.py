"""
Distributed GPT-2 training with Ray Train's TorchTrainer.

No FluidCR: no checkpoint, no fault tolerance, no live migration.
If a worker crashes or the job is preempted, training restarts from scratch.

Structure
---------
- train_func()   : per-worker function; runs on every GPU rank via DDP.
- main (bottom)  : driver; runs on the Ray head node, dispatches train_func.
"""

import sys

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import GPT2Config, GPT2LMHeadModel

import ray
import ray.train
import ray.train.torch as ray_torch
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class RandomTextDataset(Dataset):
    """Random token sequences — stand-in for real text data."""

    def __init__(self, vocab_size: int, seq_len: int, length: int = 10_000_000):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.randint(0, self.vocab_size, (self.seq_len,))


# ---------------------------------------------------------------------------
# Per-worker training function
# ---------------------------------------------------------------------------


def train_func(config: dict) -> None:
    """
    Runs on each GPU worker.

    Ray Train handles:
      - NCCL process group initialisation
      - DistributedDataParallel wrapping
      - Moving tensors to the correct GPU
    """
    ctx = ray.train.get_context()
    rank = ctx.get_world_rank()
    world_size = ctx.get_world_size()

    # Model
    model_cfg = GPT2Config(vocab_size=50257, n_layer=4, n_head=4, n_embd=256)
    model = GPT2LMHeadModel(model_cfg)
    model = ray_torch.prepare_model(model)  # DDP wrap + to GPU

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=5e-4)

    # Data
    dataset = RandomTextDataset(vocab_size=50257, seq_len=128)
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True
    )
    dataloader = DataLoader(dataset, batch_size=8, sampler=sampler, num_workers=0)
    dataloader = ray_torch.prepare_data_loader(dataloader)

    num_epochs = config.get("num_epochs", 3)
    model.train()

    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)
        for step, batch in enumerate(dataloader):
            outputs = model(batch, labels=batch.clone())
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 10 == 0 and rank == 0:
                print(f"Epoch {epoch} | Step {step} | Loss {loss.item():.4f}", flush=True)

    if rank == 0:
        print("Training completed.", flush=True)


# ---------------------------------------------------------------------------
# Driver  (runs on Ray head node only)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    ray.init()

    trainer = TorchTrainer(
        train_loop_per_worker=train_func,
        train_loop_config={"num_epochs": 3},
        scaling_config=ScalingConfig(
            num_workers=2,   # number of GPU workers
            use_gpu=True,
        ),
    )

    result = trainer.fit()
    print("Done:", result)
    sys.exit(0)
