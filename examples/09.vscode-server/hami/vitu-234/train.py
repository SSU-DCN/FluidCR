import os
import sys
import time
t1 = time.time()
import torch
import torch.nn as nn
t2 = time.time()
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
t3 = time.time()
print(f'Time import torch: {t2-t1} - Time import extras: {t3-t2}')


class RandomTextDataset(Dataset):
    def __init__(self, vocab_size, seq_len, length=10_000_000):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return torch.randint(0, self.vocab_size, (self.seq_len,))


class LSTMLanguageModel(nn.Module):
    # Plain PyTorch LSTM next-token language model -- no external
    # model libraries (transformers) required.
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512,
                    num_layers=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, vocab_size)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, tokens, labels=None):
        # tokens: (batch, seq_len)
        embedded = self.embedding(tokens)
        output, _ = self.lstm(embedded)
        logits = self.head(output)  # (batch, seq_len, vocab_size)

        loss = None
        if labels is not None:
            # Next-token prediction: predict token t+1 from token t.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = self.loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        return logits, loss


def main():
    t4 = time.time()

    # Single-node: chỉ dùng 1 GPU (hoặc CPU nếu không có GPU) -- không cần
    # init_process_group, không cần RANK / WORLD_SIZE / MASTER_ADDR.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Time before model init: {t4-t1:.4f}s | device={device}", flush=True)

    # ---- Model ----
    model = LSTMLanguageModel(
        vocab_size=50257,
        embed_dim=256,
        hidden_dim=512,
        num_layers=2,
    ).to(device)
    # Không bọc DDP nữa vì chỉ chạy trên 1 process / 1 GPU.

    optimizer = optim.AdamW(model.parameters(), lr=5e-4)

    # ---- Data ----
    dataset = RandomTextDataset(vocab_size=50257, seq_len=128)
    # Không cần DistributedSampler vì không có nhiều rank để chia dữ liệu.
    dataloader = DataLoader(
        dataset, batch_size=12, shuffle=True, num_workers=0
    )

    num_epochs = 5
    model.train()

    for epoch in range(num_epochs):
        for step, batch in enumerate(dataloader):
            batch = batch.to(device)
            _, loss = model(batch, labels=batch.clone())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 10 == 0:
                print(
                    f"Epoch {epoch} | Step {step} | Loss {loss.item():.4f}",
                    flush=True,
                )

    print("Training completed.", flush=True)


if __name__ == "__main__":
    main()
    sys.exit(0)