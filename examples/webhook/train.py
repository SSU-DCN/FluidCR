"""A plain PyTorch training loop. It contains no FluidCR references at all --
the admission webhook makes it migratable transparently."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)


class RandomDataset(Dataset):
    def __init__(self, n=100000, dim=128):
        self.n, self.dim = n, dim

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        x = torch.randn(self.dim)
        y = x.sum().unsqueeze(0)
        return x, y


def main():
    model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    loader = DataLoader(RandomDataset(), batch_size=64)

    for epoch in range(100):
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)


if __name__ == "__main__":
    main()
