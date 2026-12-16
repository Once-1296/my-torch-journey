"""MNIST / FashionMNIST as tensors that live on the GPU.

60k images of 32x32 = 245MB, small enough to keep entirely in VRAM. No DataLoader and no
worker processes: a batch is just indexing a tensor, which is the fastest it gets.
Shared by all week_4 modules (and self-contained so they can import it).
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import datasets

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

FASHION_CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load(name="mnist", train=True, device="cuda", limit_per_class=None):
    """Returns images [N, 1, 32, 32] scaled to [-1, 1] and labels [N].

    32x32 instead of 28x28: halving 32 -> 16 -> 8 -> 4 stays whole numbers, so
    stride-2 convs and upsampling line up cleanly.
    [-1, 1] instead of [0, 1]: matches the generator's Tanh output.
    limit_per_class: keep only this many images per class (simulate a small dataset).
    """
    cls = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}[name]
    ds = cls(root=DATA_DIR, train=train, download=True)
    x, y = ds.data, ds.targets  # uint8 [N, 28, 28], int64 [N]

    if limit_per_class:
        keep = torch.cat([torch.nonzero(y == c).flatten()[:limit_per_class] for c in range(10)])
        x, y = x[keep], y[keep]

    x = x.float().div(255).mul(2).sub(1)     # [0, 255] -> [-1, 1]
    x = F.pad(x, (2, 2, 2, 2), value=-1)     # 28 -> 32, pad with "black"
    return x.unsqueeze(1).to(device), y.to(device)


def batches(x, y, batch_size, shuffle=True):
    """Yield (x_batch, y_batch) over one epoch."""
    order = torch.randperm(len(x), device=x.device) if shuffle else torch.arange(len(x), device=x.device)
    for i in range(0, len(x), batch_size):
        idx = order[i:i + batch_size]
        yield x[idx], y[idx]


def to_image(x):
    """[-1, 1] -> [0, 1] for saving / plotting."""
    return (x + 1) / 2
