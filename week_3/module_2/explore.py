"""Look at the data before training on it: class balance, augmentations, loading speed."""
import time

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid

from constants import RAW_DIR, OUTPUT_DIR, IMG_SIZE
from dataset import CLASSES, list_images, train_val_split, make_transform, FlowerDataset, denormalize


def show_grid(ax, images, title):
    grid = make_grid(denormalize(images), nrow=8, padding=2)
    ax.imshow(grid.permute(1, 2, 0))  # tensors are C,H,W but matplotlib wants H,W,C
    ax.set_title(title)
    ax.axis("off")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = list_images(RAW_DIR)
    train, val = train_val_split(samples)

    # 1. Class balance
    print(f"{len(samples)} images, {len(train)} train / {len(val)} val")
    for label, name in enumerate(CLASSES):
        n_train = sum(1 for _, l in train if l == label)
        n_val = sum(1 for _, l in val if l == label)
        print(f"  {name:10s} train {n_train:4d}  val {n_val:4d}")

    # 2. The same 16 images, with and without augmentation
    torch.manual_seed(0)
    picks = [train[i] for i in torch.randperm(len(train))[:16].tolist()]
    plain = torch.stack([FlowerDataset(picks, make_transform(IMG_SIZE, augment=False))[i][0] for i in range(16)])
    aug = torch.stack([FlowerDataset(picks, make_transform(IMG_SIZE, augment=True))[i][0] for i in range(16)])

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    show_grid(axes[0], plain, "No augmentation (what validation sees)")
    show_grid(axes[1], aug, "Augmented (what training sees, different every epoch)")
    plt.tight_layout()
    out = OUTPUT_DIR / "augmentation.png"
    plt.savefig(out)
    print(f"Saved {out}")

    # 3. How fast can we load one epoch? Compare worker counts.
    dataset = FlowerDataset(train, make_transform(IMG_SIZE, augment=True))
    for workers in [0, 2, 4, 8, 16]:
        loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=workers)
        start = time.time()
        for _ in loader:
            pass
        print(f"num_workers={workers}: one epoch of loading took {time.time() - start:.1f}s")

    plt.show()


if __name__ == "__main__":
    main()
