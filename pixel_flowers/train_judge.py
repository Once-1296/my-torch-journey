"""Train the flower classifier that evaluate.py and best-of-N (quality.py) use as a judge.

    python train_judge.py    # ~2 min

Why not the week_3/module_3 classifier: it was trained on full-size photos and gets 93% there, but
on what the GAN actually makes (64px flowers cut out onto black) it got 31%, calling almost
everything a tulip. A judge has to be trained on the same kind of images it judges, as in
week_4/module_4. Same recipe as week 3: ImageNet ResNet18, new head, fine-tune, but on the
processed 64px cut-outs, upscaled exactly the way quality.py upscales generated ones.

20% of the images are held out (fixed split, `judge_split`) so evaluate.py can report an honest
accuracy on real images the judge never saw.
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

from config import JUDGE_PATH, CLASSES, NUM_CLASSES
from quality import FlowerJudge
from data import load_dataset
from train import random_flip

EPOCHS = 8
BATCH_SIZE = 64
LR = 3e-4


def judge_split(n, val_fraction=0.2, seed=0):
    """Boolean mask, True = held out. Same every time, so evaluate.py can rebuild it."""
    val = torch.zeros(n, dtype=torch.bool)
    val[torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:int(n * val_fraction)]] = True
    return val


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = load_dataset(device)
    val = judge_split(len(x)).to(device)
    x_train, y_train, x_val, y_val = x[~val], y[~val], x[val], y[val]
    print(f"{len(x_train)} train / {len(x_val)} held out")

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    judge = FlowerJudge(device, model=model.to(device))  # reuse its preprocessing (64px -> 224, ImageNet norm)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # Shrink the lr to ~0 by the last epoch, so the final weights settle instead of landing
    # wherever the last few batches pushed them (week_3/module_4 Q1: held-out acc swung 83-92% without it)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(EPOCHS):
        model.train()
        start, total = time.time(), 0.0
        order = torch.randperm(len(x_train), device=device)
        for i in range(0, len(x_train), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = judge.logits(random_flip(x_train[idx]))
                loss = F.cross_entropy(logits, y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([judge.logits(chunk) for chunk in x_val.split(100)]).argmax(1)
        print(f"epoch {epoch + 1}/{EPOCHS} ({time.time() - start:.0f}s) | train loss {total / len(x_train):.3f} | "
              f"held-out acc {(pred == y_val).float().mean().item() * 100:.1f}%  "
              + " ".join(f"{c} {(pred[y_val == i] == i).float().mean().item() * 100:.0f}" for i, c in enumerate(CLASSES)))

    JUDGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), JUDGE_PATH)
    print(f"Saved {JUDGE_PATH}")


if __name__ == "__main__":
    main()
