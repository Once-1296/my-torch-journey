"""What happens when you forget model.eval()? (README question 4, explained in ANSWER.md)"""
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from constants import RAW_DIR, IMG_SIZE, BATCH_SIZE, LR, NUM_WORKERS, SEED
from dataset import make_loaders
from training import get_device, fit, evaluate
from model import ConfigurableCNN


@torch.no_grad()
def acc_in_train_mode(model, dataset, batch_size, shuffle, device):
    model = copy.deepcopy(model)  # train-mode passes OVERWRITE running stats, so use a copy
    model.train()                 # the "bug": forgot model.eval()
    correct = total = 0
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=NUM_WORKERS):
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    return correct / total * 100


def main():
    device = get_device()
    torch.manual_seed(SEED)
    train_loader, val_loader = make_loaders(RAW_DIR, IMG_SIZE, BATCH_SIZE, augment=True, num_workers=NUM_WORKERS)
    model = ConfigurableCNN(batchnorm=True).to(device)
    fit(model, train_loader, val_loader, nn.CrossEntropyLoss(),
        torch.optim.Adam(model.parameters(), lr=LR), 15, device)

    print(f"\neval() mode: {evaluate(model, val_loader, nn.CrossEntropyLoss(), device)[1]:.1f}%")
    for shuffle in [False, True]:
        for bs in [64, 2]:
            acc = acc_in_train_mode(model, val_loader.dataset, bs, shuffle, device)
            print(f"train() mode, shuffle={shuffle}, batch={bs}: {acc:.1f}%")


if __name__ == "__main__":
    main()
