"""Train every variant in constants.VARIANTS and save their curves.

    python experiments.py                  # run all variants
    python experiments.py plain augment    # run only some (merged into existing history)
"""
import json
import sys

import torch
import torch.nn as nn

from constants import RAW_DIR, OUTPUT_DIR, HISTORY_FILE, IMG_SIZE, BATCH_SIZE, EPOCHS, LR, NUM_WORKERS, SEED, VARIANTS
from dataset import make_loaders
from training import get_device, fit
from model import ConfigurableCNN
from plot import plot_history


def run_variant(name, device):
    augment, batchnorm, dropout = VARIANTS[name]
    print(f"\n=== {name}: augment={augment}, batchnorm={batchnorm}, dropout={dropout}")

    torch.manual_seed(SEED)
    train_loader, val_loader = make_loaders(RAW_DIR, IMG_SIZE, BATCH_SIZE, augment=augment, num_workers=NUM_WORKERS)
    model = ConfigurableCNN(batchnorm=batchnorm, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    return fit(model, train_loader, val_loader, nn.CrossEntropyLoss(), optimizer, EPOCHS, device)


def main():
    names = sys.argv[1:] or list(VARIANTS)
    unknown = set(names) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"Unknown variants {unknown}, choose from {list(VARIANTS)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = json.loads(HISTORY_FILE.read_text()) if HISTORY_FILE.exists() else {}

    device = get_device()
    for name in names:
        history[name] = run_variant(name, device)
        HISTORY_FILE.write_text(json.dumps(history, indent=1))  # save after each, in case you Ctrl+C

    plot_history(history)


if __name__ == "__main__":
    main()
