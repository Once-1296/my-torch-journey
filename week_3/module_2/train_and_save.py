import torch
import torch.nn as nn

from constants import RAW_DIR, MODEL_FILE, IMG_SIZE, BATCH_SIZE, EPOCHS, LR, VAL_FRACTION, NUM_WORKERS
from dataset import make_loaders
from model import FlowerCNN
from training import get_device, fit


def main():
    device = get_device()
    print(f"Training on {device}")

    train_loader, val_loader = make_loaders(RAW_DIR, IMG_SIZE, BATCH_SIZE, augment=True,
                                            num_workers=NUM_WORKERS, val_fraction=VAL_FRACTION)
    print(f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val images")

    model = FlowerCNN().to(device)  # move the weights to the GPU once, up front
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    fit(model, train_loader, val_loader, nn.CrossEntropyLoss(), optimizer, EPOCHS, device)

    torch.save(model.state_dict(), MODEL_FILE)
    print(f"Model weights saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
