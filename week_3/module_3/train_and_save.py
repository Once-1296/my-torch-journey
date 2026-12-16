import torch
import torch.nn as nn

from constants import (RAW_DIR, MODEL_FILE, IMG_SIZE, BATCH_SIZE, NUM_WORKERS,
                       EPOCHS_HEAD, LR_HEAD, EPOCHS_FINETUNE, LR_FINETUNE)
from dataset import make_loaders
from training import get_device, fit
from model import build_model, freeze_backbone, unfreeze, trainable_parameters, count_trainable


def train_two_phase(model, train_loader, val_loader, device):
    loss_fn = nn.CrossEntropyLoss()

    # Phase 1: the new head is random, so its gradients are huge and noisy at first.
    # Freeze everything else so that noise can't wreck the pretrained features.
    freeze_backbone(model)
    print(f"\nPhase 1: head only ({count_trainable(model):,} trainable params)")
    optimizer = torch.optim.Adam(trainable_parameters(model), lr=LR_HEAD)
    fit(model, train_loader, val_loader, loss_fn, optimizer, EPOCHS_HEAD, device)

    # Phase 2: the head is sensible now, so gently adapt the last block to flowers.
    # A NEW optimizer is needed, the old one only knows about the head's parameters.
    unfreeze(model)
    print(f"\nPhase 2: fine-tune layer4 + head ({count_trainable(model):,} trainable params)")
    optimizer = torch.optim.Adam(trainable_parameters(model), lr=LR_FINETUNE)
    fit(model, train_loader, val_loader, loss_fn, optimizer, EPOCHS_FINETUNE, device)


def main():
    device = get_device()
    print(f"Training on {device}")
    train_loader, val_loader = make_loaders(RAW_DIR, IMG_SIZE, BATCH_SIZE, augment=True, num_workers=NUM_WORKERS)

    model = build_model().to(device)
    train_two_phase(model, train_loader, val_loader, device)

    torch.save(model.state_dict(), MODEL_FILE)
    print(f"Model weights saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
