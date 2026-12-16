"""Reusable train / evaluate loop (module_3 and module_4 import this too)."""
import time

import torch


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()  # turns ON dropout and batchnorm's per-batch statistics
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for x_batch, y_batch in loader:
        # Model and data must be on the same device
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        y_pred = model(x_batch)
        loss = loss_fn(y_pred, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # loss is a batch MEAN, multiply back so the last (smaller) batch isn't over-weighted
        total_loss += loss.item() * y_batch.size(0)
        total_correct += (y_pred.argmax(dim=1) == y_batch).sum().item()
        total_samples += y_batch.size(0)

    return total_loss / total_samples, total_correct / total_samples * 100


@torch.no_grad()  # no gradients needed: faster and uses less memory
def evaluate(model, loader, loss_fn, device):
    model.eval()  # turns OFF dropout, batchnorm uses its running statistics
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        y_pred = model(x_batch)
        total_loss += loss_fn(y_pred, y_batch).item() * y_batch.size(0)
        total_correct += (y_pred.argmax(dim=1) == y_batch).sum().item()
        total_samples += y_batch.size(0)

    return total_loss / total_samples, total_correct / total_samples * 100


def fit(model, train_loader, val_loader, loss_fn, optimizer, epochs, device):
    """Train for `epochs`, return history: one dict per epoch."""
    history = []
    for epoch in range(epochs):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        history.append(dict(train_loss=train_loss, train_acc=train_acc, val_loss=val_loss, val_acc=val_acc))
        print(f"Epoch {epoch + 1}/{epochs} ({time.time() - start:.1f}s) | "
              f"train loss {train_loss:.3f} acc {train_acc:.1f}% | "
              f"val loss {val_loss:.3f} acc {val_acc:.1f}%")
    return history
