"""Train one autoencoder per up-sampling mode and compare their reconstructions."""
import time

import torch
import torch.nn as nn
from torchvision.utils import save_image

from constants import MODULE_DIR, OUTPUT_DIR, DATASET, LATENT_DIM, BATCH_SIZE, EPOCHS, LR, UP_MODES
from mnist_data import load, batches, to_image
from model import AutoEncoder


@torch.no_grad()
def test_loss(model, x_test, loss_fn):
    model.eval()
    return sum(loss_fn(model(xb), xb).item() * len(xb) for xb, _ in batches(x_test, x_test, 1000, shuffle=False)) / len(x_test)


def train(mode, x_train, x_test, device):
    torch.manual_seed(0)
    model = AutoEncoder(LATENT_DIM, mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # The target IS the input: no labels needed. The model must squeeze each image
    # through LATENT_DIM numbers and rebuild it.
    loss_fn = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        start, total = time.time(), 0.0
        for xb, _ in batches(x_train, x_train, BATCH_SIZE):
            loss = loss_fn(model(xb), xb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        print(f"[{mode}] epoch {epoch + 1}/{EPOCHS} ({time.time() - start:.1f}s) | "
              f"train mse {total / len(x_train):.4f} | test mse {test_loss(model, x_test, loss_fn):.4f}")
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x_train, _ = load(DATASET, train=True, device=device)
    x_test, _ = load(DATASET, train=False, device=device)

    originals = x_test[:16]
    rows = [originals]
    for mode in UP_MODES:
        model = train(mode, x_train, x_test, device)
        torch.save(model.state_dict(), MODULE_DIR / f"ae_{mode}.pth")
        model.eval()
        with torch.no_grad():
            rows.append(model(originals))

    # Row 1: originals, then one row of reconstructions per mode
    out = OUTPUT_DIR / "reconstructions.png"
    save_image(to_image(torch.cat(rows)), out, nrow=16)
    print(f"Saved {out}  (rows: original, {', '.join(UP_MODES)})")


if __name__ == "__main__":
    main()
