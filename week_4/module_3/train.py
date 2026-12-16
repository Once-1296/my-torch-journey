"""Conditional GAN on FashionMNIST. Grid: one ROW per class, same noise per column."""
import time

import torch
import torch.nn as nn
from torchvision.utils import save_image

from constants import OUTPUT_DIR, CHECKPOINT, DATASET, NUM_CLASSES, NOISE_DIM, EMBED_DIM, BATCH_SIZE, EPOCHS, LR, BETAS
from mnist_data import load, batches, to_image
from model import ConditionalGenerator, ConditionalDiscriminator, init_weights


def class_grid_inputs(n_per_class, device):
    """Noise shared down each column, label fixed along each row."""
    z = torch.randn(n_per_class, NOISE_DIM, device=device).repeat(NUM_CLASSES, 1)
    labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(n_per_class)
    return z, labels


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x_train, y_train = load(DATASET, device=device)

    torch.manual_seed(0)
    gen = ConditionalGenerator(NOISE_DIM, NUM_CLASSES, EMBED_DIM).to(device)
    disc = ConditionalDiscriminator(NUM_CLASSES).to(device)
    gen.apply(init_weights)
    disc.apply(init_weights)
    opt_g = torch.optim.Adam(gen.parameters(), lr=LR, betas=BETAS)
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR, betas=BETAS)
    bce = nn.BCEWithLogitsLoss()
    fixed_z, fixed_labels = class_grid_inputs(10, device)

    for epoch in range(EPOCHS):
        start = time.time()
        for real, labels in batches(x_train, y_train, BATCH_SIZE):
            b = real.size(0)
            ones, zeros = torch.ones(b, device=device), torch.zeros(b, device=device)

            # D step. The fake gets the SAME labels as the real batch, so D can't use
            # "unusual label" as a shortcut. It has to judge image + label together.
            fake = gen(torch.randn(b, NOISE_DIM, device=device), labels)
            loss_d = bce(disc(real, labels), ones) + bce(disc(fake.detach(), labels), zeros)
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            # G step
            loss_g = bce(disc(fake, labels), ones)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

        print(f"Epoch {epoch + 1}/{EPOCHS} ({time.time() - start:.1f}s) | D loss {loss_d.item():.3f}  G loss {loss_g.item():.3f}")
        gen.eval()
        with torch.no_grad():
            save_image(to_image(gen(fixed_z, fixed_labels)), OUTPUT_DIR / f"epoch_{epoch + 1:03d}.png", nrow=10)
        gen.train()

    torch.save({"gen": gen.state_dict(), "disc": disc.state_dict()}, CHECKPOINT)
    print(f"Saved samples to {OUTPUT_DIR}, checkpoint to {CHECKPOINT}")


if __name__ == "__main__":
    main()
