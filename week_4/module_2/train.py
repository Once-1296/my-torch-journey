"""Train a DCGAN on MNIST. Saves a sample grid every epoch (same noise each time) and loss curves."""
import json
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision.utils import save_image

from constants import OUTPUT_DIR, CHECKPOINT, DATASET, NOISE_DIM, BATCH_SIZE, EPOCHS, LR, BETAS
from mnist_data import load, batches, to_image
from model import Generator, Discriminator, init_weights


def plot_history(history, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["loss_d"], label="D loss", alpha=0.7)
    ax1.plot(history["loss_g"], label="G loss", alpha=0.7)
    ax1.set_title("losses (per 50 steps)")
    ax1.legend()
    ax2.plot(history["d_real"], label="D(real)")
    ax2.plot(history["d_fake"], label="D(G(z))")
    ax2.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax2.set_title("discriminator's average 'real' probability")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x_train, _ = load(DATASET, device=device)

    torch.manual_seed(0)
    gen = Generator(NOISE_DIM).to(device)
    disc = Discriminator().to(device)
    gen.apply(init_weights)
    disc.apply(init_weights)
    opt_g = torch.optim.Adam(gen.parameters(), lr=LR, betas=BETAS)
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR, betas=BETAS)
    bce = nn.BCEWithLogitsLoss()

    # Same noise every epoch -> the grids show how the SAME 64 "seeds" evolve
    fixed_noise = torch.randn(64, NOISE_DIM, device=device)
    history = {k: [] for k in ["loss_d", "loss_g", "d_real", "d_fake"]}
    running = {k: 0.0 for k in history}
    step = 0

    for epoch in range(EPOCHS):
        start = time.time()
        for real, _ in batches(x_train, x_train, BATCH_SIZE):
            b = real.size(0)
            ones = torch.ones(b, device=device)
            zeros = torch.zeros(b, device=device)

            # 1. Discriminator step: real -> 1, fake -> 0
            fake = gen(torch.randn(b, NOISE_DIM, device=device))
            out_real = disc(real)
            out_fake = disc(fake.detach())  # detach: this step must not update G
            loss_d = bce(out_real, ones) + bce(out_fake, zeros)
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            # 2. Generator step: make D say 1 for fakes.
            # (Non-saturating loss: maximize log D(G(z)) instead of minimizing log(1 - D(G(z))),
            # which has almost no gradient early on, when D easily spots the fakes.)
            loss_g = bce(disc(fake), ones)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            running["loss_d"] += loss_d.item()
            running["loss_g"] += loss_g.item()
            running["d_real"] += torch.sigmoid(out_real).mean().item()
            running["d_fake"] += torch.sigmoid(out_fake).mean().item()
            step += 1
            if step % 50 == 0:
                for k in history:
                    history[k].append(running[k] / 50)
                    running[k] = 0.0

        print(f"Epoch {epoch + 1}/{EPOCHS} ({time.time() - start:.1f}s) | "
              f"D loss {history['loss_d'][-1]:.3f}  G loss {history['loss_g'][-1]:.3f} | "
              f"D(real) {history['d_real'][-1]:.2f}  D(fake) {history['d_fake'][-1]:.2f}")

        gen.eval()  # BatchNorm: use running stats for the samples
        with torch.no_grad():
            save_image(to_image(gen(fixed_noise)), OUTPUT_DIR / f"epoch_{epoch + 1:03d}.png", nrow=8)
        gen.train()

    torch.save({"gen": gen.state_dict(), "disc": disc.state_dict()}, CHECKPOINT)
    (OUTPUT_DIR / "history.json").write_text(json.dumps(history))
    plot_history(history, OUTPUT_DIR / "curves.png")
    print(f"Saved samples and curves.png to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
