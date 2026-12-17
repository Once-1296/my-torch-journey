"""Train a DDPM on MNIST. Saves samples every SAMPLE_EVERY steps (same starting noise each time),
the loss curve, and the loss at each noise level.

    python train.py    # ~10 min
"""
import time

import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image

from constants import (OUTPUT_DIR, CHECKPOINT, DATASET, T, BETA_START, BETA_END, BASE_CHANNELS,
                       BATCH_SIZE, STEPS, LR, SAMPLE_EVERY)
from diffusion import Diffusion
from mnist_data import load, to_image
from unet import UNet


@torch.no_grad()
def loss_by_t(diffusion, model, x_test, buckets=20):
    """Average loss on unseen images at each noise level, `buckets` evenly spaced t values."""
    ts = torch.linspace(0, diffusion.T - 1, buckets).long()
    losses = []
    for t in ts:
        total = 0.0
        for xb in x_test.split(500):  # 500 at a time: the whole set at once runs out of VRAM
            total += diffusion.loss(model, xb, torch.full((len(xb),), t.item(), device=xb.device)).item() * len(xb)
        losses.append(total / len(x_test))
    return ts.tolist(), losses


def plot(history, ts, losses, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(range(100, 100 * len(history) + 1, 100), history)
    ax1.set_title("training loss (avg per 100 steps)")
    ax1.set_xlabel("step")
    ax1.set_yscale("log")
    ax2.plot(ts, losses, marker="o")
    ax2.set_title("loss by noise level t, unseen images")
    ax2.set_xlabel("t   (0 = almost clean, 999 = pure noise)")
    ax2.set_yscale("log")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x, _ = load(DATASET, device=device)
    x_test, _ = load(DATASET, train=False, device=device)

    torch.manual_seed(0)
    diffusion = Diffusion(T, BETA_START, BETA_END, device)
    model = UNet(channels=1, base=BASE_CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    print(f"U-Net: {sum(p.numel() for p in model.parameters()):,} parameters")

    history, running = [], 0.0
    start = time.time()
    for step in range(1, STEPS + 1):
        real = x[torch.randint(0, len(x), (BATCH_SIZE,), device=device)]
        # bf16 autocast: convs run in 16-bit on the GPU, ~25% faster here. Unlike float16, bf16 has
        # float32's range, so no GradScaler is needed. Weights and the optimizer stay float32.
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = diffusion.loss(model, real)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running += loss.item()
        if step % 100 == 0:
            history.append(running / 100)
            running = 0.0
        if step % SAMPLE_EVERY == 0:
            model.eval()
            torch.manual_seed(1)  # same starting noise every time, so the grids are comparable
            samples, _ = diffusion.sample(model, (64, 1, 32, 32), device)
            save_image(to_image(samples), OUTPUT_DIR / f"step_{step:05d}.png", nrow=8)
            model.train()
            print(f"step {step}/{STEPS} ({time.time() - start:.0f}s) | loss {history[-1]:.4f}", flush=True)

    torch.save(model.state_dict(), CHECKPOINT)
    model.eval()
    ts, losses = loss_by_t(diffusion, model, x_test[:2000])
    plot(history, ts, losses, OUTPUT_DIR / "curves.png")
    print(f"Saved samples and curves.png to {OUTPUT_DIR}, model to {CHECKPOINT}")


if __name__ == "__main__":
    main()
