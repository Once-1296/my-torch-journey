"""Train the class-conditional flower diffusion model (the alternative to the v3 GAN).

    systemd-inhibit --what=sleep:idle --why=training python train_diffusion.py   # ~2.3 h, resumable

Same data, augmentation (real flips), batch size and step count as train.py, so the two can be compared
fairly with evaluate.py. Writes progress grids (row = class, column = same noise, guidance 3, 50 DDIM
steps) to outputs/pixel_flowers/diffusion_progress/, EMA snapshots every 5k steps.
"""
import time

import torch
from torchvision.utils import save_image

from config import DIFFUSION_CHECKPOINT, DIFFUSION_PROGRESS_DIR, SNAPSHOT_DIR, CLASSES, NUM_CLASSES, IMAGE_SIZE
from diffusion import Diffusion
from gan_tricks import EMA
from models.unet import FlowerUNet
from data import load_dataset
from train import random_flip

BATCH_SIZE = 64
STEPS = 40_000
LR = 2e-4
P_UNCOND = 0.1         # hide the label 10% of the time (classifier-free guidance, week_5/module_2)
EMA_DECAY = 0.9995
SAMPLE_EVERY = 2000
SAVE_EVERY = 1000
SNAPSHOT_EVERY = 5000


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DIFFUSION_PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    x, y = load_dataset(device, dataset="v3")  # the GAN-vs-diffusion comparison ran on v3
    print(f"Loaded {len(x)} images: " + ", ".join(f"{c} {(y == i).sum().item()}" for i, c in enumerate(CLASSES)))

    diffusion = Diffusion(device)
    model = FlowerUNet(NUM_CLASSES).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    ema = EMA(model, decay=EMA_DECAY)
    print(f"U-Net: {sum(p.numel() for p in model.parameters()):,} parameters")

    rng = torch.Generator(device=device).manual_seed(0)
    grid_noise = torch.randn(8, 3, IMAGE_SIZE, IMAGE_SIZE, device=device, generator=rng).repeat(NUM_CLASSES, 1, 1, 1)
    grid_labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(8)

    start_step = 0
    if DIFFUSION_CHECKPOINT.exists():
        ckpt = torch.load(DIFFUSION_CHECKPOINT, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema.model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["opt"])
        start_step = ckpt["step"]
        print(f"Resumed from step {start_step}")

    start, running = time.time(), 0.0
    for step in range(start_step + 1, STEPS + 1):
        idx = torch.randint(0, len(x), (BATCH_SIZE,), device=device)
        real, labels = random_flip(x[idx]), y[idx]
        drop = torch.rand(BATCH_SIZE, device=device) < P_UNCOND
        labels = torch.where(drop, torch.full_like(labels, model.null_label), labels)

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = diffusion.loss(model, real.contiguous(memory_format=torch.channels_last), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ema.update(model)
        running += loss.item()

        if step % 100 == 0:
            rate = (step - start_step) / (time.time() - start)
            print(f"step {step}/{STEPS} ({rate:.1f} it/s, {(STEPS - step) / rate / 60:.0f} min left) | "
                  f"loss {running / 100:.4f}", flush=True)
            running = 0.0

        if step % SAMPLE_EVERY == 0:
            images = diffusion.sample(ema.model, grid_labels, grid_noise)
            save_image((images + 1) / 2, DIFFUSION_PROGRESS_DIR / f"step_{step:06d}.png", nrow=8)

        if step % SNAPSHOT_EVERY == 0:
            torch.save(dict(step=step, kind="diffusion", ema=ema.model.state_dict()),
                       SNAPSHOT_DIR / f"diffusion_ema_step_{step:06d}.pth")

        if step % SAVE_EVERY == 0 or step == STEPS:
            torch.save(dict(step=step, kind="diffusion", model=model.state_dict(), ema=ema.model.state_dict(),
                            opt=optimizer.state_dict()), DIFFUSION_CHECKPOINT)


if __name__ == "__main__":
    main()
