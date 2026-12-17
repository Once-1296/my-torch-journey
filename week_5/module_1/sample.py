"""Look at both directions of the diffusion process with the trained model.

    python sample.py

forward.png  real digits, noised to t = 0, 100, ..., 999 (no model involved)
reverse.png  generation: each row is one sample, x_t at t = 999, ..., 0 left to right
samples.png  64 samples, and how long 1000 steps take
"""
import time

import torch
from torchvision.utils import save_image

from constants import OUTPUT_DIR, CHECKPOINT, DATASET, T, BETA_START, BETA_END, BASE_CHANNELS
from diffusion import Diffusion
from mnist_data import load, to_image
from unet import UNet

SNAPSHOT_TS = [999, 900, 800, 700, 600, 500, 400, 300, 200, 100, 50, 0]


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diffusion = Diffusion(T, BETA_START, BETA_END, device)
    model = UNet(channels=1, base=BASE_CHANNELS).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    torch.manual_seed(0)

    # 1. Forward: 8 real digits at increasing t (one row per t)
    x0 = load(DATASET, train=False, device=device)[0][:8]
    rows = [diffusion.add_noise(x0, torch.full((8,), t, device=device), torch.randn_like(x0))
            for t in reversed(SNAPSHOT_TS)]
    save_image(to_image(torch.cat(rows)).clamp(0, 1), OUTPUT_DIR / "forward.png", nrow=8)

    # 2. Reverse: 8 samples, snapshot at each t (one row per sample)
    final, snaps = diffusion.sample(model, (8, 1, 32, 32), device, record_at=SNAPSHOT_TS)
    strip = torch.stack([snaps[t] for t in SNAPSHOT_TS], dim=1).flatten(0, 1)  # [8 * len(ts), 1, 32, 32]
    save_image(to_image(strip).clamp(0, 1), OUTPUT_DIR / "reverse.png", nrow=len(SNAPSHOT_TS))

    # 3. A grid, timed
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    samples, _ = diffusion.sample(model, (64, 1, 32, 32), device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"64 samples x {T} steps: {time.time() - start:.1f}s")
    save_image(to_image(samples), OUTPUT_DIR / "samples.png", nrow=8)
    print(f"Saved forward.png, reverse.png, samples.png to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
