"""Experiments with the trained conditional diffusion model (EMA weights).

    python sample.py

guidance_w<scale>.png  row = class, column = same noise, at each guidance scale
samplers.png           the same 10 classes with DDPM 1000 steps, then DDIM 100/50/20/10 steps
nearest.png            pairs: generated | closest training image. Is it copying?
"""
import time

import torch
from torchvision.utils import save_image

from constants import (OUTPUT_DIR, CHECKPOINT, JUDGE_FILE, DATASET, NUM_CLASSES, IMAGES_PER_CLASS,
                       T, BETA_START, BETA_END, BASE_CHANNELS, GUIDANCE, DDIM_STEPS)
from diffusion import Diffusion
import judge as judge_module
from mnist_data import load, to_image
from model import ConditionalUNet
from sampling import guided, ddim_sample, generate, judge_accuracy

judge_module.JUDGE_FILE = JUDGE_FILE
GUIDANCE_SCALES = [0, 1, 2, 3, 5, 8]
DDIM_STEP_COUNTS = [100, 50, 20, 10]


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.time() - start


def variety(images, n_per_class):
    """Average pixel std across samples of the same class: 0 = all identical."""
    return images.view(NUM_CLASSES, n_per_class, -1).std(dim=1).mean().item()


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diffusion = Diffusion(T, BETA_START, BETA_END, device)
    model = ConditionalUNet(NUM_CLASSES, channels=1, base=BASE_CHANNELS).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device)["ema"])
    model.eval()
    judge = judge_module.get_judge(device)
    torch.manual_seed(0)

    # 1. Guidance scale: quality vs variety. Same noise for every scale.
    n = 100
    labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(n)
    noise = torch.randn(len(labels), 1, 32, 32, device=device)
    show = torch.cat([torch.arange(c * n, c * n + 10) for c in range(NUM_CLASSES)])  # first 10 per class
    print(f"{'guidance':>8} | judge acc | variety")
    for scale in GUIDANCE_SCALES:
        images = generate(model, diffusion, labels, device, scale, DDIM_STEPS, noise=noise)
        save_image(to_image(images[show]), OUTPUT_DIR / f"guidance_w{scale}.png", nrow=10)
        print(f"{scale:>8} | {judge_accuracy(judge, images, labels):8.1f}% | {variety(images, n):.3f}")

    # 2. Samplers: DDPM (module_1's loop, 1000 steps) vs DDIM with fewer steps
    labels = torch.arange(NUM_CLASSES, device=device)
    noise = torch.randn(NUM_CLASSES, 1, 32, 32, device=device)
    (ddpm, _), secs = timed(lambda: diffusion.sample(guided(model, labels, GUIDANCE), noise.shape, device))
    rows = [ddpm]
    print(f"\nDDPM {T} steps: {secs:.2f}s for {NUM_CLASSES} images")
    for steps in DDIM_STEP_COUNTS:
        images, secs = timed(lambda: ddim_sample(diffusion, guided(model, labels, GUIDANCE), noise.shape, device,
                                                 steps, noise=noise))
        rows.append(images)
        print(f"DDIM {steps:>4} steps: {secs:.2f}s")
    save_image(to_image(torch.cat(rows)), OUTPUT_DIR / "samplers.png", nrow=NUM_CLASSES)

    # 3. Memorization check: nearest training image (pixel distance) for each sample.
    # Baseline: how close are UNSEEN test images to their nearest training image?
    x_train, _ = load(DATASET, device=device, limit_per_class=IMAGES_PER_CLASS)
    x_test, _ = load(DATASET, train=False, device=device)
    labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(20)
    samples = generate(model, diffusion, labels, device, GUIDANCE, DDIM_STEPS)

    def nearest(queries):
        dists = torch.cdist(queries.flatten(1), x_train.flatten(1))  # [Q, N]
        d, idx = dists.min(dim=1)
        return d, x_train[idx]

    d_samples, match = nearest(samples)
    d_test, _ = nearest(x_test[:200])
    print(f"\nDistance to nearest training image: generated {d_samples.mean():.2f} | unseen real {d_test.mean():.2f}")
    print("(generated much closer than unseen real = the model is copying training images)")
    pick = torch.arange(0, len(labels), 20)  # one per class
    pairs = torch.stack([samples[pick], match[pick]], dim=1).flatten(0, 1)
    save_image(to_image(pairs), OUTPUT_DIR / "nearest.png", nrow=4)
    print(f"Saved guidance_w*.png, samplers.png, nearest.png to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
