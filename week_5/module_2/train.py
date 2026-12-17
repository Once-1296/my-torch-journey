"""Class-conditional diffusion on FashionMNIST, with label dropout for classifier-free guidance.

    python train.py    # ~16 min

Every SAMPLE_EVERY steps: a grid (row = class, column = same noise) from the EMA model, and the
week_4 judge's accuracy on 1000 samples, so you can line it up with week_4/module_4's GANs.
"""
import json
import time

import torch
from torchvision.utils import save_image

from constants import (OUTPUT_DIR, CHECKPOINT, HISTORY_FILE, JUDGE_FILE, DATASET, NUM_CLASSES, IMAGES_PER_CLASS,
                       T, BETA_START, BETA_END, BASE_CHANNELS, BATCH_SIZE, STEPS, LR, SAMPLE_EVERY,
                       P_UNCOND, GUIDANCE, DDIM_STEPS)
from diffusion import Diffusion           # week_5/module_1
from gan_tricks import EMA                # week_4/module_4: works for any model, not just GANs
import judge as judge_module              # week_4/module_4 (after constants, which adds it to sys.path)
from mnist_data import load, to_image
from model import ConditionalUNet
from sampling import generate, judge_accuracy

judge_module.JUDGE_FILE = JUDGE_FILE  # use the judge week_4 already trained


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    judge = judge_module.get_judge(device)
    x, y = load(DATASET, device=device, limit_per_class=IMAGES_PER_CLASS)
    print(f"Training on {len(x)} images")

    torch.manual_seed(0)
    diffusion = Diffusion(T, BETA_START, BETA_END, device)
    model = ConditionalUNet(NUM_CLASSES, channels=1, base=BASE_CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    ema = EMA(model, decay=0.999)

    grid_labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(10)
    grid_noise = torch.randn(10, 1, 32, 32, device=device).repeat(NUM_CLASSES, 1, 1, 1)
    judge_labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(100)

    history, running = [], 0.0
    start = time.time()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(x), (BATCH_SIZE,), device=device)
        real, labels = x[idx], y[idx]
        # Label dropout: hide the class for P_UNCOND of the batch
        drop = torch.rand(BATCH_SIZE, device=device) < P_UNCOND
        labels = torch.where(drop, torch.full_like(labels, model.null_label), labels)

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):  # see module_1
            loss = diffusion.loss(lambda x_t, t: model(x_t, t, labels), real)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema.update(model)
        running += loss.item()

        if step % SAMPLE_EVERY == 0:
            grid = generate(ema.model, diffusion, grid_labels, device, GUIDANCE, DDIM_STEPS, noise=grid_noise)
            save_image(to_image(grid), OUTPUT_DIR / f"step_{step:05d}.png", nrow=10)
            acc = judge_accuracy(judge, generate(ema.model, diffusion, judge_labels, device, GUIDANCE, DDIM_STEPS),
                                 judge_labels)
            history.append(dict(step=step, loss=running / SAMPLE_EVERY, judge_acc=acc))
            running = 0.0
            print(f"step {step}/{STEPS} ({time.time() - start:.0f}s) | loss {history[-1]['loss']:.4f} | "
                  f"judge acc {acc:.1f}% (guidance {GUIDANCE}, {DDIM_STEPS} DDIM steps)", flush=True)

    torch.save(dict(model=model.state_dict(), ema=ema.model.state_dict()), CHECKPOINT)
    HISTORY_FILE.write_text(json.dumps(history, indent=1))
    print(f"Saved samples to {OUTPUT_DIR}, checkpoint to {CHECKPOINT}")


if __name__ == "__main__":
    main()
