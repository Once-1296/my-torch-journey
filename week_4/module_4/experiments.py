"""Train each variant on a tiny FashionMNIST subset and measure:
- judge accuracy: does a classifier recognize the generated class? (quality + correct class)
- D overfitting: D's average logit on its TRAINING images minus on UNSEEN test images.
  A big gap = D memorized the training set instead of learning what clothes look like.

    python experiments.py                     # all variants (~8 min)
    python experiments.py hinge+sn+diffaug    # just one
"""
import json
import sys
import time

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from constants import (OUTPUT_DIR, HISTORY_FILE, DATASET, IMAGES_PER_CLASS, NUM_CLASSES, NOISE_DIM,
                       BATCH_SIZE, STEPS, EVAL_EVERY, VARIANTS)
from mnist_data import load, to_image
from model import Generator, ProjectionDiscriminator
from gan_tricks import hinge_d_loss, hinge_g_loss, diff_augment, EMA
from judge import get_judge, judge_accuracy
from plot import plot_history


def d_losses(cfg, real_logits, fake_logits):
    if cfg["loss"] == "hinge":
        return hinge_d_loss(real_logits, fake_logits)
    return (F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits)) +
            F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits)))


def g_loss(cfg, fake_logits):
    if cfg["loss"] == "hinge":
        return hinge_g_loss(fake_logits)
    return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))


@torch.no_grad()
def d_gap(disc, x_train, y_train, x_test, y_test):
    """Mean D logit on training reals minus on unseen reals. ~0 = D generalizes."""
    disc.eval()
    idx = torch.randperm(len(x_train), device=x_train.device)[:len(x_test)]  # all 60k at once won't fit in VRAM
    gap = disc(x_train[idx], y_train[idx]).mean() - disc(x_test, y_test).mean()
    disc.train()
    return gap.item()


def run_variant(name, data, judge, device):
    cfg = VARIANTS[name]
    x, y, x_test, y_test = data
    aug = diff_augment if cfg["diffaug"] else (lambda t: t)
    print(f"\n=== {name}: {cfg}")

    torch.manual_seed(0)
    gen = Generator(NOISE_DIM, NUM_CLASSES).to(device)
    disc = ProjectionDiscriminator(NUM_CLASSES, use_spectral_norm=cfg["sn"]).to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg["lr_g"], betas=cfg["betas"])
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg["lr_d"], betas=cfg["betas"])
    ema = EMA(gen) if cfg["ema"] else None

    history = []
    start = time.time()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(x), (BATCH_SIZE,), device=device)
        real, labels = x[idx], y[idx]

        # D step: augment BOTH real and fake (same random policy, different random draws)
        fake = gen(torch.randn(BATCH_SIZE, NOISE_DIM, device=device), labels)
        loss_d = d_losses(cfg, disc(aug(real), labels), disc(aug(fake.detach()), labels))
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()

        # G step: gradients flow back THROUGH the augmentation into G
        loss_g = g_loss(cfg, disc(aug(fake), labels))
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        if ema:
            ema.update(gen)

        if step % EVAL_EVERY == 0:
            sampler = ema.model if ema else gen
            sampler.eval()
            acc = judge_accuracy(judge, sampler, NOISE_DIM, device)
            gen.train()  # (the EMA copy always stays in eval mode)
            gap = d_gap(disc, x, y, x_test[:1000], y_test[:1000])
            history.append(dict(step=step, judge_acc=acc, d_gap=gap))
            print(f"step {step}/{STEPS} ({time.time() - start:.0f}s) | judge acc {acc:.1f}% | D train-test gap {gap:+.2f}")

    sampler = ema.model if ema else gen
    sampler.eval()
    with torch.no_grad():
        z = torch.randn(10, NOISE_DIM, device=device).repeat(NUM_CLASSES, 1)
        labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(10)
        save_image(to_image(sampler(z, labels)), OUTPUT_DIR / f"samples_{name}.png", nrow=10)
    return history


def main():
    names = sys.argv[1:] or list(VARIANTS)
    unknown = set(names) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"Unknown variants {unknown}, choose from {list(VARIANTS)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    judge = get_judge(device)
    x, y = load(DATASET, device=device, limit_per_class=IMAGES_PER_CLASS)
    x_test, y_test = load(DATASET, train=False, device=device)
    print(f"Training on {len(x)} images")

    history = json.loads(HISTORY_FILE.read_text()) if HISTORY_FILE.exists() else {}
    for name in names:
        history[name] = run_variant(name, (x, y, x_test, y_test), judge, device)
        HISTORY_FILE.write_text(json.dumps(history, indent=1))
    plot_history(history)


if __name__ == "__main__":
    main()
