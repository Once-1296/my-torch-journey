"""Put numbers on the generator, so changes can be compared without squinting at grids.

    python evaluate.py                              # the current checkpoint
    python evaluate.py --quality 0.7                # GAN: truncation 0.7
    python evaluate.py ../outputs/pixel_flowers/diffusion_checkpoint.pth --quality 7   # diffusion: guidance 7
    python evaluate.py ../outputs/pixel_flowers/snapshots/*.pth    # every snapshot, to pick the best step

Everything is measured with the flower judge (train_judge.py, a ResNet18 fine-tuned on the processed
64px images; used through quality.py):

- accuracy: % of generated flowers it puts in the requested class. Blind to variety: a GAN that
  draws one perfect daisy every time scores 100% (week_4/module_4 Q2).
- variety: average distance between two flowers of the same class, in the classifier's 512-dim
  feature space, divided by the same number for the REAL images. 1.0 = as varied as the data,
  near 0 = collapse. Can be fooled the other way: junk that's all different scores high.
- FD: Frechet distance between the feature distributions of generated and real images (how FID
  works, with our classifier instead of Inception). Fits a Gaussian to each and compares their means
  AND spreads, so both bad flowers and collapse push it up. Lower = better. Only comparable between
  our own runs (same classifier, same number of samples), not with FID numbers from papers.

The REAL row is the reference. Its accuracy is on the 20% of real images the judge never trained on
(the ceiling for "recognizable as its class"), and its FD compares two random halves of the real
data: the noise floor, a generator can't be expected to get below it.
Each run is appended to outputs/pixel_flowers/eval.csv.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

from config import EVAL_CSV, CLASSES, NUM_CLASSES
from quality import FlowerJudge
from generators import load_generator_any
from sample import default_checkpoint
from data import DEFAULT_DATASET, load_dataset
from train_judge import judge_split

N_PER_CLASS = 500   # 2,500 generated vs 2,701 real. FD shrinks with more samples, so keep this fixed
CHUNK = 100


@torch.no_grad()
def embed(judge, images):
    feats, probs = zip(*(judge.features_and_probs(chunk) for chunk in images.split(CHUNK)))
    return torch.cat(feats).double().cpu(), torch.cat(probs).cpu()


def generate_all(gen, device, seed, quality):
    labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(N_PER_CLASS)
    return gen.generate(labels, seed, quality), labels.cpu()


def frechet_distance(a, b):
    """||mu_a - mu_b||^2 + Tr(C_a + C_b - 2 sqrt(C_a C_b)) for two sets of feature vectors [N, D]."""
    a, b = a.numpy(), b.numpy()
    mu_a, mu_b = a.mean(0), b.mean(0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(cov_a @ cov_b)
    covmean = covmean.real  # tiny imaginary parts from numerical error
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(cov_a + cov_b - 2 * covmean))


def mean_pairwise_distance(feats):
    d = torch.cdist(feats, feats)
    n = len(feats)
    return (d.sum() / (n * (n - 1))).item()  # the diagonal is 0, leave it out of the average


def measure(feats, probs, labels, real_feats, real_labels, real_spread):
    """Overall + per-class accuracy and variety, and FD against the real set."""
    rows = {}
    for c, name in enumerate(CLASSES):
        m = labels == c
        rows[name] = dict(acc=(probs[m].argmax(1) == c).float().mean().item() * 100,
                          variety=mean_pairwise_distance(feats[m]) / real_spread[c],
                          fd=frechet_distance(feats[m], real_feats[real_labels == c]))
    rows["all"] = dict(acc=(probs.argmax(1) == labels).float().mean().item() * 100,
                       variety=float(np.mean([rows[n]["variety"] for n in CLASSES])),
                       fd=frechet_distance(feats, real_feats))
    return rows


def print_table(title, rows):
    print(f"\n{title}")
    print(f"{'':10s} {'acc %':>7s} {'variety':>8s} {'FD':>8s}")
    for name, r in rows.items():
        print(f"{name:10s} {r['acc']:7.1f} {r['variety']:8.2f} {r['fd']:8.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="*", type=Path, default=[default_checkpoint()])
    parser.add_argument("--quality", type=float, default=None,
                        help="GAN: truncation (default off). Diffusion: guidance scale (default 5)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, choices=["v3", "v4"],
                        help="real images to compare with (default: v4 heads if preprocess/heads.py ran)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    judge = FlowerJudge(device)
    if judge.model is None:
        raise SystemExit("evaluate.py needs the judge: run train_judge.py first")

    # 1. Real images: the reference numbers
    x, y = load_dataset(device, dataset=args.dataset)
    real_feats, real_probs = embed(judge, x)
    real_labels = y.cpu()
    real_spread = [mean_pairwise_distance(real_feats[real_labels == c]) for c in range(NUM_CLASSES)]
    half = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:len(x) // 2]
    rest = torch.ones(len(x), dtype=torch.bool)
    rest[half] = False
    real_rows = measure(real_feats, real_probs, real_labels, real_feats, real_labels, real_spread)
    held_out = judge_split(len(x))  # accuracy only on images the judge didn't train on
    hp, hl = real_probs[held_out], real_labels[held_out]
    real_rows["all"]["acc"] = (hp.argmax(1) == hl).float().mean().item() * 100
    for c, name in enumerate(CLASSES):
        real_rows[name]["acc"] = (hp[hl == c].argmax(1) == c).float().mean().item() * 100
    real_rows["all"]["fd"] = frechet_distance(real_feats[half], real_feats[rest])
    for name in CLASSES:  # per-class floor: also half vs half
        idx = torch.nonzero(real_labels == CLASSES.index(name)).flatten()
        idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))]
        real_rows[name]["fd"] = frechet_distance(real_feats[idx[:len(idx) // 2]], real_feats[idx[len(idx) // 2:]])
    print_table(f"REAL ({len(x)} images; acc = {held_out.sum()} held out from the judge, FD = one half vs the other)", real_rows)

    # 2. Each checkpoint
    new_file = not EVAL_CSV.exists()
    with open(EVAL_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["checkpoint", "kind", "step", "quality", "n_per_class", "seed", "dataset", "acc", "variety", "fd"]
                            + [f"{name}_{k}" for name in CLASSES for k in ("acc", "variety", "fd")])
        for path in args.checkpoints:
            start = time.time()
            gen = load_generator_any(path, device)
            step, quality = gen.step, args.quality if args.quality is not None else gen.default_quality
            images, labels = generate_all(gen, device, args.seed, quality)
            feats, probs = embed(judge, images)
            rows = measure(feats, probs, labels, real_feats, real_labels, real_spread)
            print_table(f"{path.name} ({gen.kind}), step {step}, quality {quality} ({time.time() - start:.0f}s)", rows)
            writer.writerow([path.name, gen.kind, step, quality, N_PER_CLASS, args.seed, args.dataset]
                            + [f"{rows['all'][k]:.3f}" for k in ("acc", "variety", "fd")]
                            + [f"{rows[n][k]:.3f}" for n in CLASSES for k in ("acc", "variety", "fd")])
    print(f"\nAppended to {EVAL_CSV}")


if __name__ == "__main__":
    main()
