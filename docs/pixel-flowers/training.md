# Training

## Recipe (v4)

| setting | value | why |
|---|---|---|
| loss | hinge (D), −D(G(z)) (G) | D stops pushing once past the margin; gradients stay usable |
| optimiser | Adam, β = (0, 0.9) | standard for spectral-norm GANs |
| learning rates | D 4e-4, G 1e-4 (TTUR) | D is allowed to lead, spectral norm keeps it smooth |
| augmentation | DiffAugment (color, translation, cutout) on real **and** fake, + real-only flips | stops D memorising 2.4k images |
| generator for sampling | EMA of G's weights (decay 0.999) | fewer broken samples, sharper texture |
| extra G loss | mode-seeking (MSGAN), weight 1 | makes G use its noise at 128 px |
| precision | bf16 autocast for the forward passes; weights, optimiser, EMA and losses in fp32 | 1.75× faster, half the memory |
| batch / steps | 32 / 80,000 (2.56 M images seen, same as v3's 64 × 40k) | |
| hardware / time | RTX 4050 Laptop (6 GB), ~9.7 it/s, 2 h 15 min | |
| checkpoints | resumable every 2k steps; EMA snapshot every 5k | the last step isn't always the best |

### Hinge loss

$$ \mathcal{L}_D = \mathbb{E}\left[\max(0, 1 - D(x, y))\right] + \mathbb{E}\left[\max(0, 1 + D(G(z, y), y))\right], \qquad \mathcal{L}_G = -\mathbb{E}\left[D(G(z, y), y)\right] $$

### Mode-seeking term

Each batch's two halves share labels. With $z_1, z_2$ paired:

$$ \mathcal{L}_{ms} = \left( \frac{\operatorname{mean}|G(z_1, y) - G(z_2, y)|}{\operatorname{mean}|z_1 - z_2|} + \epsilon \right)^{-1} $$

Without it, the 128 px generator mostly ignored its noise: within-class variety across noise was 0.06-0.12 at
1-2k steps (v3's G reached 0.29). Self-attention removed made no difference. With the term: 0.46-0.54 and a
healthy D gap; the 3k-step grid already showed radial daisies, spiky sunflowers, tulip cups and rose spirals.

### DiffAugment

Real and fake images both pass through the same random, *differentiable* augmentations every time D sees them.
Augmenting only the reals teaches G to generate augmented images (gray backgrounds, holes; measured in
[week 4 module 4](../weeks/week-4.md#module-4-making-gans-work-on-small-datasets): 30% judge accuracy vs 86%).

## What the training curves show

![D gap over training](../assets/img/d_gap.png){ width="560" }

The logit gap between real and fake batches (20-point moving average) grows steadily, from under +1 before 25k to about +1.7 by 70k: D slowly learns
the 2,446 training images. The best sample quality is at 25k; afterwards FD plateaus at ~28-37
([results](evaluation.md)). That's why `train.py` keeps EMA snapshots and why the shipped weights are a snapshot,
not the final step.

![v4 progress grid at 25k steps](../assets/img/v4_grid_25k.png)

*Raw EMA samples at 25k steps (row = class, column = same noise). Columns 2 and 4 show most of the grey-square artifact
discussed in [limitations](../limitations.md).*

## Monitoring

- `python train.py --status`: step, %, it/s, ETA (clock time), losses, D gap, newest grid
- `train_v4.log`: every 100 steps, timestamped
- progress grids every 1k steps with fixed noise
- a collapse detector: 1,000 steps with |D(real) − D(fake)| < 0.01 and D loss ≈ 2.000 logs a warning

## Throughput notes

| config | it/s | VRAM |
|---|---|---|
| BigGAN-style pair, fp32, 128 px | 1.9 | 4.8 GB |
| BigGAN-style pair, bf16 | 3.4 | 2.5 GB |
| final pair (5.5 M G), bf16, batch 32 | 9.7 | ~2.5 GB |

## Diffusion (comparison run)

40k steps, batch 64, Adam 2e-4, label dropout 10% (`P_UNCOND`), EMA 0.9995, ~2.3 h. Same data, batch and steps as
the v3 GAN. See [GAN vs diffusion](evaluation.md#gan-vs-diffusion).
