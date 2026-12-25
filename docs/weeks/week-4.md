# Week 4: generating images

How networks grow images, a GAN loop known to work, conditioning on a class, and the tricks that make GANs train
on small datasets. Everything in the v3/v4 GAN comes from this week.

All modules keep MNIST/FashionMNIST on the GPU as one tensor (`week_4/module_1/mnist_data.py`, 32×32, [-1, 1]).

## Module 1: convolutional autoencoder

**Goal:** squeeze FashionMNIST through a 32-number bottleneck and rebuild it. The decoder (vector → image) is what a
generator is.

**Concepts:** encoder/decoder, latent space, self-supervised loss; stride-2 convs instead of MaxPool;
`ConvTranspose2d` vs `Upsample + Conv2d` and checkerboard artifacts; data in [-1, 1] to match `Tanh`.

![Reconstructions](../assets/img/w4m1_reconstructions.png){ width="560" }

| latent dim | test MSE (10 epochs) |
|---|---|
| 2 | 0.085 |
| 8 | 0.041 |
| 32 | 0.021 |
| 64 | 0.016 |
| 128 | **0.012** |

- **Transpose vs upsample:** equal MSE on FashionMNIST; checkerboards show up later in GANs and on color images.
- **Bigger bottleneck = less of a bottleneck.** Reconstruction kept improving to 128, but random codes decoded from
  the 128 model were scribbles: a 32-dim code is a better generator input.
- **Random codes look worse than interpolations** because encoder outputs fill a few scattered clumps of latent
  space; a random Gaussian lands in empty space. Forcing the codes to fill N(0, I) is what a **VAE** (KL term) does;
  a **GAN** trains its decoder on N(0, I) directly; **diffusion** uses noise the size of the image.
- **Without BatchNorm:** ~8% faster per epoch, slightly less progress per epoch (MSE 0.0219 vs 0.0213 after 10).

## Module 2: DCGAN on MNIST

**Goal:** a GAN loop you *know* works, so a failure on flowers can be told apart from a bug. That check was missing
in v1/v2.

**Concepts:** D step then G step; `fake.detach()` in the D step only; `BCEWithLogitsLoss`; non-saturating G loss;
the DCGAN recipe (Adam 2e-4, β1 = 0.5, N(0, 0.02) init, BN, LeakyReLU in D, Tanh out); fixed noise for grids;
D(real)/D(fake) are more readable than losses, which hover in a healthy GAN.

![DCGAN, epoch 15](../assets/img/w4m2_epoch15.png){ width="320" }

| experiment | what happened, and why |
|---|---|
| order of emergence | blob/position first, then digit identity, then stroke thickness: coarse-to-fine |
| a perfect D | D(fake) ≈ 0 with a saturated sigmoid: the gradient to G vanishes (original loss) or becomes erratic (non-saturating) |
| D lr ×10 | D wins: noisy, unstable but somewhat recognisable digits |
| D lr ÷10 | D(fake) > D(real): D is fooled by everything, gives no direction, G never leaves the blob stage |
| no `.detach()` | `RuntimeError: Trying to backward through the graph a second time`; even when forced to run, D's loss asks G to be *easier* to spot |
| 5 G steps per D step | **mode collapse**: the same "3" everywhere. (Five `opt_g.step()` calls on one gradient is just one big step; a real G step needs fresh noise and a backward each time) |
| Upsample + Conv in G | needs a size-keeping 3×3 conv after `Upsample`; equal quality on MNIST, safer on smooth color, so pixel_flowers v3 switched to it |

## Module 3: conditional GAN on FashionMNIST

**Goal:** tell the generator *what* to make: the "pick a flower" feature.

**Concepts:** `nn.Embedding` for labels concatenated to the noise; label as an extra D channel (v2's approach);
fakes get the same labels as the real batch; noise = style, label = content.

![Conditional GAN, row = class](../assets/img/w4m3_epoch20.png){ width="320" }

- **Learning order:** tops and trousers (one filled silhouette) first; sandals and bags last.
- **Same noise down a column:** matching style (brightness, width, pose) across classes.
- **Random labels for real images:** D learns that labels say nothing about real data, so G is never punished for a
  wrong class: effectively an unconditional GAN.
- **Shirt vs T-shirt vs Pullover:** even on **real** test images the judge gets Shirt only 68% right (17% called
  T-shirt). Judge accuracy has a per-class ceiling.
- **100 images per class:** the blobs were mostly *under-training* (800 updates vs 9,380), not memorisation yet:
  D(train real) 0.71 vs D(unseen real) 0.63 at that point.

## Module 4: making GANs work on small datasets

**Goal:** with 1,000 images (100 per class), plain GANs fail because D memorises the training set. Add the fixes one
at a time and **measure** each. These are exactly the pixel_flowers tricks.

**Concepts:** hinge loss; spectral norm (replaces BN in D); projection discriminator; TTUR (D 4e-4, G 1e-4, β = (0,
0.9)); DiffAugment on real **and** fake; EMA generator; a judge classifier (a poor man's FID) and D's train/unseen gap
as a memorisation meter.

![Judge accuracy and D gap per variant](../assets/img/w4m4_curves.png)

*Curves from a 1,000-per-class run.*

<div class="grid" markdown>

<figure markdown>
![BCE samples](../assets/img/w4m4_samples_bce.png)
<figcaption>BCE baseline.</figcaption>
</figure>

<figure markdown>
![hinge+sn+diffaug+ema samples](../assets/img/w4m4_samples_best.png)
<figcaption>Hinge + SN + DiffAugment + EMA.</figcaption>
</figure>

</div>

| finding | numbers |
|---|---|
| **DiffAugment stops memorisation**; hinge and SN don't (they make D smoother, not more forgetful) | final D gap at 100/class: BCE **+6.7**, hinge+sn+diffaug+ema **+0.05**; at 1,000/class hinge+sn grows to +2.03 |
| **Judge accuracy is blind to collapse** | BCE at 100/class: every column of a row the same image, still ~80% judge accuracy. Hence variety, and later FD |
| DiffAugment must be differentiable | G learns only through ∂D/∂pixels; a PIL transform breaks the graph (zero gradient to G) |
| **Augmenting real images only leaks** | 30% judge accuracy vs 86%: G learned to generate grey backgrounds, shifted items and cut-out holes. Flips are the exception (a mirrored flower is real) |
| the tricks vs data size | 100/class: BCE 79.8% (collapsed) vs **86.3%**; 6,000/class: BCE **87.8%** vs 84.8%, and BCE doesn't memorise (+0.14). The tricks are for when D *can* memorise: thousands of images, like the flowers |
| what EMA buys | fewer broken samples and smoother textures; no change in variety. Single evals swing 10-20 points, so look at grids |

## What the project got

The Upsample + Conv generator, the projection discriminator with spectral norm, hinge loss, TTUR, DiffAugment
(copied verbatim to `pixel_flowers/gan_tricks.py`), EMA sampling, real-only flips, and the judge-based evaluation
that grew into `evaluate.py`.
