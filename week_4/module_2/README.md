# Week 4 · Module 2: DCGAN on MNIST

The simplest GAN that reliably works. The point of this module isn't the digits, it's having a
training loop you **know** works, so that when something fails on flowers you can tell a
bug from a hard dataset. That check was missing last time.

## Concepts
- Generator vs discriminator, the two-step update (D first, then G)
- `fake.detach()` in the D step, and why the G step does NOT detach
- `BCEWithLogitsLoss` on logits vs `Sigmoid` + `BCELoss`
- Non-saturating generator loss
- DCGAN recipe: Adam(2e-4, β1=0.5), N(0, 0.02) init, BatchNorm, LeakyReLU in D, Tanh out
- Fixed noise for progress grids
- Reading GAN curves: losses **don't go down** in a healthy GAN. They hover. `D(real)`/`D(G(z))` are more useful

## Files
| file | what |
|---|---|
| `model.py` | `Generator`, `Discriminator`, `init_weights` |
| `train.py` | 15 epochs, `epoch_XXX.png` grids + `curves.png` in `outputs/week_4_module_2/` |

```bash
python train.py   # ~1-2 min
```
Digits should be recognizable by epoch 3–5.

## Try / answer
1. Flip through the epoch grids. Which appears first: overall blob shape, stroke thickness, or which digit it is?
2. In a healthy run, D(real) sits around 0.6–0.8 and D(G(z)) around 0.2–0.4 instead of going to 1 and 0. Why
   is a *perfect* discriminator bad news for the generator?
3. Make D 10× stronger (`lr=2e-3` for `opt_d` only). Then 10× weaker. Describe what you see in the
   grids and in `curves.png` for each.
4. Remove `.detach()` in the D step. Does it crash? What's wrong with it anyway?
5. Look for **mode collapse**: many cells in a grid showing the same digit or the same style. Make it happen
   on purpose by doing 5 G steps per D step.
6. Swap `ConvTranspose2d` in the generator for module_1's `Upsample + Conv`. Any visible difference?
