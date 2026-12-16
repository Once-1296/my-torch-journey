# Week 4 · Module 4: making GANs work on small datasets

With only 1,000 FashionMNIST images (100 per class), plain GANs struggle: the discriminator
memorizes the training set, and the generator gets nothing useful to learn from. The flower dataset
is in the same situation (~540 images per class). This module adds the fixes one at a time and
**measures** each. They are exactly what the pixel_flowers v3 GAN uses.

## Concepts
- **Hinge loss**: D stops pushing once it's confident past a margin
- **Spectral norm**: limits how sharply D can react, which replaces BatchNorm in D
- **Projection discriminator**: `realness(h) + <embed(label), h>` instead of a label channel
- **TTUR**: D at 4e-4, G at 1e-4, Adam betas (0, 0.9)
- **DiffAugment**: augment real *and* fake inside the training step, differentiably
- **EMA generator**: sample from a running average of G's weights
- Measuring GANs: a **judge classifier** (a poor man's FID) and **D's train/test gap** (memorization)

## Files
| file | what |
|---|---|
| `gan_tricks.py` | hinge losses, `diff_augment`, `EMA`. **Copied into pixel_flowers** |
| `model.py` | `Generator` (Upsample+Conv), `ProjectionDiscriminator(use_spectral_norm)` |
| `judge.py` | FashionMNIST classifier (trained once, ~92%) + `judge_accuracy(gen)` |
| `experiments.py` | trains each variant for 6k steps on 1k images, logs judge acc + D gap |
| `plot.py` | `curves.png` |

```bash
python experiments.py     # all 4 variants, ~2-3 min each
python plot.py
```
Outputs: `outputs/week_4_module_4/` (`samples_<variant>.png`, `curves.png`).

## Try / answer
1. In `curves.png` (right), which variants' D gap keeps growing? What does a growing gap mean D is doing?
   Which trick stops it?
2. Does judge accuracy track how good `samples_<variant>.png` *look* to you? Find a case where
   it misleads (hint: a GAN that makes one perfect sneaker every time would get 100%).
3. Read `_translation` and `_cutout` slowly. Why must every op be differentiable? What would break if
   DiffAugment used PIL transforms instead?
4. Apply DiffAugment to **real images only** (leave fakes un-augmented). Look at the samples. What did G learn?
5. Set `IMAGES_PER_CLASS = 6000` (full data) and rerun `bce` vs `hinge+sn+diffaug`. Does the gap between
   them shrink? When are these tricks worth it?
6. Compare `samples_hinge+sn+diffaug.png` vs `..._ema.png`. Where does EMA help: sharpness, variety, or fewer broken samples?
