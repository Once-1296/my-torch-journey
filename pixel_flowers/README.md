# pixel_flowers

Generate a pixel-art flower, bouquet or field of flowers: pick the flower types, tweak the look (grid, palette,
outline, sharpness), put it on a scenery background (meadow, forest, beach, mountains, village), save it.

## Layout

```
config.py                  paths, class names, preprocessing thresholds, image size
preprocess/
  detect_objects.py        COCO detector flags photos with people / furniture / vehicles → objects.csv
  clean.py                 raw → processed: skip junk, rembg cut-out, crop to the flower, smooth 128px on black
models/
  generator.py             conditional generator, Upsample+Conv, 64×64 RGB
  discriminator.py         projection discriminator with spectral norm
  unet.py                  class-conditional U-Net with self-attention, for diffusion
diffusion.py               cosine schedule, noise-prediction loss, DDIM + classifier-free guidance
train_diffusion.py         diffusion training loop, resumable, same data/steps as train.py
generators.py              one interface for GAN and diffusion checkpoints (used by evaluate.py)
gan_tricks.py              hinge loss, DiffAugment, EMA (copy of week_4/module_4)
train.py                   v3 training loop, resumable, progress grids every 500 steps
pixelate.py                smooth flower → pixel sprite (mask, sharpen, shrink, palette, outline)
scenes.py                  single / bouquet / field: generate N heads, lay them out with stems, leaves, wrap, grass
backgrounds.py             solid or picture backgrounds, pixelated to the scene size
sample.py                  sample sheets, smooth + pixelated (--truncation)
train_judge.py             flower classifier trained on the processed 64px images (the "judge")
quality.py                 best-of-N: rank candidates by judge confidence + similarity to real flowers
evaluate.py                accuracy / variety / Frechet distance of any checkpoint, appended to eval.csv
app.py                     Tkinter GUI (sv-ttk theme), generation in a worker thread
assets/                    CC0 background art, CREDITS.md, build_backgrounds.py (re-downloads and flattens it)
archive/v1, archive/v2     earlier attempts
```

## Running

From inside `pixel_flowers/`, with the venv active:

```bash
# 0. once: the cross-validated audit from week 3 (writes the junk list clean.py uses)
(cd ../week_3/module_3 && python crossval_audit.py)

# 1. data
python -m preprocess.detect_objects   # ~9 min on GPU
python -m preprocess.clean            # ~10 min on CPU, resumable

# 2. train (resumes from outputs/pixel_flowers/gan_checkpoint.pth)
systemd-inhibit --what=sleep:idle --why=training python train.py

# 3. use it
python train_judge.py                 # ~1 min, the classifier evaluate.py and best-of-N use
python evaluate.py                    # numbers for the checkpoint (or: python evaluate.py <snapshots...>)
python sample.py                      # outputs/pixel_flowers/samples/
python app.py                         # best-of-N needs the judge; first run caches its real-image features (~4 s)
```

## The app

`python app.py`, or `./launch.sh` (uses the repo's venv from any folder; a desktop entry can point at it, with
`assets/icon.png` as its icon). Space = random seed, ←/→ = previous/next seed, Ctrl+S = save (×4 to ×16, nearest-neighbour).

- **Scene**: single flower (pixel grid 16–64), bouquet (7 heads in a paper cone, 64×64) or field
  (36 heads in perspective, 96×64). Tick several flower types to mix them.
- **Style**: colors per flower, sharpness (unsharp mask before shrinking), 1-px selective outline (a darkened
  copy of the color next to it). Style changes re-compose the flowers already generated, so they're instant;
  only scene / flowers / seed / quality run the GAN (~0.2 s on the GPU, ~2 s for a field on CPU).
- **Background**: transparent, black, white, any color, or a picture from `assets/backgrounds/`
  (pixelated to the scene size with a 24-color palette so it matches the flowers). Any PNG dropped there shows up.

The model only knows whole flower heads (it was trained on cut-outs), so bouquets and fields are assembled:
stems, leaves, wrap and grass are drawn as pixel shapes (`scenes.py`).

Same seed → same picture on the same device. CPU and GPU draw different noise, so a seed gives a different
flower on each.

### Best-of-N picks
The judge alone picked badly: it's 99.9% sure a yellow blob is a daisy (a classifier only answers "which class",
and its probabilities saturate, so most candidates tie at 1.00 and argmax takes the first). The score is now
log-probability of the class + mean cosine similarity to the 5 nearest real training images of that class, in
the judge's feature space. Over 16 seeds × 5 classes at best-of-4, it changed 24 of 80 picks, nearly all from a
blob or fragment to a clean flower. When all 4 candidates are bad, so is the pick: raise N.

## Final run: GAN vs diffusion (needs the PC free for ~3.5 h)

Everything is resumable, so if the run stops (Ctrl+C, a reboot), the same command picks up from the last checkpoint.
Run from inside `pixel_flowers/` with the venv active, and close other GPU programs (training uses ~2.6 GB of the 6).

```bash
# 1. Train the diffusion model: 40k steps, ~2.3 h. Same data, batch and steps as the GAN.
#    Progress grids every 2k steps in outputs/pixel_flowers/diffusion_progress/ (row = class).
#    Recognizable flowers should appear by ~10k. If the step_010000 grid is still colored fog, stop and check.
systemd-inhibit --what=sleep:idle --why=training python train_diffusion.py

# 2. Score it next to the GAN (~7.5 min per diffusion checkpoint, ~10 s for the GAN).
#    Every row is appended to outputs/pixel_flowers/eval.csv.
python evaluate.py ../outputs/pixel_flowers/diffusion_checkpoint.pth
#    Which step was best? EMA snapshots every 5k steps (~1 h for all 8, or pick 3: 20k, 30k, 40k):
python evaluate.py ../outputs/pixel_flowers/snapshots/diffusion_ema_step_0{2,3,4}0000.pth
#    Guidance is diffusion's quality <-> variety knob (default 5). Sweep it on the best snapshot:
python evaluate.py <best snapshot> --quality 3
python evaluate.py <best snapshot> --quality 7

# 3. (optional, ~45 min) The GAN only has its final 40k checkpoint. To compare snapshots fairly,
#    retrain it from scratch: move gan_checkpoint.pth aside first, or train.py resumes at 40k and stops.
mv ../outputs/pixel_flowers/gan_checkpoint.pth ../outputs/pixel_flowers/gan_checkpoint_v3.pth
systemd-inhibit --what=sleep:idle --why=training python train.py
python evaluate.py ../outputs/pixel_flowers/snapshots/ema_step_*.pth
#    Afterwards, put v3 back: the app loads gan_checkpoint.pth (done: the retrain is gan_checkpoint_retrain.pth)
```

What to compare (GAN baseline: acc 87.9%, variety 0.99, FD 52.9; real: 92.0%, 1.00, 8.9):
- **FD** first: it's the number the GAN is weakest on.
- **variety** at the same time: diffusion with high guidance can win accuracy by losing variety, like truncation.
- Look at the sheets too: `python sample.py` (GAN). Diffusion sheets come with the app integration.

### Result: the GAN wins

Same data, batch and steps (40k), 500 samples per class, judge from `train_judge.py`:

| | judge accuracy | variety | FD (lower = better) |
|---|---|---|---|
| real images | 92.0% | 1.00 | 8.9 |
| **GAN v3, 40k** | 87.9% | 0.99 | **52.9** |
| GAN v3, truncation 0.7 | 96.2% | 0.68 | 77.5 |
| diffusion 30k, guidance 3 | 75.2% | 1.05 | 126.2 |
| **diffusion 30k, guidance 5** | 90.8% | 0.97 | **111.9** |
| diffusion 30k, guidance 7 | 95.0% | 0.90 | 129.3 |
| diffusion 40k, guidance 5 | 87.8% | 0.99 | 114.7 |

- Diffusion matches the GAN on accuracy and variety, but its FD is about twice as high: the judge recognizes
  its flowers, but they sit further from the real images overall.
- Guidance past 5 behaves like the GAN's truncation: accuracy up, variety down, FD worse.
- 30k beats 40k at every guidance, so diffusion starts to overfit the 2.7k images by 40k.
- Per class, diffusion is better at daisies (FD 103 vs 110, 82 at guidance 7) and far worse at sunflowers
  (243 vs 73).
- The GAN retrain from scratch scored 86.4% / FD 65.4 at 40k (best snapshot 25k: 90.9% / 52.1), so gaps of
  ~2 points of accuracy or ~10 FD between runs are noise.

The first evaluation used a plain `clamp(-1, 1)` on x0 in the sampler and scored 59% / FD 152: neon green,
yellow and magenta flowers, with the color set by the noise rather than the class. At the first DDIM step
1/sqrt(alpha_bar) ≈ 316, so small eps errors pushed each channel to ±1. `diffusion.py` now uses dynamic
thresholding (Imagen), which scales each image down instead of clipping each pixel. The model didn't change.

Still to do before shipping the GAN: packaging. Diffusion is worth another try with a bigger U-Net or at
128 px; if it comes back, it needs the **copying check** (nearest training image, week_5/module_2 Q5) and
app support (`generators.py` is the interface the app would use).

## Results (v3, 40k steps, ~45 min on the RTX 4050)

All five classes are recognizable: daisies and sunflowers are the cleanest, dandelions come out
as both seed heads and yellow blooms, roses and tulips vary in color. Roughly 5 in 8 raw samples
are good. The rest are smudged blobs or fragments, and they come from the same noise vectors whatever
the class.

Two ways to get fewer bad samples, both in the app:
- **Truncation** (`--truncation 0.7`): redraw noise values beyond ±t. In testing this made roses
  consistent but nearly identical, and didn't fix tulips. Mixed.
- **Best of N**: generate N, keep the one the week 3 classifier is most confident about. Ranking 64
  samples put real-looking flowers on top and blobs at the bottom, so it works as a filter against the worst
  samples, though the top pick is sometimes odd (fixed later, see "Best-of-N picks" above). The GAN's own discriminator was tried as the judge and was
  worse: it ranked textured blobs as its most "real" daisies.

### Measured (`evaluate.py`, 500 samples per class)

| | judge accuracy | variety | FD (lower = better) |
|---|---|---|---|
| real images (ceiling / noise floor) | 92.0% | 1.00 | 8.9 |
| v3, 40k steps | 87.9% | 0.99 | 52.9 |
| v3, 40k steps, truncation 0.7 | 96.2% | 0.68 | 77.5 |

- The GAN is nearly as recognizable as the real images and keeps their variety. FD is the number to
  bring down. Daisies are the weakest class (75% accuracy, highest FD).
- Truncation buys 8 points of accuracy for a third of the variety, and FD says it's worse overall:
  the numbers behind "mixed" above.
- Real accuracy is measured on the 20% the judge never trained on. Real FD compares two random halves.
- The best-of-N tests above used the week 3 classifier. On these 64px cut-outs it gets **31%** (it calls
  nearly everything a tulip; it was trained on full photos), which is why `train_judge.py` exists.

## Data pipeline (v3)

4,317 raw photos → **2,701 training images** (daisy 438, dandelion 724, rose 598, sunflower 437, tulip 504):

| filter | removed |
|---|---|
| 2-fold classifier audit (true-label confidence < 0.5) | 353 |
| object detector (person, chair, car, dining table...) | 167 |
| rembg cut-out < 5% of the photo (failed, or many tiny flowers) | 981 |
| cut-out more than 2× wider than tall (fields, rows of flowers) | 150 |

(The first two overlap, so 485 photos were skipped before rembg.)

Images are kept **smooth**. Pixelation happens after generation, in `pixelate.py`.

## Why v2 made a mesh of colors, and what v3 changed

| v2 | v3 |
|---|---|
| raw photos with people, fields, bouquets | audit + object detector + cut-out filters |
| centre crop of the whole photo | crop to the flower's bounding box, so it fills the frame |
| NEAREST resize + 16-color quantize *before* training (per-image palette noise) | smooth LANCZOS images, pixelate *after* |
| BCE + Sigmoid, D lr < G lr | hinge loss, TTUR (D 4e-4, G 1e-4) |
| label as an extra D channel | projection discriminator + spectral norm |
| translation-only augmentation via a Python loop | DiffAugment: color + translation + cutout, vectorized; plus real-only flips |
| ConvTranspose generator | Upsample + Conv generator |
| samples from the raw generator | samples from the EMA generator |

## Ideas for later
Measure each one with `evaluate.py` against the v3 row above (`train.py` now keeps EMA snapshots every
5k steps, so you can also check whether 40k was the best step).
- Conditional BatchNorm in G instead of concatenating the label. The bad noise vectors are bad for every
  class because the label only enters once, at the input (week 5's U-Net adds it in every block)
- Self-attention layer at 16×16 or 32×32 (SAGAN) for better global shape
- Conditional BatchNorm in G instead of concatenating the label
- 128×128 output
