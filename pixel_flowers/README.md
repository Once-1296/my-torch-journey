# pixel_flowers

Pick a flower class, generate a flower, tweak the pixel-art look (grid size, palette, background), save it.

## Layout

```
config.py                  paths, class names, preprocessing thresholds, image size
preprocess/
  detect_objects.py        COCO detector flags photos with people / furniture / vehicles → objects.csv
  clean.py                 raw → processed: skip junk, rembg cut-out, crop to the flower, smooth 128px on black
models/
  generator.py             conditional generator, Upsample+Conv, 64×64 RGB
  discriminator.py         projection discriminator with spectral norm
gan_tricks.py              hinge loss, DiffAugment, EMA (copy of week_4/module_4)
train.py                   v3 training loop, resumable, progress grids every 500 steps
pixelate.py                smooth image → pixel art (grid, palette, background swap)
sample.py                  sample sheets, smooth + pixelated
app.py                     Tkinter GUI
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
python sample.py                      # outputs/pixel_flowers/samples/
python app.py
```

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
- Self-attention layer at 16×16 or 32×32 (SAGAN) for better global shape
- Conditional BatchNorm in G instead of concatenating the label
- 128×128 output
- A small class-conditional diffusion model (week 5) to compare against
