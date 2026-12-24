# pixel_flowers

Generate a pixel-art flower, bouquet or field of flowers: pick the flower types, tweak the look (grid, palette,
flattening, petal lines, outline), put it on a scenery background (meadow, forest, beach, mountains, village),
let the wind blow through the field, save a PNG or a looping GIF. Runs as a standalone app on Linux and Windows.

## Layout

```
config.py                  paths, class names, preprocessing thresholds, image sizes
preprocess/
  detect_objects.py        v3: COCO detector flags photos with people / furniture / vehicles -> objects.csv
  clean.py                 v3: raw -> processed: rembg cut-out of each photo, smooth 128px on black
  heads.py                 v4: raw -> heads: OWLv2 boxes each flower head, rembg cuts it out, CLIP drops clusters
data.py                    the training images as one tensor (v3 or v4 set, 64 or 128px)
models/
  generator.py             v3 generator, Upsample+Conv, 64x64
  discriminator.py         v3 projection discriminator with spectral norm
  gan128.py                v4 128px GAN: the v3 pair one stage deeper + self-attention at 32x32
  unet.py                  class-conditional U-Net with self-attention, for diffusion
train.py                   GAN training loop (v4 by default, --v3), resumable, progress grids, EMA snapshots
gan_tricks.py              hinge loss, DiffAugment, EMA (copy of week_4/module_4)
diffusion.py, train_diffusion.py   the diffusion model the GAN beat (see "GAN vs diffusion")
generators.py              one interface for GAN and diffusion checkpoints (used by evaluate.py)
train_judge.py             flower classifier trained on the training images (the "judge")
quality.py                 best-of-N: rank candidates by judge confidence + similarity to real flowers
evaluate.py                accuracy / variety / Frechet distance of any checkpoint, appended to eval.csv
sample.py                  sample sheets, smooth + pixelated (--truncation)
export_onnx.py             generator + judge -> weights/*.onnx, checked against torch

--- the app (numpy + Pillow + onnxruntime only: no torch, no OpenCV) ---
app.py                     Tkinter GUI (sv-ttk theme), generation in a worker thread, wind animation, GIF export
runtime.py                 ONNX generator + judge on the CPU, numpy noise (same seed -> same flower everywhere)
pixelate.py                smooth flower -> pixel sprite (mask, flatten, shrink, Lab palette, petal lines, outline)
scenes.py                  single / bouquet / field layouts, sprite cache, wind
backgrounds.py             solid or picture backgrounds, lined up with a field's horizon
imageops.py                the image operations the app needs, in numpy + Pillow (replaces a 170 MB OpenCV)
build_app.py               PyInstaller build for this OS + selftest of the result; --pack-weights
requirements-app.txt       what the app needs; requirements-build.txt adds PyInstaller
assets/                    CC0 background art, icon, CREDITS.md, build_backgrounds.py
archive/v1, archive/v2     earlier attempts
```

## Plan

Done in the v4 push (2026-12-24):
1. **Data v4**: one training image per flower head instead of per photo (`preprocess/heads.py`) ✅
2. **128px GAN** with self-attention and a mode-seeking loss (`models/gan128.py`, `train.py`), bf16 ✅.
   80k steps in 2 h 15 min; **shipped: the 25k EMA snapshot** (see "Results (v4)")
3. **Pixelation** that keeps petal structure: flatten, Lab palette, despeckle, petal lines ✅
4. **Scenes**: perspective field with haze, species patches and grass; bouquets with tiers, foliage, filler,
   three wraps ✅; **wind** animation + looping GIF export ✅
5. **Standalone app**: ONNX runtime, no torch / OpenCV in the app, PyInstaller build + selftest (incl. the
   window), GitHub Actions builds for Linux, Windows, macOS ✅ Linux verified here; Windows/macOS only by CI

Later: shrink the judge (it's 45 of the ~67 MB of v4 weights), a 128px judge, more flower classes.

## Running

From inside `pixel_flowers/`, with the venv active (`pip install -r ../requirements.txt`):

```bash
# 0. once: the cross-validated audit from week 3 (the wrong-label list both preprocessors use)
(cd ../week_3/module_3 && python crossval_audit.py)

# 1. data. v4 (heads): ~1 h, resumable; contact sheets of kept/rejected heads in outputs/pixel_flowers/heads_sheets/
systemd-inhibit --what=sleep:idle --why=preprocessing python -m preprocess.heads
#    (v3, only needed to retrain v3 or diffusion: python -m preprocess.detect_objects && python -m preprocess.clean)

# 2. train the v4 GAN: 80k steps at ~9.7 it/s = ~2 h 20 min on the RTX 4050 (bf16, batch 32).
#    Resumable: Ctrl+C any time, the same command continues from the last 2k-step checkpoint.
systemd-inhibit --what=sleep:idle --why=training python train.py
#    progress from another terminal:
python train.py --status                          # step, %, it/s, ETA clock time, losses, D gap, newest grid
tail -f ../outputs/pixel_flowers/train_v4.log     # every 100 steps + grids, snapshots, checkpoints, timestamped
#    progress grids every 1k steps in outputs/pixel_flowers/progress_v4/, EMA snapshots every 5k in snapshots/
#    (the 64px v3 GAN: python train.py --v3)

# 3. judge + numbers
python train_judge.py                 # ~1 min, trained on the v4 heads now (94.5% held-out)
python evaluate.py ../outputs/pixel_flowers/gan_checkpoint.pth ../outputs/pixel_flowers/snapshots/ema_v4_step_*.pth

# 4. the app
python export_onnx.py                 # newest GAN (v4 once trained) + judge -> weights/; or pass a snapshot path
python app.py                         # or ./launch.sh
```

## The app

`python app.py`, or `./launch.sh` (uses the repo's venv from any folder; a desktop entry can point at it, with
`assets/icon.png` as its icon). Space = random seed, ←/→ = previous/next seed, Ctrl+S = save PNG,
Ctrl+G = save the wind GIF (×4 to ×16, nearest-neighbour).

- **Scene**: single flower (pixel grid 16-64), bouquet (9 heads, 80×80) or field (30 unique heads placed
  ~150-250 times in perspective, 128×80). Tick several flower types to mix them.
- **Wind** (field): flowers and grass sway with a gust that sweeps across the field; the loop is 4 s at
  12 fps, so the GIF loops seamlessly. A frame takes ~4 ms.
- **Style**: colors per flower, flatten texture, petal lines, sharpness, 1-px selective outline. Style changes
  re-draw the flowers already generated; only scene / flowers / seed / quality run the GAN.
- **Background**: transparent, black, white, any color, or a picture from `assets/backgrounds/`. For a field
  only the picture's scenery above its own ground line is used (`backgrounds.GROUND_LINE`), lined up with the
  field's horizon, and far flowers fade into the sky color. Any PNG dropped there shows up.

Same seed → same picture on every machine: the noise comes from numpy and the model runs on onnxruntime's
CPU provider only (seeds changed once in v4, when the noise moved from torch to numpy).

### How the scenes are built
The model only knows whole flower heads (it was trained on cut-outs), so bouquets and fields are assembled
(`scenes.py`). A `SpriteBank` turns each smooth head into pixel sprites at whatever size, mirror, tilt, shade or
haze a layout asks for, and caches them.
- **Field**: rows from the horizon down; head size grows from 2 to 20 px with depth and flowers are spaced by
  their size, so there are no empty patches and no wall of heads. Species grow in patches (smooth noise),
  density varies in clumps, far rows fade into the haze, grass blades of each row cover the stems behind.
  Rows near the horizon are drawn once into a static layer; the rest sway.
- **Bouquet**: a back tier (smaller, in shade) and a front tier with a bigger focal flower, heads tilted
  outward, leaves along the stems, baby's breath, curved stems, and a seeded wrap: kraft/white/blush/sage/navy
  paper cone with a back sheet, a scalloped sleeve, or hand-tied stems; ribbon with a bow.

### Pixelation (petal edges and inner patterns)
`pixelate.py`, per head: mask → **flatten** (iterated bilateral filter: texture merges into flat regions,
edges between petals stay) → sharpen → area shrink over flower pixels only → **k-means palette in Lab**
→ **despeckle** (lone pixels take their neighbours' color) → **petal lines** (where two neighbouring pixels
differ by more than a Lab distance, the darker one is darkened: a rose's spiral, tulip petal overlaps, a
daisy's center) → 1-px outline. The first try at petal lines used image gradients and drew the GAN's
texture noise as lines (grey speckles on daisies); measuring the difference *after* flattening and
quantizing draws only region boundaries.

## Standalone app (Linux, Windows, macOS)

The app runs on `runtime.py` (onnxruntime, CPU) + numpy + Pillow, so the build is ~115 MB compressed instead
of the ~4 GB torch + CUDA would bundle. OpenCV was dropped for the same reason (`imageops.py`): its wheel alone
is ~170 MB, half the build, and native libraries are what tends to break across OSes.

**Using a build:** Linux: `tar xzf PixelFlowers-linux-x86_64.tar.gz`, run `PixelFlowers/PixelFlowers`, and
`PixelFlowers/install.sh` once to add it to the application menu (`--remove` undoes it). Windows: unzip, run
`PixelFlowers\PixelFlowers.exe` (unsigned, so SmartScreen asks once: More info -> Run anyway). macOS: unpack
`PixelFlowers.app`, right-click -> Open the first time (unsigned).

**Building one** (on the OS it's for; PyInstaller can't cross-compile):

```bash
python export_onnx.py <snapshot>      # weights/ (not in git); the shipped one is ema_v4_step_025000.pth
python -m venv /tmp/build && /tmp/build/bin/pip install -r requirements-build.txt   # clean: no torch
/tmp/build/bin/python build_app.py    # dist/PixelFlowers/ + dist/PixelFlowers-<os>-<arch>.tar.gz (.zip on Windows)
```

`build_app.py` runs the built executable with `--selftest` before archiving it: every scene, a wind GIF, and
a Tk window with the theme and an image (skipped only without a display). That last part exists because a
build once passed everything else and showed an empty window: Pillow's Tk bridge (`PIL._tkinter_finder`) is
imported lazily, PyInstaller missed it, and it's now a hidden import. On Linux the build also prunes libraries
nothing links to (a distro Python's Tcl drags in Graphviz's plugins and ~60 MB of codecs) and strips symbols.
Linux ships as `.tar.gz` because a zip loses the executable bit with Python's and some desktop unzippers.

**CI** (`.github/workflows/build-app.yml`) builds and selftests on `ubuntu-22.04` (older glibc, so it runs on
more distros; under `xvfb` so the window test runs), `windows-latest`, and `macos-latest` (best effort). The ONNX
weights come from a GitHub release:

```bash
python build_app.py --pack-weights                                   # dist/pixel-flowers-weights.zip
gh release create weights-v4 dist/pixel-flowers-weights.zip --title "Model weights v4" --notes "ONNX weights for the app"
# then: Actions -> Build app -> Run workflow (archives as artifacts), or push a tag v1.0 to attach them to a release
```

Why this avoids the onnxruntime Windows/Linux trouble: only the CPU package (`onnxruntime`, never
`onnxruntime-gpu` next to it), only the CPU execution provider, opset 17, pinned versions, and every build
is run on its own OS before it's published.

## Best-of-N picks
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

## Results (v4)

All measured on the v4 heads with the v4 judge (trained on them, 94.5% held-out), 500 samples per class:

| | acc | variety | FD | daisy | dandelion | rose | sunflower | tulip |
|---|---|---|---|---|---|---|---|---|
| real images | 94.5% | 1.00 | 9.9 | | | | | |
| v3 GAN, 40k | 83.7% | 1.09 | 54.9 | 110 | 34 | 151 | 113 | 164 |
| v4, 10k | 89.2% | 0.98 | 60.4 | 74 | 34 | 29 | 140 | 144 |
| v4, 20k | 90.8% | 1.05 | 30.1 | 58 | 31 | 31 | 83 | 60 |
| **v4, 25k (shipped)** | **93.3%** | 1.05 | **25.5** (24.6 at seed 1) | 50 | 25 | 28 | 61 | 52 |
| v4, 30k-50k | 87-89% | 1.06-1.13 | 31-37 | | | | | |
| v4, 55k | 88.5% | 1.12 | 28.2 (27.7) | | | | 96 | |
| v4, 60k-75k | 86-88% | 1.07-1.09 | 32-37 | | | | | |
| v4, 80k | 91.4% | 1.08 | 30.8 (32.0) | 58 | 55 | 42 | 75 | 78 |

- FD halves against v3, and every class improves; roses go from the worst class (151) to one of the best (28).
- Best at 25k, then a plateau at FD ~28-37 while D's real-fake gap kept widening (+0.6 at 20k to +1.7 at 70k):
  D starting to memorize the 2,446 images. Sunflowers swing most (FD 61-146 after 25k).
- A side effect: ~14-20% of raw samples come out on a flat grey or white square (two of the eight grid
  columns), never in the data. Likely DiffAugment's brightness jitter (D can't use background darkness) plus
  the mode-seeking loss rewarding it. The app handles it: `pixelate.flower_mask` takes the background
  color from the border, and best-of-N subtracts a penalty for a lit border (0 of 100 picks grey at best-of-4).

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

## Data pipeline (v4: heads)

4,317 raw photos (3,964 after the week 3 audit) → OWLv2 found 4,916 flower heads (≥ 64 px, not a cluster,
not hidden behind another head) → rembg cut 3,124 of them cleanly (752 tiny blobs, 1,008 merged with a
neighbour or cut off by the photo edge) → plus the v3 cut-out of each photo where no head survived →
CLIP "one <class> flower" vs "several / a bouquet / a vase / a petal / a person / an insect..." ≥ 0.4 →
**2,446 training images** (daisy 446, dandelion 656, rose 393, sunflower 507, tulip 444).

Fewer images than v3's 2,701, but v3's rose and tulip sets were about one third clusters, bouquets and
vases, which is where "a rose = a red clump" came from. Shape filters (solidity, roundness) couldn't tell
two touching roses from one; CLIP alone was too noisy (CLIP can't count). Finding the heads first and
checking each one with CLIP works. `python -m preprocess.heads --sheet` redraws the contact sheets.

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

## v4 model: what didn't work first

Pilots of 600-3000 steps before committing to the long run (`models/gan128.py` has the details):
- A BigGAN-style G (residual blocks + conditional BatchNorm fed by noise and label) collapsed every time:
  D(real) = D(fake) to 3 decimals, D loss exactly 2.0, one blob per class whatever the noise. Not the D
  (alone it separated real from fake in 100 steps, and a plain D collapsed the same way), not bf16 (fp32
  too). The v3 G one stage deeper trained healthily with the same D, so v4 is that + self-attention.
- That G still mostly ignored its noise at 128px: variety across noise 0.06-0.12 at 1-2k steps, where v3's G
  reached 0.29. Without its attention: no better. A **mode-seeking loss** (MSGAN: pairs of fakes with the same
  label should differ) brought it to 0.46-0.54 with a healthy D gap, and the 3k-step grid already shows radial
  daisies, spiky sunflowers, tulip cups and roses with a spiral center.
- fp32 at 128px: 1.9 it/s and 4.8 GB; bf16 autocast: 3.4 it/s and 2.5 GB (with the BigGAN-style pair). The
  final pair is smaller (G 5.5M params, 22 MB as ONNX): 9.7 it/s.

## Ideas for later
Measure each one with `evaluate.py` (`train.py` keeps EMA snapshots every 5k steps).
- ~~self-attention~~, ~~128×128 output~~: in v4. Conditional BatchNorm: tried, collapsed (see above);
  worth another try with label-only conditioning (no noise in the CBN input) and a lower D lr
- A smaller judge for the app (ResNet18 is 45 MB of the 58 MB of weights), or one trained at 128px
- Train on the v4 heads with flips + small rotations as real-data augmentation
- More flower classes (the head pipeline works for any class name OWLv2 and CLIP know)
