# pixel_flowers

Pick a flower class, get a pixel-art flower. Later on: background color, palette size and pixel
size controls.

## Layout

```
config.py              paths, class names, image size (edit here, not in the scripts)
preprocess/
  clean.py             rembg background removal → black bg → center crop → 64×64 → 16-color quantize
  filter_empty.py      delete images where the cut-out is mostly black (failed rembg)
models/
  generator.py         conditional DCGAN generator (noise + class embedding → 64×64 RGB)
  discriminator.py     conditional discriminator with spectral norm
train.py               training loop with translation augmentation, resumable checkpoint
archive/v1/            first attempt, kept for comparison
```

## Running

Run everything from inside `pixel_flowers/` so the `config` import resolves:

```bash
cd pixel_flowers
python -m preprocess.clean          # data/raw → data/processed (resumable, slow: rembg on CPU)
python -m preprocess.filter_empty   # remove failed cut-outs
python train.py                     # progress grids → outputs/progress, checkpoint → outputs/
```

## Status

The current GAN (v2) produces **a mesh of colors instead of flower shapes**. Likely causes, roughly
from biggest to smallest:

1. **Dirty data.** The tf_flowers photos include people, sky, buildings, fields of many flowers, and
   flowers that fill only a small part of the frame. When `rembg` fails it leaves fragments, or keeps
   the person and drops the flower. `filter_empty.py` only catches the images that come out almost
   entirely black. With ~800 images per class, a few hundred bad ones go a long way.
2. **Pixelating before training.** Shrinking a ~300px photo to 64px with `NEAREST` creates aliasing
   speckle, and `quantize(16)` gives every image its own palette. The network ends up chasing
   high-frequency color noise instead of shape. It's easier to **train on smooth images** (resize with
   `LANCZOS`/`BOX`) and **pixelate the output** in the app. That also makes palette and pixel size
   options possible in the GUI.
3. **No sanity check.** The training loop was never shown to work on easy data (MNIST), so a bug and a
   hard dataset look the same.
4. **GAN details.** A slower learning rate for the discriminator than the generator (usually it's the
   other way around), BCE+Sigmoid rather than hinge loss, translation as the only augmentation (a
   dataset this small also needs color/cutout), and no EMA of the generator weights. On top of that, the
   `ConvTranspose2d` stack is prone to checkerboard patterns.

## Plan

1. **Data first.** Fine-tune a classifier (week 3 module 3) and use it, with CLIP zero-shot if needed,
   to drop images that aren't one clear flower. Make a contact sheet of what's left and check it by eye.
   Change `clean.py` to output smooth 64×64 images with no quantization.
2. **Prove the loop.** Train the GAN on MNIST, then on a *single* flower class at 32×32,
   unconditional. Move on only once shapes appear.
3. **Stabilize** (week 4 module 4): hinge loss, DiffAugment (color + translation + cutout), D lr ≥ G lr,
   EMA generator, `Upsample + Conv` in the generator.
4. **Conditional, 64×64, all 5 classes.** Use the classifier from step 1 to check that generated
   samples land in the right class.
5. **If the GAN still collapses**, switch to a small class-conditional diffusion model (week 5). It's
   slower to sample from but much more forgiving on small datasets, and it fits in 6 GB with AMP.
6. **GUI** (Tkinter, as in week 2): class dropdown, seed, Generate button. Post-processing options:
   pixel size, palette colors, and background color (easy to swap since outputs are on black).
