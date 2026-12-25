# Known limitations

An honest list: what doesn't work yet, what it costs, and what would fix it.

## Model and samples

!!! warning "Grey-square samples"
    About **14-20% of raw samples** come out on a flat grey or white square, which never occurs in the training
    data. The likely cause is DiffAugment's brightness jitter (D can't use background darkness as a cue) combined
    with the mode-seeking loss rewarding any difference between samples.
    **Mitigation in the app:** `pixelate.flower_mask` takes the background color from the border, and best-of-N
    subtracts a penalty for a lit border (0 of 100 picks grey at best-of-4). At best-of-1 they still show up.

- **Bad samples remain.** Some samples are blobs or fragments, and they come from the same noise vectors
  whatever the class. Best-of-N filters most of them; when all N candidates are bad, so is the pick.
- **Discriminator memorisation after ~25k steps.** D's real-fake gap keeps widening and FD plateaus at 28-37; the
  shipped weights are an early snapshot, not a converged model. More data or stronger regularisation would help.
- **Sunflowers are the least stable class** (per-class FD 61 at 25k, swinging up to 146 in later snapshots).
- **Only five classes**, the ones in tf_flowers. The head pipeline (OWLv2 + CLIP) works for any class name both
  models know, but more classes need new photos and a retrain.
- **Heads only.** The GAN was trained on cut-out heads, so stems, leaves, bouquets and fields are drawn
  procedurally, not generated. They look assembled because they are.
- **Petal detail at small sizes.** At a 16 px grid or as a 2-6 px head at the back of a field, structure like a
  rose spiral is gone: there are too few pixels to draw it.
- **Conditional BatchNorm / BigGAN-style G collapsed** in every pilot and was dropped. Label-only CBN with a lower D
  learning rate was not tried.

## Evaluation

- **FD is computed with the project's own judge** (ResNet18, 512-dim features), not Inception. Numbers are comparable
  between runs here, not with published FID values.
- **The judge saturates.** Its probabilities are ~1.00 for many candidates; that's why best-of-N adds a
  similarity term. It's also 64 px-based: generated 128 px heads are downscaled for it.
- **v3 and v4 numbers use different judges and data** unless a row says otherwise (the v4 table re-scores v3 on the
  v4 heads).
- **Run-to-run noise** is ~2 accuracy points and ~10 FD between training runs, ~1 FD between evaluation seeds. Smaller
  differences aren't meaningful.
- **Diffusion lost at a small budget**: 64 px, an 11.5 M-parameter U-Net, 40k steps on 2.7k images. A bigger U-Net
  or 128 px might change the result; it would then need the nearest-training-image copying check.

## App and distribution

- **Builds are unsigned.** Windows SmartScreen and macOS Gatekeeper warn on first run.
- **Windows and macOS builds are only verified by CI** (build + `--selftest` on GitHub's runners), never on a real
  machine of the author's. macOS is Apple Silicon only and best effort.
- **Size: ~110 MB per build.** The judge is 45 MB of the ~67 MB of weights; a smaller judge would cut that.
- **CPU only.** A field (30 heads × best-of-4) takes ~1-2 s to generate on a 16-thread laptop CPU; a slow machine at
  best-of-16 waits noticeably. Generation runs in a worker thread, so the window stays responsive.
- **Seeds changed once** (v4, when the noise moved from torch to numpy): seeds saved before v4 give other flowers.

## Training environment

- Everything was trained on one laptop GPU (RTX 4050, 6 GB). Training scripts assume CUDA for reasonable speed; they
  run on CPU but far too slowly for the full schedule.
- `data/` and `outputs/` are not in git. Reproducing the paper's figures needs the trained checkpoints and logs.

## Ideas for later

- A smaller judge (or one trained at 128 px)
- Flips + small rotations as real-data augmentation on the v4 heads
- Label-only conditional BatchNorm with a lower D learning rate
- More flower classes through the existing head pipeline
- Diffusion again with a bigger U-Net at 128 px, plus the copying check
