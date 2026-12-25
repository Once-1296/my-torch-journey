# Version history

## v1 and v2: a mesh of colors

The first attempts (`archive/v1`, `archive/v2`) trained a GAN on raw photos and produced colored noise. Looking
back, nearly every part was wrong at once, and there was no known-good training loop to tell a bug from a hard
dataset. The weekly modules were written to fix that, one piece at a time.

| v2 | v3 |
|---|---|
| raw photos with people, fields, bouquets | classifier audit + object detector + cut-out filters |
| centre crop of the whole photo | crop to the flower's bounding box |
| NEAREST resize + 16-color quantise *before* training | smooth LANCZOS images, pixelate *after* |
| BCE + Sigmoid, D lr < G lr | hinge loss, TTUR (D 4e-4, G 1e-4) |
| label as an extra D channel | projection discriminator + spectral norm |
| translation-only augmentation in a Python loop | DiffAugment: color + translation + cutout, vectorised; plus real-only flips |
| ConvTranspose generator | Upsample + Conv generator |
| samples from the raw generator | samples from the EMA generator |

## v3: the first working GAN (64 px)

40k steps, ~45 min on the RTX 4050. All five classes recognisable; ~5 in 8 raw samples good.
Judge accuracy 87.9%, variety 0.99, FD 52.9. Added: truncation, best-of-N with a dedicated judge,
`evaluate.py`.

## GAN vs diffusion (2026-12-18)

A class-conditional diffusion model with classifier-free guidance and DDIM, trained on identical data and budget,
reached FD 111.9 at best vs the GAN's 52.9. **The GAN shipped.** Details in
[Evaluation](evaluation.md#gan-vs-diffusion).

## App v1 (2026-12-18)

Scenes (single / bouquet / field), CC0 backgrounds, sharpen and outline, realism-ranked best-of-N, sv-ttk theme.
Ran from the repo's virtualenv with torch.

## v4 (2026-12-24)

- **Data**: one image per flower head (OWLv2 + rembg + CLIP), 2,446 images.
- **Model**: 128 px, self-attention, mode-seeking loss, bf16. FD 54.9 → 25.5.
- **Pixelation**: flatten, Lab palette, despeckle, petal lines.
- **Scenes**: perspective field with haze, species patches and grass; tiered bouquets with wraps; wind animation
  and looping GIF export.
- **Standalone app**: ONNX runtime, no torch or OpenCV, PyInstaller builds + selftest, CI for 3 OSes.

## Releases

| tag | date | contents |
|---|---|---|
| `weights-v4` | 2026-12-24 | ONNX generator + judge + real features |
| `v1.0` | 2026-12-24 | first standalone builds (Linux, Windows, macOS) |
| `v1.1` | 2026-12-25 | fix: crash when a slider moved while a smaller scene was generating; CI action updates |
