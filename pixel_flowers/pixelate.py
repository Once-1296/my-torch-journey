"""Turn a smooth generated flower into pixel art. Pure post-processing, no learning involved.

1. replace the (near-)black background with any color, using a mask from brightness
   (dark areas enclosed by the flower are kept)
2. shrink to `grid` x `grid` pixels with BOX filtering (each new pixel = average of its block)
3. reduce to `colors` colors (median cut palette)
4. scale back up with NEAREST so every pixel becomes a crisp square
"""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

BACKGROUND_THRESHOLD = 24  # pixels darker than this (max of R,G,B) count as background


def background_mask(img):
    """True where the image is background (the GAN draws flowers on black).
    Only dark regions connected to the border count: a sunflower's dark center is enclosed by
    petals, so it's a hole in the flower, not background."""
    dark = np.asarray(img.convert("RGB")).max(axis=2) < BACKGROUND_THRESHOLD
    return ~binary_fill_holes(~dark)


def pixelate(img, grid=32, colors=16, background=(0, 0, 0), scale=8):
    """img: PIL RGB image. background: RGB tuple, or None to keep it transparent (returns RGBA)."""
    img = img.convert("RGB")
    small = img.resize((grid, grid), Image.Resampling.BOX)
    is_bg = background_mask(small)

    # Palette from the flower pixels only, so the background doesn't waste palette slots
    pixels = np.asarray(small)
    flower_pixels = pixels[~is_bg].reshape(1, -1, 3)
    if flower_pixels.size and colors:
        palette_img = Image.fromarray(flower_pixels.astype(np.uint8)).quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
        small = small.quantize(palette=palette_img, dither=Image.Dither.NONE).convert("RGB")
        pixels = np.asarray(small).copy()

    if background is None:
        rgba = np.dstack([pixels, np.where(is_bg, 0, 255).astype(np.uint8)])
        out = Image.fromarray(rgba, "RGBA")
    else:
        pixels[is_bg] = background
        out = Image.fromarray(pixels)
    return out.resize((grid * scale, grid * scale), Image.Resampling.NEAREST)
