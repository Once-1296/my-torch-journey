"""Turn a smooth generated flower into pixel art. Pure post-processing, no learning involved.

1. mask: the GAN draws flowers on black. Dark regions touching the border are background; dark
   regions enclosed by the flower (a sunflower's center) are kept. Specks and stray fragments are dropped.
2. sharpen (unsharp mask) so petal edges survive the shrink
3. shrink to `grid` x `grid` pixels with AREA filtering (each new pixel = average of its block)
4. reduce to `colors` colors (median cut palette, from the flower pixels only)
5. outline: a 1-px ring around the flower in a darkened copy of the neighbouring color
6. scale back up with NEAREST so every pixel becomes a crisp square

`flower_sprite` returns the transparent sprite (used by scenes.py); `pixelate` puts it on a background.
"""
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

BACKGROUND_THRESHOLD = 24  # pixels darker than this (max of R,G,B) count as background
MIN_PART = 0.05            # flower fragments smaller than 5% of the largest one are dropped
OUTLINE_DARKEN = 0.35      # outline color = this x the flower color next to it


def flower_mask(img):
    """Float alpha [H, W] in [0, 1] at the image's own size, 1 = flower."""
    rgb = np.asarray(img.convert("RGB"))
    flower = binary_fill_holes(rgb.max(axis=2) >= BACKGROUND_THRESHOLD)
    flower = cv2.morphologyEx(flower.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(flower, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.flatnonzero(areas >= MIN_PART * areas.max())
        flower = np.isin(labels, keep).astype(np.uint8)
    return flower.astype(np.float32)


def sharpen(rgb, amount):
    """Unsharp mask: rgb + amount * (rgb - blur). amount 0 = off."""
    if not amount:
        return rgb
    blur = cv2.GaussianBlur(rgb, (0, 0), 1.0)
    return cv2.addWeighted(rgb, 1 + amount, blur, -amount, 0)


def add_outline(rgba):
    """Colors every transparent pixel next to the flower (4-neighbours) with the darkened average
    of those flower neighbours. Selective outline: a rose gets a dark red edge, a daisy a grey one."""
    rgb = rgba[..., :3].astype(np.float32)
    solid = (rgba[..., 3] > 0).astype(np.float32)
    cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)
    neighbours = cv2.filter2D(solid, -1, cross, borderType=cv2.BORDER_CONSTANT)
    color_sum = cv2.filter2D(rgb * solid[..., None], -1, cross, borderType=cv2.BORDER_CONSTANT)
    ring = (solid == 0) & (neighbours > 0)
    out = rgba.copy()
    out[ring, :3] = (OUTLINE_DARKEN * color_sum[ring] / neighbours[ring, None]).astype(np.uint8)
    out[ring, 3] = 255
    return out


def flower_sprite(img, grid=32, colors=16, outline=True, sharpness=0.6):
    """img: PIL RGB image (the GAN's 64x64 output). Returns an RGBA PIL image, grid x grid,
    alpha 0 or 255. With an outline, the flower is shrunk one pixel so the ring still fits."""
    rgb = sharpen(np.asarray(img.convert("RGB")), sharpness).astype(np.float32)
    alpha = flower_mask(img)
    inner = grid - 2 if outline else grid
    # Colors are averaged over the flower pixels only (alpha-weighted), from a mask trimmed by one pixel:
    # a plain resize mixes the black background into the edge pixels and leaves a dark rim
    trimmed = cv2.erode(alpha, np.ones((3, 3), np.uint8))
    weight = cv2.resize(trimmed, (inner, inner), interpolation=cv2.INTER_AREA)
    small = cv2.resize(rgb * trimmed[..., None], (inner, inner), interpolation=cv2.INTER_AREA)
    small = (small / np.maximum(weight, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)
    solid = (cv2.resize(alpha, (inner, inner), interpolation=cv2.INTER_AREA) >= 0.5) & (weight > 0)

    flower_pixels = small[solid].reshape(1, -1, 3)
    if flower_pixels.size and colors:
        palette = Image.fromarray(flower_pixels).quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
        small = np.asarray(Image.fromarray(small).quantize(palette=palette, dither=Image.Dither.NONE).convert("RGB"))

    rgba = np.zeros((grid, grid, 4), np.uint8)
    pad = (grid - inner) // 2
    rgba[pad:pad + inner, pad:pad + inner, :3] = small
    rgba[pad:pad + inner, pad:pad + inner, 3] = np.where(solid, 255, 0)
    if outline:
        rgba = add_outline(rgba)
    return Image.fromarray(rgba, "RGBA")


def pixelate(img, grid=32, colors=16, background=(0, 0, 0), scale=8, outline=True, sharpness=0.6):
    """img: PIL RGB image. background: RGB tuple, or None to keep it transparent (returns RGBA)."""
    out = flower_sprite(img, grid, colors, outline, sharpness)
    if background is not None:
        canvas = Image.new("RGB", out.size, tuple(background))
        canvas.paste(out, mask=out)
        out = canvas
    return out.resize((grid * scale, grid * scale), Image.Resampling.NEAREST)
