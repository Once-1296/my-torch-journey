"""Turn a smooth generated flower into pixel art. Pure post-processing, no learning involved.

1. mask: the GAN draws flowers on black (sometimes on grey, see flower_mask). Pixels close to the
   background color are background unless enclosed by the flower (a sunflower's center). Specks and
   stray fragments are dropped.
2. flatten: an iterated bilateral filter merges the GAN's photo texture into flat regions of color (one
   per petal, more or less), so the palette below picks petal colors instead of texture noise
3. sharpen (unsharp mask) so petal edges survive the shrink
4. shrink to `grid` x `grid` pixels with AREA filtering, flower pixels only (no dark rim from the background)
5. reduce to `colors` colors: k-means in Lab space (perceptual: two greens a human can't tell apart
   aren't worth two palette slots), then despeckle (a lone pixel takes its neighbours' color)
6. petal lines: where two neighbouring pixels differ a lot in color (a petal over another petal,
   petals against the center), the darker one is darkened further: the inner outlines pixel artists draw
7. outline: a 1-px ring around the flower in a darkened copy of the neighbouring color
8. (pixelate only) scale back up with NEAREST so every pixel becomes a crisp square

`prepare(img, flatten)` does the expensive per-flower part once (mask + flatten); `flower_sprite` then makes
sprites of any size from it cheaply (scenes.py makes dozens of sizes of the same head).
Only numpy and Pillow (imageops.py): the packaged app ships without torch, scipy or OpenCV.
"""
import numpy as np
from PIL import Image

from imageops import (components, erode, fill_holes, flatten_colors, gaussian_blur, kmeans, lab_to_rgb, opening,
                      resize, resize_area, rgb_to_lab)

BACKGROUND_THRESHOLD = 24  # pixels within this of the background color (max over R,G,B) count as background
MIN_PART = 0.05            # flower fragments smaller than 5% of the largest one are dropped
OUTLINE_DARKEN = 0.35      # outline color = this x the flower color next to it
LINE_DARKEN = 0.6          # petal line color = this x the pixel's own color
WORK_SIZE = 64             # heads are prepared at this size: no sprite is bigger (the 128px v4 heads are shrunk)


def background_color(rgb):
    """Median color of the image's 2-px border. The training images are all on pure black, but the v4 GAN
    drew ~1 in 6 flowers on a flat grey square by 20k steps (DiffAugment's brightness jitter hides
    background brightness from D, and the mode-seeking loss rewards it), so don't assume black."""
    border = np.concatenate([rgb[:2].reshape(-1, 3), rgb[-2:].reshape(-1, 3),
                             rgb[:, :2].reshape(-1, 3), rgb[:, -2:].reshape(-1, 3)])
    return np.median(border, axis=0)


def flower_mask(img):
    """Float alpha [H, W] in [0, 1] at the image's own size, 1 = flower."""
    rgb = np.asarray(img.convert("RGB"))
    distance = np.abs(rgb.astype(np.float32) - background_color(rgb)).max(axis=2)  # black bg: = max(R, G, B)
    flower = opening(fill_holes(distance >= BACKGROUND_THRESHOLD))
    labels, areas = components(flower)
    if len(areas) > 1:
        keep = 1 + np.flatnonzero(areas >= MIN_PART * areas.max())
        flower = np.isin(labels, keep)
    return flower.astype(np.float32)


def sharpen(rgb, amount):
    """Unsharp mask: rgb + amount * (rgb - blur). amount 0 = off."""
    if not amount:
        return rgb
    blur = gaussian_blur(rgb, 1.0).astype(np.float32)
    return (rgb.astype(np.float32) * (1 + amount) - blur * amount).round().clip(0, 255).astype(np.uint8)


class Prepared:
    """A head's mask and flattened colors at WORK_SIZE, computed once, shared by every sprite size.
    trimmed = the mask shrunk by a pixel (see flower_sprite)."""
    def __init__(self, rgb, alpha):
        self.rgb, self.alpha, self.trimmed = rgb, alpha, erode(alpha)


def prepare(img, flatten=0.4):
    """img: PIL RGB (the GAN's output, any size). flatten 0..1: how strongly texture is merged into flat regions."""
    rgb = np.asarray(img.convert("RGB"))
    if rgb.shape[0] != WORK_SIZE:  # area average when shrinking (keeps thin petals), bicubic when growing
        rgb = resize(rgb, (WORK_SIZE, WORK_SIZE), Image.Resampling.BOX if rgb.shape[0] > WORK_SIZE else Image.Resampling.BICUBIC)
    alpha = flower_mask(Image.fromarray(rgb))
    return Prepared(flatten_colors(rgb, flatten), alpha)


def lab_palette(pixels, colors):
    """k-means in Lab on [N, 3] uint8 RGB pixels -> (labels [N], palette [K, 3] uint8 RGB)."""
    lab = rgb_to_lab(pixels)
    k = min(colors, len(np.unique(pixels, axis=0)))
    labels, centers = kmeans(lab, k, seed=0)  # fixed seed: same flower -> same sprite
    return labels, lab_to_rgb(centers)


def despeckle(index, solid):
    """index [h, w] palette indices. A flower pixel none of whose 4 neighbours shares its color takes
    the most common neighbour color (lone pixels read as noise at pixel-art scale)."""
    h, w = index.shape
    pad = np.pad(np.where(solid, index, -1), 1, constant_values=-1)
    neighbours = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])  # up, down, left, right
    lonely = solid & ~(neighbours == index[None]).any(0)
    out = index.copy()
    for y, x in zip(*np.nonzero(lonely)):
        values = neighbours[:, y, x]
        values = values[values >= 0]
        if len(values):
            out[y, x] = np.bincount(values).argmax()
    return out


def petal_lines(rgb, solid, strength):
    """Darken the darker pixel of every neighbouring pair whose colors differ by more than a Lab
    distance threshold (strength 1 -> 18, 0.5 -> 30, the edges between petals and against the center).
    Only inside the flower: the silhouette gets the outline instead."""
    if strength <= 0:
        return rgb
    threshold = 42 - 24 * strength
    lab = rgb_to_lab(rgb)
    inner = erode(solid.astype(np.uint8)).astype(bool)
    line = np.zeros(solid.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = lab[:lab.shape[0] - dy, :lab.shape[1] - dx]
        b = lab[dy:, dx:]
        edge = np.linalg.norm(a - b, axis=2) > threshold
        a_darker = a[..., 0] < b[..., 0]
        line[:line.shape[0] - dy, :line.shape[1] - dx] |= edge & a_darker
        line[dy:, dx:] |= edge & ~a_darker
    line &= inner
    out = rgb.copy()
    out[line] = (out[line] * LINE_DARKEN).astype(np.uint8)
    return out


def add_outline(rgba):
    """Colors every transparent pixel next to the flower (4-neighbours) with the darkened average
    of those flower neighbours. Selective outline: a rose gets a dark red edge, a daisy a grey one."""
    rgb = rgba[..., :3].astype(np.float32)
    solid = (rgba[..., 3] > 0).astype(np.float32)

    def cross_sum(a):  # sum of the 4 neighbours, zero outside the image
        p = np.pad(a, [(1, 1), (1, 1)] + [(0, 0)] * (a.ndim - 2))
        return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    neighbours = cross_sum(solid)
    color_sum = cross_sum(rgb * solid[..., None])
    ring = (solid == 0) & (neighbours > 0)
    out = rgba.copy()
    out[ring, :3] = (OUTLINE_DARKEN * color_sum[ring] / neighbours[ring, None]).astype(np.uint8)
    out[ring, 3] = 255
    return out


def flower_sprite(head, grid=32, colors=16, outline=True, sharpness=0.6, lines=0.4, flatten=0.4):
    """head: PIL RGB image (the GAN's output) or a Prepared. Returns an RGBA PIL image, grid x grid,
    alpha 0 or 255. With an outline, the flower is shrunk one pixel so the ring still fits.
    Tiny sprites (scenes.py's far-away flowers) skip lines and despeckling: at 6px they'd erase the flower."""
    prep = head if isinstance(head, Prepared) else prepare(head, flatten)
    rgb = sharpen(prep.rgb, sharpness).astype(np.float32)
    alpha = prep.alpha
    inner = grid - 2 if outline else grid
    # Colors are averaged over the flower pixels only (alpha-weighted), from a mask trimmed by one pixel:
    # a plain resize mixes the black background into the edge pixels and leaves a dark rim
    trimmed = prep.trimmed
    weight = resize_area(trimmed, (inner, inner))
    small = resize_area(rgb * trimmed[..., None], (inner, inner))
    small = (small / np.maximum(weight, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)
    solid = (resize_area(alpha, (inner, inner)) >= 0.5) & (weight > 1e-4)

    if solid.sum() > colors and colors:
        labels, palette = lab_palette(small[solid], colors)
        index = np.zeros(solid.shape, np.int32)
        index[solid] = labels
        if inner >= 12:
            index = despeckle(index, solid)
        small = palette[index]
        if inner >= 12:
            small = petal_lines(small, solid, lines)

    rgba = np.zeros((grid, grid, 4), np.uint8)
    pad = (grid - inner) // 2
    rgba[pad:pad + inner, pad:pad + inner, :3] = small
    rgba[pad:pad + inner, pad:pad + inner, 3] = np.where(solid, 255, 0)
    if outline:
        rgba = add_outline(rgba)
    return Image.fromarray(rgba, "RGBA")


def pixelate(img, grid=32, colors=16, background=(0, 0, 0), scale=8, outline=True, sharpness=0.6, lines=0.4,
             flatten=0.4):
    """img: PIL RGB image. background: RGB tuple, or None to keep it transparent (returns RGBA)."""
    out = flower_sprite(img, grid, colors, outline, sharpness, lines, flatten)
    if background is not None:
        canvas = Image.new("RGB", out.size, tuple(background))
        canvas.paste(out, mask=out)
        out = canvas
    return out.resize((grid * scale, grid * scale), Image.Resampling.NEAREST)
