"""Bouquets and fields built from generated flower heads. Pure post-processing, no learning involved.

The GAN only knows whole flower heads (it was trained on cut-outs), so a scene is assembled:
generate N heads with different noise, turn each into a pixel sprite (pixelate.flower_sprite),
then draw stems, leaves and a wrap as pixel shapes and paste the heads back to front.

    scene = make_scene("bouquet", gen, judge, ["rose", "tulip"], seed=3, device=device)  # RGBA, canvas size

or, to restyle without regenerating: heads = generate_heads(...); compose("bouquet", heads, seed, colors=8)

Everything is drawn at pixel-art resolution (one array element = one art pixel), without
anti-aliasing, so the result stays crisp when scaled up with NEAREST.
"""
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from config import CLASSES
from pixelate import flower_sprite
from sample import sample_noise

SCENES = ["single", "bouquet", "field"]
CANVAS = {"bouquet": (64, 64), "field": (96, 64)}  # (width, height) in art pixels; single = grid x grid

STEM = (54, 110, 40, 255)
STEM_DARK = (30, 66, 26, 255)
LEAF = (78, 140, 52, 255)
WRAP = (214, 180, 132, 255)
WRAP_DARK = (150, 112, 74, 255)
RIBBON = (190, 50, 60, 255)
GRASS = [(58, 112, 46), (70, 128, 52), (84, 146, 58), (98, 160, 66)]  # far -> near


@torch.no_grad()
def generate_heads(gen, judge, labels, seed, device, best_of=4, truncation=None):
    """One flower per label (class index). Each gets `best_of` candidates, the judge keeps the best
    (right class + closest to real flowers, quality.py). Returns smooth 64px PIL images."""
    n, k = len(labels), best_of if judge.model is not None else 1
    label_t = torch.tensor(labels, device=device).repeat_interleave(k)
    images = gen(sample_noise(n * k, seed, device, truncation), label_t)
    if k > 1:
        scores = torch.cat([judge.quality_scores(i, l) for i, l in zip(images.split(256), label_t.split(256))]).view(n, k)
        images = images.view(n, k, *images.shape[1:])[torch.arange(n), scores.argmax(1)]
    return [to_pil_image((img.clamp(-1, 1) + 1) / 2) for img in images.cpu()]


def paste(canvas, sprite, x, y):
    """Alpha-over a binary-alpha RGBA sprite (numpy) onto the canvas, top-left at (x, y), clipped."""
    h, w = sprite.shape[:2]
    H, W = canvas.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    part = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    solid = part[..., 3] > 0
    canvas[y0:y1, x0:x1][solid] = part[solid]


def draw_leaf(canvas, x, y, angle, size):
    """Small pointed leaf: a filled ellipse with a darker rim."""
    axes = (max(size, 2), max(size // 2, 1))
    cv2.ellipse(canvas, (int(x), int(y)), axes, angle, 0, 360, LEAF, -1, cv2.LINE_8)
    cv2.ellipse(canvas, (int(x), int(y)), axes, angle, 0, 360, STEM_DARK, 1, cv2.LINE_8)


def sprite(head, size, style):
    """style: dict(colors, outline, sharpness). Sprites under 12 px skip the outline, it would eat the flower."""
    return np.asarray(flower_sprite(head, int(size), style["colors"], style["outline"] and size >= 12,
                                    style["sharpness"]))


def single(heads, style, rng, grid):
    return sprite(heads[0], grid, style).copy()


def bouquet(heads, style, rng, grid=None):
    """Heads on a dome, stems gathered into a paper cone with a ribbon."""
    W, H = CANVAS["bouquet"]
    canvas = np.zeros((H, W, 4), np.uint8)
    cx, gather_y = W // 2, int(H * 0.60)
    n = len(heads)

    # Head centres: spread over the top of an ellipse, the middle ones higher
    spread = np.linspace(-1, 1, n) if n > 1 else np.zeros(1)
    rng.shuffle(spread)
    xs = cx + spread * W * 0.28 + rng.uniform(-2, 2, n)
    ys = H * 0.26 + np.abs(spread) ** 1.5 * H * 0.16 + rng.uniform(-2, 3, n)
    sizes = rng.integers(20, 25, n)

    # Stems from every head to the gather point, then a bundle into the wrap
    for x, y in zip(xs, ys):
        cv2.line(canvas, (int(x), int(y)), (cx + int(rng.integers(-2, 3)), gather_y), STEM, 1, cv2.LINE_8)
    cv2.rectangle(canvas, (cx - 2, gather_y), (cx + 2, H - 4), STEM, -1)
    for x, y in zip(xs, ys):
        side = -1 if x < cx else 1
        draw_leaf(canvas, x + side * 6, y + 9, 35 * side, int(rng.integers(4, 6)))

    # Back to front: higher heads are further away
    for i in np.argsort(ys):
        s = int(sizes[i])
        paste(canvas, sprite(heads[i], s, style), int(xs[i]) - s // 2, int(ys[i]) - s // 2)

    # Paper cone, drawn last so it covers the stem bundle
    top_y, top_w, bot_w = gather_y - 4, 14, 3
    cone = np.array([[cx - top_w, top_y], [cx + top_w, top_y], [cx + bot_w, H - 2], [cx - bot_w, H - 2]], np.int32)
    cv2.fillPoly(canvas, [cone], WRAP, cv2.LINE_8)
    cv2.line(canvas, (cx, top_y + 1), (cx + bot_w - 1, H - 3), WRAP_DARK, 1, cv2.LINE_8)  # paper fold
    cv2.polylines(canvas, [cone], True, WRAP_DARK, 1, cv2.LINE_8)
    ribbon_y = top_y + (H - 2 - top_y) // 2
    half = int(top_w + (bot_w - top_w) * (ribbon_y - top_y) / (H - 2 - top_y))
    cv2.line(canvas, (cx - half, ribbon_y), (cx + half, ribbon_y), RIBBON, 2, cv2.LINE_8)
    return canvas


def field(heads, style, rng, grid=None, horizon=0.40):
    """Flowers scattered in depth: small and dense near the horizon, big at the bottom. horizon: where
    the grass starts, as a fraction of the height (lower it to leave room for a picture background)."""
    W, H = CANVAS["field"]
    canvas = np.zeros((H, W, 4), np.uint8)
    horizon = int(H * horizon)
    bands = np.linspace(horizon, H, len(GRASS) + 1).astype(int)  # banded meadow
    for color, (a, b) in zip(GRASS, zip(bands[:-1], bands[1:])):
        canvas[a:b] = (*color, 255)
    for _ in range(W * 2):  # grass tufts break up the band edges
        x, y = int(rng.integers(0, W)), int(rng.integers(horizon, H))
        canvas[max(y - 1, horizon):y + 1, x] = (*GRASS[0], 255)

    n = len(heads)
    depth = np.sort(rng.uniform(0, 1, n) ** 1.5)   # 0 = horizon, 1 = front; more flowers far away
    ys = horizon + depth * (H - horizon) * 0.95
    xs = rng.uniform(0, W, n)
    sizes = np.round(6 + depth * 12).astype(int)     # 6 px at the horizon, 18 px in front
    for x, y, s, head in zip(xs, ys, sizes, heads):  # depth is sorted: far ones first
        stem = max(s // 2, 2)
        cv2.line(canvas, (int(x), int(y)), (int(x), int(y) + stem), STEM_DARK, 1, cv2.LINE_8)
        paste(canvas, sprite(head, s, style), int(x) - s // 2, int(y) - s // 2)
    return canvas


COUNTS = {"single": 1, "bouquet": 7, "field": 36}


def scene_labels(kind, classes, count=None):
    """Class index per head. classes: list of names, cycled (one name = one kind of flower,
    several = a mixed bouquet / field)."""
    n = 1 if kind == "single" else count or COUNTS[kind]
    return [CLASSES.index(classes[i % len(classes)]) for i in range(n)]


def compose(kind, heads, seed, colors=16, outline=True, sharpness=0.6, grid=32, horizon=0.40):
    """Lay out already generated heads (cheap, no model: re-run it when a style slider moves).
    Same seed -> same layout. Returns an RGBA PIL image at CANVAS[kind] size (single: grid x grid)."""
    style = dict(colors=colors, outline=outline, sharpness=sharpness)
    rng = np.random.default_rng(seed)
    if kind == "field":
        canvas = field(heads, style, rng, horizon=horizon)
    else:
        canvas = {"single": single, "bouquet": bouquet}[kind](heads, style, rng, grid)
    return Image.fromarray(canvas, "RGBA")


def make_scene(kind, gen, judge, classes, seed, device, best_of=4, truncation=None, count=None, **style):
    """Generate + compose in one call. style: compose()'s keyword arguments."""
    heads = generate_heads(gen, judge, scene_labels(kind, classes, count), seed, device, best_of, truncation)
    return compose(kind, heads, seed, **style)
