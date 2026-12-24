"""Backgrounds for scenes: transparent, a solid color, or a picture from assets/backgrounds/
(CC0 art, see assets/CREDITS.md), pixelated to the scene's size so it matches the flowers.

    finish(scene_rgba, "beach")                -> RGB image, scene composited over the pixelated beach
    finish(field_rgba, "meadow", horizon=34)   -> a field: only the picture's sky / scenery above its own
                                                  ground line is used, lined up with the field's horizon
    finish(scene_rgba, (255, 255, 255))        -> on white;  finish(scene_rgba, None) -> unchanged RGBA
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

if getattr(sys, "frozen", False):  # inside the PyInstaller bundle
    BACKGROUND_DIR = Path(sys._MEIPASS) / "assets" / "backgrounds"
else:
    BACKGROUND_DIR = Path(__file__).resolve().parent / "assets" / "backgrounds"
PICTURES = sorted(p.stem for p in BACKGROUND_DIR.glob("*.png"))
PICTURE_COLORS = 24  # palette of a pixelated picture: enough for a sky gradient, few enough to look pixel-art
# Where each picture's ground starts, as a fraction of its height: a field replaces everything below
# this with flowers. Pictures dropped into assets/backgrounds/ without an entry use DEFAULT_GROUND.
GROUND_LINE = {"beach": 0.47, "forest": 0.86, "meadow": 0.55, "mountains": 0.86, "mountains_sunset": 0.86,
               "village": 0.60}
DEFAULT_GROUND = 0.6


def load(name):
    return np.asarray(Image.open(BACKGROUND_DIR / f"{name}.png").convert("RGB"))


def fit(img, size):
    """Crop img to the aspect ratio of size = (width, height), keeping the bottom (that's where the
    ground or the scenery is), then shrink with AREA filtering."""
    h, w = img.shape[:2]
    W, H = size
    if w / h > W / H:   # too wide: crop the sides
        cw = round(h * W / H)
        img = img[:, (w - cw) // 2:(w - cw) // 2 + cw]
    else:               # too tall: crop the top
        img = img[h - round(w * H / W):]
    return np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize(size, Image.Resampling.BOX))  # area average


def quantize(rgb, colors=PICTURE_COLORS):
    return np.asarray(Image.fromarray(rgb).quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                                                    dither=Image.Dither.NONE).convert("RGB"))


@lru_cache(maxsize=32)  # the app asks for the same backdrop on every animation frame
def backdrop(name, size, horizon=None):
    """The picture pixelated to size = (width, height). With horizon (a row): the part of the picture
    above its ground line fills rows [0, horizon), the rest is the picture's ground color (a field covers it)."""
    img = load(name)
    W, H = size
    if horizon is None:
        return quantize(fit(img, size))
    ground = int(img.shape[0] * GROUND_LINE.get(name, DEFAULT_GROUND))
    out = np.empty((H, W, 3), np.uint8)
    out[:horizon] = fit(img[:ground], (W, max(horizon, 1)))
    out[horizon:] = img[ground:].reshape(-1, 3).mean(0).astype(np.uint8) if ground < img.shape[0] else out[horizon - 1]
    return quantize(out)


def haze_color(background, size, horizon):
    """The color far-away flowers fade into: the picture just above the horizon, or the solid color."""
    if background is None:
        return None
    if isinstance(background, str):
        sky = backdrop(background, tuple(size), horizon)
        return tuple(int(v) for v in sky[max(horizon - 3, 0):horizon].reshape(-1, 3).mean(0))
    return tuple(background)


def finish(scene, background, horizon=None):
    """scene: RGBA PIL image. background: None (keep transparent), an RGB tuple, or a picture name.
    horizon: the field's horizon row (fields only)."""
    if background is None:
        return scene
    if isinstance(background, str):
        canvas = Image.fromarray(backdrop(background, tuple(scene.size), horizon)).convert("RGBA")
    else:
        canvas = Image.new("RGBA", scene.size, (*background, 255))
    canvas.alpha_composite(scene)
    return canvas.convert("RGB")
