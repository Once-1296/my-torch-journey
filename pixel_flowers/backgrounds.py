"""Backgrounds for scenes: transparent, a solid color, or a picture from assets/backgrounds/
(CC0 art, see assets/CREDITS.md), pixelated to the scene's size so it matches the flowers.

    finish(scene_rgba, "beach")          -> RGB image, scene composited over the pixelated beach
    finish(scene_rgba, (255, 255, 255))  -> on white;  finish(scene_rgba, None) -> unchanged RGBA
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BACKGROUND_DIR = Path(__file__).resolve().parent / "assets" / "backgrounds"
PICTURES = sorted(p.stem for p in BACKGROUND_DIR.glob("*.png"))
PICTURE_COLORS = 24  # palette of a pixelated picture: enough for a sky gradient, few enough to look pixel-art


def backdrop(name, size, colors=PICTURE_COLORS):
    """The picture cropped to the scene's aspect ratio (keeping the bottom: that's where the ground
    is), shrunk with AREA filtering to `size` = (width, height) art pixels, reduced to `colors`."""
    img = np.asarray(Image.open(BACKGROUND_DIR / f"{name}.png").convert("RGB"))
    h, w = img.shape[:2]
    W, H = size
    if w / h > W / H:   # picture too wide: crop the sides
        cw = round(h * W / H)
        img = img[:, (w - cw) // 2:(w - cw) // 2 + cw]
    else:               # too tall: crop the top
        img = img[h - round(w * H / W):]
    small = Image.fromarray(cv2.resize(img, size, interpolation=cv2.INTER_AREA))
    return small.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")


def finish(scene, background):
    """scene: RGBA PIL image. background: None (keep transparent), an RGB tuple, or a picture name."""
    if background is None:
        return scene
    if isinstance(background, str):
        canvas = backdrop(background, scene.size).convert("RGBA")
    else:
        canvas = Image.new("RGBA", scene.size, (*background, 255))
    canvas.alpha_composite(scene)
    return canvas.convert("RGB")
