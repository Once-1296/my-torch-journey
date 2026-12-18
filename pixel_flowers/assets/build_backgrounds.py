"""Download the CC0 background art (see CREDITS.md) and flatten it into one PNG per scene.

    python assets/build_backgrounds.py      # from inside pixel_flowers/, writes assets/backgrounds/*.png

Only needed to rebuild the PNGs: they're committed. The parallax packs come as layers; the
Frogatto layers mark transparency with an olive color key instead of an alpha channel.
"""
import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent / "backgrounds"
FILES = "https://opengameart.org/sites/default/files/"
FROGATTO_KEY = (111, 109, 81)


def fetch(name):
    return urlopen(Request(FILES + name, headers={"User-Agent": "Mozilla/5.0"})).read()


def keyed(img):
    """Frogatto layer: the key color becomes transparent."""
    rgba = np.array(img.convert("RGBA"))
    rgba[(rgba[..., :3] == FROGATTO_KEY).all(axis=2)] = 0
    return Image.fromarray(rgba)


def stack(layers, size, sky):
    """Bottom-aligned layers, back to front, over a plain sky."""
    canvas = Image.new("RGBA", size, sky)
    for layer in layers:
        canvas.alpha_composite(layer, (0, size[1] - layer.height))
    return canvas.convert("RGB")


def main():
    OUT.mkdir(exist_ok=True)

    frog = zipfile.ZipFile(io.BytesIO(fetch("parallax-layers.zip")))
    f = lambda name: keyed(Image.open(frog.open(f"{name}.png")))
    forest = [f(f"forestbg-layer{i}") for i in (10, 9, 8, 7, 6, 4, 3, 2, 1)]  # 5 (giant trees) hides the sky
    stack(forest, (297, 249), (150, 186, 170)).save(OUT / "forest.png")
    town = [f(f"townbg-{i}") for i in (1, 3, 2, 4)]
    stack(town, (400, 192), (156, 200, 226)).save(OUT / "village.png")

    mnt = zipfile.ZipFile(io.BytesIO(fetch("background_clouds_and_mountains_parallax.zip")))
    m = lambda name: Image.open(mnt.open(f"Background_Clouds_And_Mountains_Parallax_/Layers/{name}.png")).convert("RGBA")
    stack([m("Background01"), m("Clouds04"), m("BackgroundMountain_01")], (270, 170), (0, 0, 0)).save(OUT / "mountains.png")
    stack([m("Background02"), m("Cloud03"), m("BackgroundMuntain02")], (270, 170), (0, 0, 0)).save(OUT / "mountains_sunset.png")

    # Painted images: stored at 400 px wide, the app pixelates them to the scene size anyway
    for name, out in [("Menu_3.png", "beach.png"), ("background_3.jpg", "meadow.png")]:
        img = Image.open(io.BytesIO(fetch(name))).convert("RGB")
        img.resize((400, round(400 * img.height / img.width)), Image.Resampling.LANCZOS).save(OUT / out)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
