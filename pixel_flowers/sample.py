"""Generate flowers from the trained (EMA) generator.

    python sample.py                 # 8 of every class, smooth + pixelated sheets
    python sample.py rose --n 16     # one class
"""
import argparse

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from config import CHECKPOINT_PATH, SAMPLES_DIR, CLASSES, NUM_CLASSES, NOISE_DIM
from models.generator import FlowerGenerator
from pixelate import pixelate


def load_generator(device):
    gen = FlowerGenerator(NOISE_DIM, NUM_CLASSES).to(device)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    gen.load_state_dict(ckpt["ema"])  # the EMA weights give the best samples
    return gen.eval(), ckpt["step"]


@torch.no_grad()
def generate(gen, class_name, n, seed, device):
    """Returns n PIL images of the given class."""
    z = torch.randn(n, NOISE_DIM, device=device, generator=torch.Generator(device=device).manual_seed(seed))
    labels = torch.full((n,), CLASSES.index(class_name), device=device)
    return [to_pil_image((img + 1) / 2) for img in gen(z, labels).clamp(-1, 1)]


def sheet(rows, cell):
    out = Image.new("RGB", (cell * len(rows[0]), cell * len(rows)))
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            out.paste(img.convert("RGB").resize((cell, cell), Image.Resampling.NEAREST), (c * cell, r * cell))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("classes", nargs="*", default=CLASSES)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid", type=int, default=32, help="pixel-art resolution")
    parser.add_argument("--colors", type=int, default=12)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen, step = load_generator(device)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    smooth = [generate(gen, c, args.n, args.seed, device) for c in args.classes]
    pixel = [[pixelate(img, args.grid, args.colors) for img in row] for row in smooth]
    sheet(smooth, 128).save(SAMPLES_DIR / f"smooth_step{step}.png")
    sheet(pixel, 128).save(SAMPLES_DIR / f"pixel_step{step}.png")
    print(f"Saved smooth_step{step}.png and pixel_step{step}.png to {SAMPLES_DIR} (rows: {', '.join(args.classes)})")


if __name__ == "__main__":
    main()
