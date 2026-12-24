"""Generate flowers from the trained (EMA) generator.

    python sample.py                 # 8 of every class, smooth + pixelated sheets
    python sample.py rose --n 16     # one class
"""
import argparse

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from config import CHECKPOINT_PATH, SAMPLES_DIR, CLASSES, NUM_CLASSES, NOISE_DIM, V4_CHECKPOINT
from models.gan128 import Generator128
from models.generator import FlowerGenerator
from pixelate import pixelate


def default_checkpoint():
    """v4 once it's trained, else v3."""
    return V4_CHECKPOINT if V4_CHECKPOINT.exists() else CHECKPOINT_PATH


def build_generator(arch):
    return {"v3": FlowerGenerator, "v4": Generator128}[arch](NOISE_DIM, NUM_CLASSES)


def load_generator(device, path=None):
    """Works with the full training checkpoint and with train.py's EMA-only snapshots, v3 or v4."""
    ckpt = torch.load(path or default_checkpoint(), map_location=device)
    gen = build_generator(ckpt.get("arch", "v3")).to(device)  # v3 checkpoints predate the "arch" key
    gen.load_state_dict(ckpt["ema"])  # the EMA weights give the best samples
    return gen.eval(), ckpt["step"]


def sample_noise(n, seed, device, truncation=None):
    """Standard normal noise. With `truncation` t, every value outside [-t, t] is redrawn
    (BigGAN's truncation trick): the generator only sees "typical" noise, where it was
    trained the most -> fewer broken samples, less variety. None = no truncation."""
    rng = torch.Generator(device=device).manual_seed(seed)
    z = torch.empty(n, NOISE_DIM, device=device)
    if truncation is None:
        return z.normal_(generator=rng)
    return torch.nn.init.trunc_normal_(z, a=-truncation, b=truncation, generator=rng)


@torch.no_grad()
def generate(gen, class_name, n, seed, device, truncation=None):
    """Returns n PIL images of the given class."""
    z = sample_noise(n, seed, device, truncation)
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
    parser.add_argument("--truncation", type=float, default=None, help="e.g. 0.7, lower = safer, less varied")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen, step = load_generator(device)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    smooth = [generate(gen, c, args.n, args.seed, device, args.truncation) for c in args.classes]
    pixel = [[pixelate(img, args.grid, args.colors) for img in row] for row in smooth]
    tag = f"step{step}" + (f"_trunc{args.truncation}" if args.truncation else "")
    sheet(smooth, 128).save(SAMPLES_DIR / f"smooth_{tag}.png")
    sheet(pixel, 128).save(SAMPLES_DIR / f"pixel_{tag}.png")
    print(f"Saved smooth_{tag}.png and pixel_{tag}.png to {SAMPLES_DIR} (rows: {', '.join(args.classes)})")


if __name__ == "__main__":
    main()
