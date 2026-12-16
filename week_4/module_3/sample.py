"""Generate from the trained conditional GAN: one class, many seeds, plus a walk through noise space.

    python sample.py            # all classes
    python sample.py Sneaker    # one class
"""
import sys

import torch
from torchvision.utils import save_image

from constants import OUTPUT_DIR, CHECKPOINT, NUM_CLASSES, NOISE_DIM, EMBED_DIM
from mnist_data import to_image, FASHION_CLASSES
from model import ConditionalGenerator


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = ConditionalGenerator(NOISE_DIM, NUM_CLASSES, EMBED_DIM).to(device)
    gen.load_state_dict(torch.load(CHECKPOINT, map_location=device)["gen"])
    gen.eval()

    names = sys.argv[1:] or FASHION_CLASSES
    for name in names:
        label = FASHION_CLASSES.index(name)
        labels = torch.full((64,), label, device=device)
        out = OUTPUT_DIR / f"sample_{name.replace(' ', '_')}.png"
        save_image(to_image(gen(torch.randn(64, NOISE_DIM, device=device), labels)), out, nrow=8)
        print(f"Saved {out}")

    # Interpolate between two noise vectors, same class per row: the style morphs, the class stays
    z_a, z_b = torch.randn(1, NOISE_DIM, device=device), torch.randn(1, NOISE_DIM, device=device)
    t = torch.linspace(0, 1, 10, device=device).view(-1, 1)
    z = ((1 - t) * z_a + t * z_b).repeat(NUM_CLASSES, 1)
    labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(10)
    save_image(to_image(gen(z, labels)), OUTPUT_DIR / "noise_walk.png", nrow=10)
    print(f"Saved {OUTPUT_DIR / 'noise_walk.png'}")


if __name__ == "__main__":
    main()
