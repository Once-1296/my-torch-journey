"""Poke at the latent space of a trained autoencoder.

1. Interpolation: encode two images, walk in a straight line between their codes, decode
   each step. A smooth morph means nearby codes = similar images.
2. Random codes: decode pure noise. This is what a GAN generator has to do, and a plain
   autoencoder is bad at it. Why is the README's question 4.
"""
import torch
from torchvision.utils import save_image

from constants import MODULE_DIR, OUTPUT_DIR, DATASET, LATENT_DIM
from mnist_data import load, to_image
from model import AutoEncoder

MODE = "upsample"
STEPS = 10


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoEncoder(LATENT_DIM, MODE).to(device)
    model.load_state_dict(torch.load(MODULE_DIR / f"ae_{MODE}.pth", map_location=device))
    model.eval()

    x_test, y_test = load(DATASET, train=False, device=device)

    # 1. Interpolate between pairs of different classes
    rows = []
    for a, b in [(0, 1), (2, 3), (4, 5), (6, 7)]:
        img_a = x_test[(y_test == a).nonzero()[0]]
        img_b = x_test[(y_test == b).nonzero()[0]]
        z_a, z_b = model.encoder(img_a), model.encoder(img_b)
        for t in torch.linspace(0, 1, STEPS):
            rows.append(model.decoder((1 - t) * z_a + t * z_b))
    save_image(to_image(torch.cat(rows)), OUTPUT_DIR / "interpolation.png", nrow=STEPS)

    # 2. Decode random noise, at the same scale as real codes
    real_codes = model.encoder(x_test[:1000])
    print(f"real codes: mean {real_codes.mean():.2f}, std {real_codes.std():.2f}")
    z = torch.randn(64, LATENT_DIM, device=device) * real_codes.std() + real_codes.mean()
    save_image(to_image(model.decoder(z)), OUTPUT_DIR / "random_codes.png", nrow=8)
    print(f"Saved interpolation.png and random_codes.png to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
