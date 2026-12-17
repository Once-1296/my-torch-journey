"""One interface for both generators, so evaluate.py and the app don't care which one they get.

    gen = load_generator_any(path, device)       # GAN or diffusion checkpoint (full or EMA snapshot)
    images = gen.generate(labels, seed, quality) # [N, 3, 64, 64] in [-1, 1], noise drawn for all N at once

`quality` is each model's own quality <-> variety knob:
    GAN:       truncation (None = off, lower = safer and less varied)
    diffusion: classifier-free guidance scale (1 = plain conditional, higher = more typical, less varied)
"""
import torch

from config import NOISE_DIM, NUM_CLASSES, IMAGE_SIZE
from diffusion import Diffusion
from models.generator import FlowerGenerator
from models.unet import FlowerUNet
from sample import sample_noise


def noise_for(seed, shape, device):
    """Same seed -> same noise -> same flower (DDIM is deterministic, like the GAN)."""
    return torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed)).to(device)


class GANFlowers:
    kind = "gan"
    default_quality = None

    def __init__(self, ckpt, device):
        self.device = device
        self.model = FlowerGenerator(NOISE_DIM, NUM_CLASSES).to(device)
        self.model.load_state_dict(ckpt["ema"])
        self.model.eval()

    @torch.no_grad()
    def generate(self, labels, seed, quality=None, chunk=250):
        z = sample_noise(len(labels), seed, self.device, truncation=quality)  # same seeds as before
        return torch.cat([self.model(zc, lc) for zc, lc in zip(z.split(chunk), labels.split(chunk))]).clamp(-1, 1)


class DiffusionFlowers:
    kind = "diffusion"
    default_quality = 3.0

    def __init__(self, ckpt, device, steps=50):
        self.device = device
        self.steps = steps
        self.model = FlowerUNet(NUM_CLASSES).to(device)
        self.model.load_state_dict(ckpt["ema"])
        self.model.eval()
        self.diffusion = Diffusion(device)

    @torch.no_grad()
    def generate(self, labels, seed, quality=None, chunk=125):
        noise = noise_for(seed, (len(labels), 3, IMAGE_SIZE, IMAGE_SIZE), self.device)
        guidance = self.default_quality if quality is None else quality
        return torch.cat([self.diffusion.sample(self.model, lc, nc, guidance, self.steps)
                          for nc, lc in zip(noise.split(chunk), labels.split(chunk))]).clamp(-1, 1)


def load_generator_any(path, device):
    ckpt = torch.load(path, map_location=device)
    cls = DiffusionFlowers if ckpt.get("kind") == "diffusion" else GANFlowers
    gen = cls(ckpt, device)
    gen.step = ckpt["step"]
    return gen
