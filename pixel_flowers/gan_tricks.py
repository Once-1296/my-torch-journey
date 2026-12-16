"""The tricks that make GANs train on small datasets. Each one is small, read them all.

Copied from week_4/module_4/gan_tricks.py (learn it there).
"""
import copy

import torch
import torch.nn.functional as F


# 1. Hinge loss
# D: push real logits above +1 and fake logits below -1, then STOP caring (relu = 0 past the margin).
# BCE keeps pushing confident outputs further forever, so D gets overconfident and its
# gradients to G get spiky. Hinge only works on the examples it still gets wrong.
def hinge_d_loss(real_logits, fake_logits):
    return F.relu(1 - real_logits).mean() + F.relu(1 + fake_logits).mean()


def hinge_g_loss(fake_logits):
    return -fake_logits.mean()


# 2. DiffAugment (Zhao et al. 2020, "Differentiable Augmentation for Data-Efficient GAN Training")
# With little data, D memorizes the real images -> it can tell real from fake perfectly ->
# G gets useless gradients. Augmenting only the REAL images would teach G to generate
# augmented-looking images. The trick: augment real AND fake, every time D sees them,
# with ops written in plain tensor math so gradients flow back through them into G.
def diff_augment(x, policy=("color", "translation", "cutout")):
    if "color" in policy:
        x = _brightness(x)
        if x.size(1) == 3:  # saturation needs color channels
            x = _saturation(x)
        x = _contrast(x)
    if "translation" in policy:
        x = _translation(x)
    if "cutout" in policy:
        x = _cutout(x)
    return x


def _rand(x):
    return torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)


def _brightness(x):
    return x + (_rand(x) - 0.5)


def _saturation(x):
    mean = x.mean(dim=1, keepdim=True)
    return (x - mean) * (_rand(x) * 2) + mean


def _contrast(x):
    mean = x.mean(dim=[1, 2, 3], keepdim=True)
    return (x - mean) * (_rand(x) + 0.5) + mean


def _translation(x, ratio=0.125):
    """Shift each image by up to ratio * size pixels, filling the gap with zeros. Vectorized:
    build a shifted index grid for the whole batch and gather, no Python loop."""
    b, _, h, w = x.shape
    sx, sy = int(h * ratio + 0.5), int(w * ratio + 0.5)
    tx = torch.randint(-sx, sx + 1, size=[b, 1, 1], device=x.device)
    ty = torch.randint(-sy, sy + 1, size=[b, 1, 1], device=x.device)
    gb, gx, gy = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(h, device=x.device),
                                torch.arange(w, device=x.device), indexing="ij")
    gx = torch.clamp(gx + tx + 1, 0, h + 1)
    gy = torch.clamp(gy + ty + 1, 0, w + 1)
    x_pad = F.pad(x, [1, 1, 1, 1])
    return x_pad.permute(0, 2, 3, 1).contiguous()[gb, gx, gy].permute(0, 3, 1, 2)


def _cutout(x, ratio=0.5):
    """Zero out one random square (half the image size) per image."""
    b, _, h, w = x.shape
    ch, cw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    ox = torch.randint(0, h + (1 - ch % 2), size=[b, 1, 1], device=x.device)
    oy = torch.randint(0, w + (1 - cw % 2), size=[b, 1, 1], device=x.device)
    gb, gx, gy = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(ch, device=x.device),
                                torch.arange(cw, device=x.device), indexing="ij")
    gx = torch.clamp(gx + ox - ch // 2, min=0, max=h - 1)
    gy = torch.clamp(gy + oy - cw // 2, min=0, max=w - 1)
    mask = torch.ones(b, h, w, dtype=x.dtype, device=x.device)
    mask[gb, gx, gy] = 0
    return x * mask.unsqueeze(1)


# 3. EMA generator
# G's weights jitter from step to step because it chases a moving D. Keep a slow-moving
# average of them (99.9% old + 0.1% new each step) and generate with THAT. Free quality.
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.lerp_(p, 1 - self.decay)    # ema = ema + (1 - decay) * (p - ema)
        for ema_b, b in zip(self.model.buffers(), model.buffers()):
            ema_b.copy_(b)                    # BatchNorm running stats: just copy
