"""A small U-Net: noisy image + step t -> predicted noise, same shape as the image.

(Named unet.py, not model.py, so module_2 can import it next to its own model.py.)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Step t -> vector. Sines and cosines at many frequencies (the Transformer's position
# encoding), so nearby t get similar vectors but t=10 and t=900 are easy to tell apart.
def time_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    angles = t.float()[:, None] * freqs[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


# 2. Residual block that also gets told the noise level.
# GroupNorm instead of BatchNorm: each image is normalized on its own, so a sample doesn't
# depend on what else is in the batch (week_3/module_4 Q4), and sampling 1 image works.
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.emb = nn.Linear(emb_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(emb)[:, :, None, None]  # same "how noisy is this" shift for every pixel
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


# 3. U-Net: go down to 8x8 for the big picture, come back up to 32x32, and at each size
# concatenate the features from the way down (skip connections) so fine detail isn't lost.
class UNet(nn.Module):
    def __init__(self, channels=1, base=64, emb_dim=256):
        super().__init__()
        c1, c2 = base, base * 2
        self.base = base
        self.time_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))

        self.inp = nn.Conv2d(channels, c1, kernel_size=3, padding=1)
        self.down1 = ResBlock(c1, c1, emb_dim)                                   # 32x32
        self.pool1 = nn.Conv2d(c1, c1, kernel_size=4, stride=2, padding=1)       # 32 -> 16
        self.down2 = ResBlock(c1, c2, emb_dim)                                   # 16x16
        self.pool2 = nn.Conv2d(c2, c2, kernel_size=4, stride=2, padding=1)       # 16 -> 8
        self.mid1 = ResBlock(c2, c2, emb_dim)                                    # 8x8
        self.mid2 = ResBlock(c2, c2, emb_dim)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")                    # week_4/module_1
        self.dec2 = ResBlock(c2 + c2, c2, emb_dim)                               # 16x16, + skip from down2
        self.dec1 = ResBlock(c2 + c1, c1, emb_dim)                               # 32x32, + skip from down1
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, channels, kernel_size=3, padding=1))

    def embed(self, t):
        return self.time_mlp(time_embedding(t, self.base))

    def body(self, x, emb):
        s1 = self.down1(self.inp(x), emb)
        s2 = self.down2(self.pool1(s1), emb)
        h = self.mid2(self.mid1(self.pool2(s2), emb), emb)
        h = self.dec2(torch.cat([self.up(h), s2], dim=1), emb)
        h = self.dec1(torch.cat([self.up(h), s1], dim=1), emb)
        return self.out(h)

    def forward(self, x, t):
        return self.body(x, self.embed(t))


if __name__ == "__main__":
    net = UNet()
    print("output:", net(torch.randn(2, 1, 32, 32), torch.tensor([0, 999])).shape)
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters")
