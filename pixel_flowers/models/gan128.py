"""v4 GAN at 128x128: the v3 pair (generator.py / discriminator.py) one stage deeper, plus self-attention.

What changed from v3, and why:
- 128px output: a rose spiral is a few pixels at 64px; pixelate.py shrinks it later anyway, but it needs
  the detail to choose which edges to keep.
- Self-attention at 32x32 in G and D (SAGAN): a conv only sees its 3x3 neighbourhood, attention lets a
  petal on the left "see" the one on the right, which is what radial symmetry and spirals need.
  gamma starts at 0, so at first the networks are exactly the v3 recipe, which is known to train here.

Tried first and dropped: a BigGAN-style G (residual blocks, conditional BatchNorm fed by noise + label).
In three 600-3000 step pilots it collapsed every time: D(real) = D(fake) to 3 decimals, D loss stuck at
exactly 2.0, and G drew one blob per class whatever the noise, with a residual D or a plain one, fp32 or bf16.
The same D alone separated real from fake within 100 steps, and this plain G with the same D kept a healthy
D gap (+0.2 to +0.3, like v3), so the problem was that G.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as SN

from models.generator import up_block


class SelfAttention(nn.Module):
    """SAGAN attention over all positions, keys/values at half resolution (4x cheaper).
    gamma starts at 0: an identity at first, the network learns how much global context to mix in."""
    def __init__(self, channels, sn=False):
        super().__init__()
        wrap = SN if sn else (lambda m: m)
        self.query = wrap(nn.Conv2d(channels, channels // 8, 1, bias=False))
        self.key = wrap(nn.Conv2d(channels, channels // 8, 1, bias=False))
        self.value = wrap(nn.Conv2d(channels, channels // 2, 1, bias=False))
        self.out = wrap(nn.Conv2d(channels // 2, channels, 1, bias=False))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.query(x).flatten(2)                     # [b, c/8, hw]
        k = F.max_pool2d(self.key(x), 2).flatten(2)      # [b, c/8, hw/4]
        v = F.max_pool2d(self.value(x), 2).flatten(2)    # [b, c/2, hw/4]
        attn = torch.softmax(q.transpose(1, 2) @ k, dim=-1)  # [b, hw, hw/4]
        y = (v @ attn.transpose(1, 2)).view(b, c // 2, h, w)
        return x + self.gamma * self.out(y)


class Generator128(nn.Module):
    """(noise, class) -> 128x128 RGB flower head on black, values in [-1, 1]."""
    def __init__(self, noise_dim=128, num_classes=5, embed_dim=64):
        super().__init__()
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(noise_dim + embed_dim, 512 * 4 * 4, bias=False),
            nn.BatchNorm1d(512 * 4 * 4),
            nn.ReLU(),
        )
        self.net = nn.Sequential(
            up_block(512, 512),   # 4 -> 8
            up_block(512, 256),   # 8 -> 16
            up_block(256, 128),   # 16 -> 32
            SelfAttention(128),
            up_block(128, 64),    # 32 -> 64
            up_block(64, 32),     # 64 -> 128
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z, labels):
        x = self.fc(torch.cat([z, self.label_embedding(labels)], dim=1))
        return self.net(x.view(-1, 512, 4, 4))


class Discriminator128(nn.Module):
    """Projection discriminator with spectral norm (as v3, one more stride-2 layer):
    score = realness(h) + <class_embedding(label), h>."""
    def __init__(self, num_classes=5):
        super().__init__()
        conv = lambda a, b: [SN(nn.Conv2d(a, b, kernel_size=4, stride=2, padding=1)), nn.LeakyReLU(0.2)]
        self.features = nn.Sequential(
            *conv(3, 64),       # 128 -> 64
            *conv(64, 128),     # 64 -> 32
            SelfAttention(128, sn=True),
            *conv(128, 256),    # 32 -> 16
            *conv(256, 512),    # 16 -> 8
            *conv(512, 512),    # 8 -> 4
        )
        self.realness = SN(nn.Linear(512, 1))
        self.class_embedding = SN(nn.Embedding(num_classes, 512))

    def forward(self, x, labels):
        h = self.features(x).sum(dim=[2, 3])
        return self.realness(h).view(-1) + (self.class_embedding(labels) * h).sum(dim=1)


if __name__ == "__main__":
    g, d = Generator128(), Discriminator128()
    img = g(torch.randn(2, 128), torch.tensor([0, 3]))
    print("G:", tuple(img.shape), f"{sum(p.numel() for p in g.parameters()):,} params")
    print("D:", tuple(d(img, torch.tensor([0, 3])).shape), f"{sum(p.numel() for p in d.parameters()):,} params")
