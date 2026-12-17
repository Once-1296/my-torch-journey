"""Class-conditional U-Net for flower diffusion: (noisy 64x64 RGB image, step t, class) -> predicted noise.

week_5's U-Net scaled up: four resolutions (64 -> 32 -> 16 -> 8), a ResBlock per level, and a
self-attention layer at 16x16 so distant parts of the flower (opposite petals) can agree on a shape.
The class embedding is added to the time embedding, so every block knows the class (the GAN only
sees it once, at the input). Label index NUM_CLASSES = "no label", for classifier-free guidance.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    angles = t.float()[:, None] * freqs[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.emb = nn.Linear(emb_dim, out_channels)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)  # 2.7k images: some regularization helps against memorizing
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Every position looks at every other position (16x16 = 256 of them)."""
    def __init__(self, channels, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x, emb=None):
        b, c, h, w = x.shape
        seq = self.norm(x).flatten(2).transpose(1, 2)  # [B, H*W, C]
        out, _ = self.attn(seq, seq, seq, need_weights=False)
        return x + out.transpose(1, 2).view(b, c, h, w)


class FlowerUNet(nn.Module):
    # Channels per level: 32 at 64x64, 128 at 32x32 and 16x16, 256 at 8x8. Full resolution is where the
    # compute goes, so it stays thin. Benchmarked on the RTX 4050 (bf16, batch 64): 0.2 s/step, 2.6 GB.
    # (64 channels and 2 blocks at every level: 0.44 s/step, 5.3 GB, 5 h for 40k steps.)
    def __init__(self, num_classes=5, channels=3, base=32, mults=(1, 4, 4, 8), attn_res=(16,), image_size=64,
                 blocks_per_level=1):
        super().__init__()
        self.null_label = num_classes
        self.base = base
        emb_dim = base * 4
        self.time_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.label_embedding = nn.Embedding(num_classes + 1, emb_dim)
        self.inp = nn.Conv2d(channels, base, kernel_size=3, padding=1)

        # Down path: remember every output for the skip connections
        self.down = nn.ModuleList()
        skip_channels = [base]
        ch, res = base, image_size
        for level, mult in enumerate(mults):
            for _ in range(blocks_per_level):
                self.down.append(ResBlock(ch, base * mult, emb_dim))
                ch = base * mult
                if res in attn_res:
                    self.down.append(SelfAttention(ch))
                skip_channels.append(ch)
            if level < len(mults) - 1:
                self.down.append(nn.Conv2d(ch, ch, kernel_size=4, stride=2, padding=1))
                res //= 2
                skip_channels.append(ch)

        self.mid = nn.ModuleList([ResBlock(ch, ch, emb_dim), SelfAttention(ch), ResBlock(ch, ch, emb_dim)])

        # Up path: one more block per level than down, each takes a skip
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(mults))):
            for _ in range(blocks_per_level + 1):
                self.up.append(ResBlock(ch + skip_channels.pop(), base * mult, emb_dim))
                ch = base * mult
                if res in attn_res:
                    self.up.append(SelfAttention(ch))
            if level > 0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                             nn.Conv2d(ch, ch, kernel_size=3, padding=1)))
                res *= 2

        self.out = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(), nn.Conv2d(ch, channels, kernel_size=3, padding=1))

    def forward(self, x, t, labels):
        emb = self.time_mlp(time_embedding(t, self.base)) + self.label_embedding(labels)
        h = self.inp(x)
        skips = [h]
        for layer in self.down:
            h = layer(h, emb) if isinstance(layer, (ResBlock, SelfAttention)) else layer(h)
            if not isinstance(layer, SelfAttention):
                skips.append(h)
            else:
                skips[-1] = h  # attention refines the block output it follows
        for layer in self.mid:
            h = layer(h, emb)
        for layer in self.up:
            if isinstance(layer, ResBlock):
                h = layer(torch.cat([h, skips.pop()], dim=1), emb)
            elif isinstance(layer, SelfAttention):
                h = layer(h)
            else:
                h = layer(h)
        return self.out(h)


if __name__ == "__main__":
    net = FlowerUNet()
    out = net(torch.randn(2, 3, 64, 64), torch.tensor([0, 999]), torch.tensor([1, 5]))
    print("output:", out.shape)
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters")
