import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


# 1. Generator: module_3's, but growing with Upsample + Conv (module_1) instead of ConvTranspose
def up_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class Generator(nn.Module):
    def __init__(self, noise_dim=100, num_classes=10, embed_dim=50, channels=1):
        super().__init__()
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(noise_dim + embed_dim, 256 * 4 * 4, bias=False),
            nn.BatchNorm1d(256 * 4 * 4),
            nn.ReLU(),
        )
        self.net = nn.Sequential(
            up_block(256, 128),  # 4 -> 8
            up_block(128, 64),   # 8 -> 16
            up_block(64, 32),    # 16 -> 32
            nn.Conv2d(32, channels, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z, labels):
        x = self.fc(torch.cat([z, self.label_embedding(labels)], dim=1))
        return self.net(x.view(-1, 256, 4, 4))


# 2. Projection discriminator (Miyato & Koyama 2018)
# Instead of stacking the label onto the image as a channel (module_3), D first extracts
# features h from the image alone, then scores:
#     realness(h) + < embedding(label), h >
# The dot product asks "do these image features match this class?" directly. It works better
# and is what BigGAN-style models use.
#
# Spectral norm on every layer limits how sharply D's output can change when its input changes
# (Lipschitz constraint). D can't become a jumpy, overconfident function, so G's gradients stay
# smooth. It replaces BatchNorm in D: no BN, because BN makes each image's output depend on
# the rest of the batch (week 3 module 4!).
class ProjectionDiscriminator(nn.Module):
    def __init__(self, num_classes=10, channels=1, use_spectral_norm=True):
        super().__init__()
        sn = spectral_norm if use_spectral_norm else (lambda layer: layer)
        self.features = nn.Sequential(
            sn(nn.Conv2d(channels, 64, kernel_size=4, stride=2, padding=1)),  # 32 -> 16
            nn.LeakyReLU(0.2),
            sn(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)),       # 16 -> 8
            nn.LeakyReLU(0.2),
            sn(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)),      # 8 -> 4
            nn.LeakyReLU(0.2),
        )
        self.realness = sn(nn.Linear(256, 1))
        self.class_embedding = sn(nn.Embedding(num_classes, 256))

    def forward(self, x, labels):
        h = self.features(x).sum(dim=[2, 3])  # global sum pooling -> [B, 256]
        return self.realness(h).view(-1) + (self.class_embedding(labels) * h).sum(dim=1)
