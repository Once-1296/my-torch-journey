import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class FlowerDiscriminator(nn.Module):
    """Projection discriminator with spectral norm (week_4/module_4).
    score = realness(h) + < class_embedding(label), h >, where h = features of the image alone."""
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            spectral_norm(nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1)),     # 64 -> 32
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)),   # 32 -> 16
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)),  # 16 -> 8
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1)),  # 8 -> 4
            nn.LeakyReLU(0.2),
        )
        self.realness = spectral_norm(nn.Linear(512, 1))
        self.class_embedding = spectral_norm(nn.Embedding(num_classes, 512))

    def forward(self, x, labels):
        h = self.features(x).sum(dim=[2, 3])
        return self.realness(h).view(-1) + (self.class_embedding(labels) * h).sum(dim=1)


if __name__ == "__main__":
    disc = FlowerDiscriminator()
    print("Discriminator output:", disc(torch.randn(2, 3, 64, 64), torch.tensor([0, 3])).shape)
    print(f"{sum(p.numel() for p in disc.parameters()):,} parameters")
