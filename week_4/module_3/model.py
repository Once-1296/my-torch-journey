import torch
import torch.nn as nn


# 1. Conditional generator: (noise, label) -> image of THAT class
# The label goes through an Embedding (a learned vector per class) and is glued onto the noise.
class ConditionalGenerator(nn.Module):
    def __init__(self, noise_dim=100, num_classes=10, embed_dim=50):
        super().__init__()
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(noise_dim + embed_dim, 256, kernel_size=4, stride=1, padding=0, bias=False),  # 1 -> 4
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),  # 4 -> 8
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),   # 8 -> 16
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),                 # 16 -> 32
            nn.Tanh(),
        )

    def forward(self, z, labels):
        x = torch.cat([z, self.label_embedding(labels)], dim=1)  # [B, noise_dim + embed_dim]
        return self.net(x.view(x.size(0), -1, 1, 1))


# 2. Conditional discriminator: (image, label) -> "is this a REAL image OF THIS CLASS?"
# The label becomes a 32x32 learned "image" stacked as a 2nd input channel.
# (The same idea as pixel_flowers v2. Module 4 shows a better way: the projection discriminator.)
class ConditionalDiscriminator(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.label_embedding = nn.Embedding(num_classes, 32 * 32)
        self.net = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1),                # 32 -> 16
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),  # 16 -> 8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False), # 8 -> 4
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 1, kernel_size=4, stride=1, padding=0),               # 4 -> 1
        )

    def forward(self, x, labels):
        label_map = self.label_embedding(labels).view(-1, 1, 32, 32)
        return self.net(torch.cat([x, label_map], dim=1)).view(-1)


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
