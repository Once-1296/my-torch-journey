import torch.nn as nn


# 1. Going DOWN: stride-2 convs halve the size (no MaxPool needed)
def down_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.2),
    )


# 2. Going UP: two ways to double the size
# "transpose": ConvTranspose2d, a learned upsampling. kernel 4 / stride 2 means some output
#              pixels receive contributions from more kernel positions than their neighbors
#              -> uneven overlap -> the famous checkerboard artifacts.
# "upsample":  copy each pixel into a 2x2 block (nearest), then a normal 3x3 conv smooths it.
#              Every output pixel is treated the same, so no checkerboard.
def up_block(in_channels, out_channels, mode):
    if mode == "transpose":
        layers = [nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)]
    else:
        layers = [nn.Upsample(scale_factor=2, mode="nearest"),
                  nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)]
    return nn.Sequential(*layers, nn.BatchNorm2d(out_channels), nn.ReLU())


class Encoder(nn.Module):
    """Image [B, 1, 32, 32] -> latent code [B, latent_dim]"""
    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            down_block(1, 32),     # 32 -> 16
            down_block(32, 64),    # 16 -> 8
            down_block(64, 128),   # 8 -> 4
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, latent_dim),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """Latent code [B, latent_dim] -> image [B, 1, 32, 32]
    This is exactly the shape of a GAN generator: a small vector in, an image out."""
    def __init__(self, latent_dim, mode="upsample"):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 4 * 4)
        self.net = nn.Sequential(
            up_block(128, 64, mode),   # 4 -> 8
            up_block(64, 32, mode),    # 8 -> 16
            up_block(32, 16, mode),    # 16 -> 32
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Tanh(),                 # output in [-1, 1], same range as the data
        )

    def forward(self, z):
        return self.net(self.fc(z).view(-1, 128, 4, 4))


class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=32, mode="upsample"):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim, mode)

    def forward(self, x):
        return self.decoder(self.encoder(x))
