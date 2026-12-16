import torch.nn as nn


# 1. Generator: noise vector -> 32x32 image (module_1's decoder, minus the encoder)
class Generator(nn.Module):
    def __init__(self, noise_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            # Treat the noise as a 1x1 image with noise_dim channels
            nn.ConvTranspose2d(noise_dim, 256, kernel_size=4, stride=1, padding=0, bias=False),  # 1 -> 4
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

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))


# 2. Discriminator: image -> one number, "how real does this look" (a logit, NOT a probability)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),                # 32 -> 16
            nn.LeakyReLU(0.2),  # Leaky: G only learns through D's gradients, dead ReLUs would block them
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),  # 16 -> 8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False), # 8 -> 4
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 1, kernel_size=4, stride=1, padding=0),               # 4 -> 1
            # No Sigmoid here: BCEWithLogitsLoss applies it internally, in a numerically
            # stable way. Sigmoid + BCELoss (pixel_flowers v2) can saturate to log(0).
        )

    def forward(self, x):
        return self.net(x).view(-1)


# 3. DCGAN weight init: N(0, 0.02), from the paper. Helps the first epochs.
def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
