import torch
import torch.nn as nn


# Upsample + Conv instead of ConvTranspose: no checkerboard (week_4/module_1)
def up_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class FlowerGenerator(nn.Module):
    """(noise, class) -> 64x64 RGB flower on black, values in [-1, 1]"""
    def __init__(self, noise_dim=128, num_classes=5, embed_dim=64):
        super().__init__()
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(noise_dim + embed_dim, 512 * 4 * 4, bias=False),
            nn.BatchNorm1d(512 * 4 * 4),
            nn.ReLU(),
        )
        self.net = nn.Sequential(
            up_block(512, 256),  # 4 -> 8
            up_block(256, 128),  # 8 -> 16
            up_block(128, 64),   # 16 -> 32
            up_block(64, 32),    # 32 -> 64
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z, labels):
        x = self.fc(torch.cat([z, self.label_embedding(labels)], dim=1))
        return self.net(x.view(-1, 512, 4, 4))


if __name__ == "__main__":
    gen = FlowerGenerator()
    print("Generator output:", gen(torch.randn(2, 128), torch.tensor([0, 3])).shape)
    print(f"{sum(p.numel() for p in gen.parameters()):,} parameters")
