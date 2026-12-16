import torch.nn as nn


# 1. Same block as module_2, with optional BatchNorm
# BatchNorm re-centers each channel to mean 0 / std 1 over the batch, then lets the
# network learn its own scale and shift. Training gets faster and less sensitive to the lr.
# The conv's bias is redundant when BatchNorm follows (BN subtracts the mean anyway).
def conv_block(in_channels, out_channels, batchnorm):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not batchnorm)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_channels))
    layers += [nn.ReLU(), nn.MaxPool2d(kernel_size=2)]
    return nn.Sequential(*layers)


# 2. module_2's FlowerCNN with switches, so the experiments differ in ONE thing at a time
class ConfigurableCNN(nn.Module):
    def __init__(self, num_classes=5, batchnorm=False, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, batchnorm),     # 96 -> 48
            conv_block(32, 64, batchnorm),    # 48 -> 24
            conv_block(64, 128, batchnorm),   # 24 -> 12
            conv_block(128, 256, batchnorm),  # 12 -> 6
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        # Dropout randomly zeroes this fraction of values during training, so the
        # classifier can't lean on a few features. Disabled automatically in eval().
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))
