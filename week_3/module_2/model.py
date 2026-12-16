import torch.nn as nn


# 1. A building block we repeat: conv -> relu -> halve the size
def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    )


# 2. Small CNN for 96x96 RGB flowers, trained from scratch
class FlowerCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 96 -> 48
            conv_block(32, 64),    # 48 -> 24
            conv_block(64, 128),   # 24 -> 12
            conv_block(128, 256),  # 12 -> 6
        )
        # Instead of flattening 256*6*6 numbers, average each channel down to 1 number.
        # Fewer parameters, and the model works for any input size.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))
