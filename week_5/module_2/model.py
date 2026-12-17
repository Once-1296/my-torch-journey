import torch.nn as nn

from unet import UNet  # week_5/module_1


# Conditional U-Net: module_1's network, plus a label embedding ADDED to the time embedding,
# so every ResBlock hears "noise level t, class c". (Compare week_4: the GAN generator only saw
# the label once, concatenated to the noise at the input.)
# One extra label, index num_classes, means "no label". Training hides the real label
# P_UNCOND of the time, so the same network also learns to generate without one.
# Classifier-free guidance needs both.
class ConditionalUNet(UNet):
    def __init__(self, num_classes=10, channels=1, base=64, emb_dim=256):
        super().__init__(channels, base, emb_dim)
        self.null_label = num_classes
        self.label_embedding = nn.Embedding(num_classes + 1, emb_dim)

    def forward(self, x, t, labels):
        return self.body(x, self.embed(t) + self.label_embedding(labels))
