"""Pick the best of N generated flowers, judged by a ResNet18 flower classifier (train_judge.py).

Generate N candidates, score each by the classifier's confidence that it shows the requested
class, keep the highest. Tested against using the GAN's own discriminator as the judge: D
ranked textured yellow blobs as its most "real" daisies. The judge is trained on the same 64px
cut-outs the GAN learns from; the week_3 classifier (full photos) called almost all of them tulips.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from config import JUDGE_PATH, CLASSES, NUM_CLASSES
from sample import sample_noise

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class FlowerJudge:
    def __init__(self, device, model=None):
        """model=None: load the trained judge (or disable best-of-N if there isn't one).
        train_judge.py passes in the model it's training, to share the preprocessing below."""
        self.device = device
        self.model = model
        if model is None and JUDGE_PATH.exists():
            model = resnet18()
            model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
            model.load_state_dict(torch.load(JUDGE_PATH, map_location=device))
            self.model = model.to(device).eval()
        elif model is None:
            print(f"No judge at {JUDGE_PATH} (run train_judge.py), best-of-N disabled")

    def features(self, images):
        """images in [-1, 1], [N, 3, 64, 64] -> 512-dim features before the last layer.
        64px is upscaled to the 224px ResNet expects, then ImageNet-normalized."""
        x = F.interpolate((images + 1) / 2, size=224, mode="bilinear", align_corners=False)
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        return m.avgpool(m.layer4(m.layer3(m.layer2(m.layer1(x))))).flatten(1)

    def logits(self, images):
        return self.model.fc(self.features(images))

    @torch.no_grad()
    def features_and_probs(self, images):
        feats = self.features(images)
        return feats, F.softmax(self.model.fc(feats), dim=1)

    @torch.no_grad()
    def scores(self, images, label):
        """images: generator output in [-1, 1], [N, 3, 64, 64] -> confidence for `label`, [N]"""
        return self.features_and_probs(images)[1][:, label]


@torch.no_grad()
def generate_best(gen, judge, class_name, seed, device, best_of=1, truncation=None):
    """Returns (image tensor [3, 64, 64] in [-1, 1], score or None)."""
    label = CLASSES.index(class_name)
    n = best_of if judge.model is not None else 1
    images = gen(sample_noise(n, seed, device, truncation), torch.full((n,), label, device=device))
    if n == 1:
        return images[0], None
    scores = judge.scores(images, label)
    best = scores.argmax()
    return images[best], scores[best].item()
