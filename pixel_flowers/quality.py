"""Pick the best of N generated flowers, judged by the week_3/module_3 ResNet18 classifier.

Generate N candidates, score each by the classifier's confidence that it shows the requested
class, keep the highest. Tested against using the GAN's own discriminator as the judge: D
ranked textured yellow blobs as its most "real" daisies, the classifier ranked actual daisies
first and the blobs last. The absolute confidences are low (the classifier was trained on
full photos, not 64px flowers on black), but the ranking is what matters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from config import REPO_ROOT, CLASSES, NUM_CLASSES
from sample import sample_noise

CLASSIFIER_FILE = REPO_ROOT / "week_3" / "module_3" / "model.pth"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class FlowerJudge:
    def __init__(self, device):
        self.device = device
        self.model = None
        if CLASSIFIER_FILE.exists():
            model = resnet18()
            model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
            model.load_state_dict(torch.load(CLASSIFIER_FILE, map_location=device))
            self.model = model.to(device).eval()
        else:
            print(f"No classifier at {CLASSIFIER_FILE} (run week_3/module_3/train_and_save.py), best-of-N disabled")

    @torch.no_grad()
    def scores(self, images, label):
        """images: generator output in [-1, 1], [N, 3, 64, 64] -> confidence for `label`, [N]"""
        x = F.interpolate((images + 1) / 2, size=224, mode="bilinear", align_corners=False)
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        return F.softmax(self.model(x), dim=1)[:, label]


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
