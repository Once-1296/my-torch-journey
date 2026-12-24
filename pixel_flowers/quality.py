"""Pick the best of N generated flowers, judged by a ResNet18 flower classifier (train_judge.py). The app uses
the same scoring through ONNX (runtime.FlowerModel.quality_scores); this torch version serves evaluate.py and export_onnx.py.

Generate N candidates and keep the one with the highest `quality_scores`:
- log-probability of the requested class (is it the right flower?), plus
- realism: mean cosine similarity of its judge features to the 5 nearest real training images of
  that class (does it look like an actual photo?). The classifier alone isn't enough: it's
  99.9% sure a yellow blob is a daisy, because a classifier only answers "which class", and its
  probabilities saturate at 1.00 so most candidates tie. Real features are cached in REAL_FEATURES.

Tested against using the GAN's own discriminator as the judge: D
ranked textured yellow blobs as its most "real" daisies. The judge is trained on the same 64px
cut-outs the GAN learns from; the week_3 classifier (full photos) called almost all of them tulips.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from config import HEADS_CSV, IMAGE_SIZE, JUDGE_PATH, NUM_CLASSES, OUTPUT_DIR

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
REAL_FEATURES = OUTPUT_DIR / "judge_real_features.pt"  # judge features of the training images
NEAREST = 5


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
        """images in [-1, 1], [N, 3, H, W] -> 512-dim features before the last layer.
        Bigger images (the 128px v4 GAN) are first shrunk to the 64px the judge was trained on,
        then 64px is upscaled to the 224px ResNet expects, then ImageNet-normalized."""
        x = (images + 1) / 2
        if x.shape[-1] != IMAGE_SIZE:
            x = F.interpolate(x, size=IMAGE_SIZE, mode="area")
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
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
    def real_features(self):
        """Unit-length judge features of every training image + their labels, computed once and cached
        (rebuilt if the judge is retrained)."""
        if getattr(self, "_real", None) is None:
            fresh = REAL_FEATURES.exists() and REAL_FEATURES.stat().st_mtime > max(
                JUDGE_PATH.stat().st_mtime, HEADS_CSV.stat().st_mtime if HEADS_CSV.exists() else 0)
            if fresh:
                cache = torch.load(REAL_FEATURES, map_location=self.device)
            else:
                from data import load_dataset  # needs the training images; only on the first run
                x, y = load_dataset(self.device)
                feats = torch.cat([self.features(chunk) for chunk in x.split(200)])
                cache = dict(feats=F.normalize(feats, dim=1).half(), labels=y)
                torch.save(cache, REAL_FEATURES)
            self._real = cache["feats"].float(), cache["labels"]
        return self._real

    @torch.no_grad()
    def quality_scores(self, images, labels):
        """images [N, 3, H, W] in [-1, 1], labels [N] -> [N], higher = better (see the module docstring)."""
        feats = self.features(images)
        logp = torch.log_softmax(self.model.fc(feats), dim=1).gather(1, labels[:, None])[:, 0]
        real, real_labels = self.real_features()
        sims = F.normalize(feats, dim=1) @ real.T                       # [N, n_real]
        sims = sims.masked_fill(real_labels[None] != labels[:, None], -1)  # same class only
        return logp + sims.topk(NEAREST, dim=1).values.mean(1)

