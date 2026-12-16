1. Slightly better, (not much noticable difference.) Ig improving the right params in Phase 1 can help in 0.5 to 1 % more accuracy in same amount of training
2. model is wayyyy worse. about 50% less in accuracy
3. No idea
4. in swapping, train accuracy drops sharply down, and val accuracy altho good in phase 1 also drops in phase 2.

---
## Review notes (appended)

**1. ✅ Plausible.** Phase 1 matters most when (a) *everything* is unfrozen and (b) the learning rate is high.
Here only `layer4` gets unfrozen and Adam adapts quickly, so the random head's early gradients do little
damage, and skipping phase 1 just means layer4 trains for 10 epochs instead of 5. A 0.5–1% difference
is within run-to-run noise. Try unfreezing *all* layers at 1e-3 from epoch 1 to see the effect clearly.

**2. ⚠️ The comparison wasn't fair.** With `pretrained=False`, `freeze_backbone` freezes layers that are
*random*. Phase 1 then trains a linear head on random features, and phase 2 trains only layer4 on top of
random frozen layers. That's why you got about 45%.
A fair "from scratch" run trains **every** layer: `fit(model, ..., torch.optim.Adam(model.parameters(), lr=1e-3), 10, ...)`.
I ran that: **66.5% val after 10 epochs**, close to module_2's small CNN. So pretraining is worth
**about 26 points** (93% vs 66%) on this dataset, and it gets there in a fraction of the epochs.

**3. How to do it.** BatchNorm has two kinds of state:
- `weight`/`bias`: *parameters*, which have gradients and are what `requires_grad=False` freezes.
- `running_mean`/`running_var`: *buffers*, which get no gradient. In `train()` mode **every forward pass
  updates them** (`new = 0.9*old + 0.1*batch_stat`), whether or not the layer is frozen.

So `freeze_backbone` freezes the weights, but the ImageNet statistics still drift toward flower statistics.
The fix is to keep frozen BN layers in eval mode. `train_one_epoch` calls `model.train()` every epoch, which
would undo a one-time `.eval()`, so use a hook that runs before each BN forward:

```python
# model.py
def keep_frozen_bn_in_eval(model):
    """BatchNorm layers whose weights are frozen also stop updating running_mean/var."""
    def hook(module, inputs):
        if not module.weight.requires_grad:   # checked every call, so unfreeze() still works
            module.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.register_forward_pre_hook(hook)

# train_and_save.py, right after build_model():
keep_frozen_bn_in_eval(model)
```

Verify it worked: print `model.layer1[0].bn1.running_mean[:3]` after training and compare with a fresh
pretrained ResNet18. With the hook they're identical to ImageNet's (`[-0.433, -0.176, 0.031]`); without it
they drift (`[-0.410, -0.188, 0.032]`).

**Does it matter here?** I tested it: 93.0% without the hook, 92.2% with it, which is the same within noise.
Batch size 32 gives stable statistics, and flowers aren't far from ImageNet photos. It matters when
batches are small (1–8, e.g. big images on low VRAM), or when the new data looks very different (X-rays,
pixel art). Remember it for later.

**4. ⚠️ The swap doesn't give an honest audit.** Two problems:
- It keeps training **the same model**. After the swap, "val" (half A) is data the model already trained
  on, so those numbers aren't validation any more. The val drop you saw in phase 2 is the model
  *forgetting* half A while it fits half B (catastrophic forgetting).
- The saved `model.pth` has now seen **every** image, so `audit.py` has nothing honest left to score (and
  its `split` column still assumes the 80/20 split).

The idea of 2-fold cross-validation: **two independent models**, each scoring only the half it never saw.

```
model_A = fresh, trained on half A  →  scores half B
model_B = fresh, trained on half B  →  scores half A
→ every image gets one score from a model that never trained on it
```

First revert `train_and_save.py` to the single run (it's the normal classifier). Then make a new
`crossval_audit.py`:

```python
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from constants import (RAW_DIR, IMG_SIZE, BATCH_SIZE, NUM_WORKERS, LOW_CONFIDENCE,
                       EPOCHS_HEAD, LR_HEAD, EPOCHS_FINETUNE, LR_FINETUNE)
from dataset import CLASSES, list_images, train_val_split, FlowerDataset, make_transform
from training import get_device, fit
from model import build_model, freeze_backbone, unfreeze, trainable_parameters
from audit import predict_all

device, loss_fn = get_device(), nn.CrossEntropyLoss()
samples = list_images(RAW_DIR)
half_a, half_b = train_val_split(samples, val_fraction=0.5)

probs = {}  # path -> softmax probabilities from the model that did NOT train on it
for train_half, score_half in [(half_a, half_b), (half_b, half_a)]:
    model = build_model().to(device)  # FRESH every fold
    train_loader = DataLoader(FlowerDataset(train_half, make_transform(IMG_SIZE, True)),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    score_loader = DataLoader(FlowerDataset(score_half, make_transform(IMG_SIZE, False)),
                              batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    freeze_backbone(model)
    fit(model, train_loader, score_loader, loss_fn,
        torch.optim.Adam(trainable_parameters(model), lr=LR_HEAD), EPOCHS_HEAD, device)
    unfreeze(model)
    fit(model, train_loader, score_loader, loss_fn,
        torch.optim.Adam(trainable_parameters(model), lr=LR_FINETUNE), EPOCHS_FINETUNE, device)
    for (path, _), p in zip(score_half, predict_all(model, score_half, device)):
        probs[path] = p
```

Then reuse `audit.py`'s CSV and contact-sheet code: build `rows` from `probs[path]` instead of one
model's predictions. A good refactor is to move that part of `audit.py` into a function
`write_report(samples, probs)` that both scripts call.

**I ran this as a check: it flags 362 images (daisy 73, dandelion 84, rose 53, sunflower 34, tulip 118),
vs 86 from the single-model audit.** That's 4× more junk caught, because now every image gets an honest
score. This is the list to review for the pixel_flowers data clean-up.
