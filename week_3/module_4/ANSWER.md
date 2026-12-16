1. it rises and falls weirdly, but it always has a sharp rise at epoch 16, after 15 epochs, dont know reason.
2. BN seems to have most of the positive effect, but all 3 do contribute somewhat, so yes they stack
3. without batch_norm it crashes and doesnt go beyond 25 % accuracy. however changing LR back to 1e-3 makes both have almost equal val accuracy but with_bn has better train accuracy.
4. didn't get
5. It kinda is similar to augment +bn, ig having too large of a dropout basically negates any positive effect it had in augment+bn+drop (droput=0.3).

---
## Review notes (appended)

**1. Good observation, and it has a cause:** it's the **seed**, not the model. `SEED=0` gives every variant the
same shuffle order each epoch, so they all hit the same unlucky sequence of batches at epoch 16
(and again at 25). In your history.json the spike at 16 shows up in `plain`, `augment`, `with_bn` and
`without_bn`, which are different models with and without augmentation. Only the data order is shared.
I reran `plain` with `SEED=1`: no spike at 16. With a constant learning rate, the weights at the end of
an epoch depend a lot on the last few batches, so single epochs are noisy.

What to take from it:
- Read the **trend** (or the average of the last 5 epochs), never a single epoch.
- The overfitting signal in `plain` is that train acc keeps climbing (75→81%) while val loss stops
  improving after about epoch 20.
- An LR schedule (e.g. `torch.optim.lr_scheduler.CosineAnnealingLR`) shrinks the steps near the end and
  smooths this out. It's a good extra experiment.
- `plain` and `without_bn` are the same config but give slightly different numbers. That's cuDNN
  non-determinism on the GPU. Even "identical" runs differ a little, which is one more reason not to trust
  small differences.

**2. ✅ Mostly right.** Last-5-epoch averages from your history (val | train-val gap):

| variant | val | gap |
|---|---|---|
| plain | 73.6 | 5.6 |
| augment | 73.8 | ~0 |
| with_bn (no aug) | 76.0 | **13.6** |
| augment+bn | **77.8** | 4.2 |
| augment+bn+drop | 77.6 | ~3 |
| augment+bn+drop0.6 | 75.0 | ~2 |

BN adds the accuracy, about +4. Augmentation adds the *generalization*: BN on its own overfits the most
(train 90%), and augmentation closes that gap. Dropout 0.3 adds roughly nothing here, because the model
only has one small Linear layer for it to regularize. So they don't simply add up: each fixes a
different problem.

**3. ✅ Right**, and the "25%" is a clue: 210/860 = **24.4% is exactly the share of dandelions** in val.
The model without BN collapsed to predicting "dandelion" for everything. A 1e-2 step pushed activations
so far that the ReLUs died (they output 0 for every input) and only the bias of the last layer was left.
BN keeps every layer's activations at mean 0 / std 1 whatever the weights do, so large steps can't push
them into the dead zone.
(Your history.json now holds the 1e-3 reruns. Keep the lr in the variant name, e.g. `"with_bn_lr1e-2"`, so
reruns don't overwrite results. Making lr part of the variant tuple would be a nice refactor.)

**4. How to do it.** The question: BatchNorm uses *batch* statistics in `train()` mode and the saved
*running* statistics in `eval()` mode. What happens if you forget `model.eval()` at inference?
`experiments.py` doesn't save models, so write a small `bn_mode_demo.py`:

```python
import copy
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from constants import RAW_DIR, IMG_SIZE, BATCH_SIZE, LR, NUM_WORKERS, SEED
from dataset import make_loaders
from training import get_device, fit, evaluate
from model import ConfigurableCNN

device = get_device()
torch.manual_seed(SEED)
train_loader, val_loader = make_loaders(RAW_DIR, IMG_SIZE, BATCH_SIZE, augment=True, num_workers=NUM_WORKERS)
model = ConfigurableCNN(batchnorm=True).to(device)
fit(model, train_loader, val_loader, nn.CrossEntropyLoss(),
    torch.optim.Adam(model.parameters(), lr=LR), 15, device)
print("eval() mode:", evaluate(model, val_loader, nn.CrossEntropyLoss(), device)[1])

@torch.no_grad()
def acc_in_train_mode(model, batch_size, shuffle):
    model = copy.deepcopy(model)  # train-mode passes OVERWRITE running stats, so use a copy
    model.train()                 # the "bug": forgot model.eval()
    correct = total = 0
    for x, y in DataLoader(val_loader.dataset, batch_size=batch_size, shuffle=shuffle):
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    return correct / total * 100

for shuffle in [False, True]:
    for bs in [64, 2]:
        print(f"train() mode, shuffle={shuffle}, batch={bs}: {acc_in_train_mode(model, bs, shuffle):.1f}%")
```

What I got (yours will differ a bit):

| mode | val acc |
|---|---|
| `eval()` | 69% |
| `train()`, batch 64, **not shuffled** | 32% |
| `train()`, batch 2, not shuffled | 24% |
| `train()`, batch 64, shuffled | 79% |
| `train()`, batch 2, shuffled | 53% |

Why:
- In `train()` mode each image is normalized using **the other images in its batch**, so the prediction for
  one image depends on its neighbors.
- The val loader isn't shuffled and the val list is sorted by class, so each batch is almost all one
  class. BN subtracts that batch's mean, which **removes exactly the features the batch has in common**:
  "everything here is yellow" becomes average. Accuracy collapses to about the dandelion share again.
- Batch 2 means statistics from two images, which is pure noise.
- Shuffled batch 64 scored *higher* than eval mode. That's a hint that the running stats are a bit off:
  they were averaged over *augmented* training batches while the weights were still changing.
  Real batch statistics from un-augmented images happen to fit better. It's interesting but don't rely on it:
  at inference you often have one image, and then train mode is useless.

The takeaways: **always call `model.eval()` for inference.** And GANs, which use BN in the generator,
are trained in exactly this regime, where batch composition affects outputs. That matters in week 4.

**5. ✅ Right direction.** Two details:
- Dropout here sits only before the final Linear, so even 0.6 is fairly mild. It only cost about 2–3% val.
- Train accuracy is measured **with dropout on** (inside `train_one_epoch`), so it understates what the
  model can really do. That's why train acc can sit *below* val acc in early epochs. "Too strong" shows up
  as train acc that stays low: underfitting. With 0.6, train only reached 79% vs 81–83% for the others.
