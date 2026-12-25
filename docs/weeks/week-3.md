# Week 3: CNNs and real image data

Leave FashionMNIST behind: real flower photos of different sizes, a pretrained network, a dataset audit, and
learning to read training curves.

Module 1 (a first CNN on FashionMNIST, in the week 2 app) is covered on the [week 2 page](week-2.md#week-3-module-1-the-same-app-with-a-cnn).

## Module 2: custom Dataset, augmentation, train/val split

**Goal:** load the flower photos from disk and train a small CNN from scratch on the GPU.

**Concepts:** `Dataset` (`__len__` + `__getitem__`) vs `DataLoader` (batching, shuffling, workers); a stratified
train/val split with a fixed seed; `Resize`/`CenterCrop` vs `RandomResizedCrop`, flips, `ColorJitter`,
`Normalize`; augmentation on training data only; `.to(device)` on the model and every batch;
`AdaptiveAvgPool2d` instead of a giant `Flatten → Linear`.

| file | what |
|---|---|
| `dataset.py` | `FlowerDataset`, split, transforms, `make_loaders` (reused by modules 3-4 and the project) |
| `training.py` | `train_one_epoch`, `evaluate`, `fit` (reused by modules 3-4) |
| `model.py` | `FlowerCNN`: 4 conv blocks + global average pooling |
| `explore.py` | class counts, augmentation preview, loader speed per worker count |

![Augmentation preview](../assets/img/w3m2_augmentation.png){ width="600" }

### Findings

| question | result |
|---|---|
| fastest `num_workers` (16 logical cores) | 0: 5.1 s · 2: 2.7 s · 4: 1.4 s · **8: 0.9 s** · 16: 0.8 s per loading epoch. 16 logical = 8 physical cores, and past ~1 s the main process (collation) is the bottleneck: **8 is the sweet spot** |
| no augmentation | final val accuracy similar at 15 epochs; the effect is on the **train-val gap**, which only shows in longer runs (module 4) |
| `ColorJitter(hue=0.5)` | accuracy collapses near 50%: rotating hue 180° turns sunflowers blue. A **label-breaking augmentation**: only augment with changes that keep the label true |
| batch mean after `Normalize` | slightly negative: ImageNet statistics on photos a bit darker than ImageNet. Centred inputs avoid same-sign gradients |
| `Flatten + Linear(9216, 256)` vs global pooling | 389,701 → 2,749,253 parameters (7×) for a ±5% difference that is within epoch-to-epoch noise. Without a ReLU between the two Linear layers they collapse into one linear map |

Expected val accuracy: ~65-75%. Not enough, which is why module 3 exists.

## Module 3: transfer learning and the dataset audit

**Goal:** fine-tune an ImageNet ResNet18, then use it to find junk in the dataset. The first tool that fed
directly into the project.

**Concepts:** matching the pretrained `Normalize` statistics; replacing `model.fc`; freezing with
`requires_grad = False`; two-phase training (head at 1e-3, then `layer4` at 1e-4) and a new optimiser when the
trainable set changes; softmax confidence as a data-quality signal.

### Findings

| question | result |
|---|---|
| skip phase 1 (unfreeze straight away) | ~0.5-1% difference: within noise, because only `layer4` is unfrozen and Adam adapts quickly |
| pretrained vs from scratch | from scratch (all layers trained, fairly) reached **66.5%** after 10 epochs vs **93%** pretrained: pretraining is worth **~26 points** here |
| BatchNorm running stats in frozen layers | `requires_grad=False` freezes weight/bias but not `running_mean`/`running_var` (buffers). A forward pre-hook that keeps frozen BN layers in `eval()` fixes it; measured 93.0% without vs 92.2% with: no difference at batch 32. It matters with tiny batches or very different data |
| an honest audit | the single-model audit scores images the model trained on. **2-fold cross-validation** (two fresh models, each scoring the half it never saw) flags **362 images vs 86**, 4× more junk |

```text
model_A = fresh, trained on half A  →  scores half B
model_B = fresh, trained on half B  →  scores half A
→ every image gets one score from a model that never trained on it
```

`crossval_audit.py` writes `crossval_audit.csv`, which both pixel_flowers preprocessors still use to skip
wrong-label images (confidence < 0.5 for the true label).

!!! note "What a classifier can't flag"
    "A person holding a daisy" is still confidently a daisy. Catching those needed different tools: a COCO object
    detector (v3) and later OWLv2 + CLIP (v4).

## Module 4: overfitting, BatchNorm, Dropout, reading curves

**Goal:** train the same CNN several ways, one change at a time, and get fluent at reading train/val curves before
meeting GAN losses.

![Train/val curves per variant](../assets/img/w3m4_curves.png)

### Findings (last-5-epoch averages)

| variant | val acc | train-val gap |
|---|---|---|
| plain | 73.6 | 5.6 |
| augment | 73.8 | ~0 |
| with BN (no aug) | 76.0 | **13.6** |
| augment + BN | **77.8** | 4.2 |
| augment + BN + dropout 0.3 | 77.6 | ~3 |
| augment + BN + dropout 0.6 | 75.0 | ~2 |

- **BN adds accuracy (+4), augmentation adds generalisation.** BN alone overfits most; augmentation closes the gap;
  dropout before a single small Linear adds roughly nothing. They don't simply stack: each fixes a different problem.
- **The spike at epoch 16 in every variant was the seed**, not the models: `SEED=0` gives all variants the same
  shuffle order. With `SEED=1` it disappears. Read trends, never single epochs.
- **lr 1e-2 without BN** stuck at 24.4% val, exactly the dandelion share: dead ReLUs, the model predicted one class.
  BN keeps activations normalised so large steps can't push them into the dead zone.
- **Forgetting `model.eval()`** with BN:

| mode | val acc |
|---|---|
| `eval()` | 69% |
| `train()`, batch 64, val sorted by class | 32% |
| `train()`, batch 2, sorted | 24% |
| `train()`, batch 64, shuffled | 79% |
| `train()`, batch 2, shuffled | 53% |

In `train()` mode each image is normalised with its batch-mates; a sorted loader gives one-class batches, and BN
subtracts exactly the features they share. **Always `model.eval()` for inference.**

- **Dropout 0.6** costs 2-3% val and keeps train accuracy low (79% vs 81-83%): underfitting.

## What the project got

Proper data loading, a classifier-based audit (still used by the v4 pipeline), the transfer-learning recipe the
judge uses, and the habit of reading curves as trends and checking gaps.
