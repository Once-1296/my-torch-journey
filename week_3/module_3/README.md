# Week 3 · Module 3: transfer learning (+ dataset audit for pixel_flowers)

Fine-tune an ImageNet-pretrained ResNet18 on the flowers, then use it to find junk images in
the dataset. This is the first tool that feeds directly into the project.

## Concepts
- Pretrained weights (`torchvision.models`) and why their `Normalize` stats must match
- Replacing the head (`model.fc`), freezing with `requires_grad = False`
- Two-phase training: head only at lr 1e-3, then the last block at lr 1e-4. Why the lr drops
- A new optimizer when the set of trainable parameters changes
- Softmax confidence as a (rough) data-quality signal

## Files
| file | what |
|---|---|
| `model.py` | `build_model`, `freeze_backbone`, `unfreeze` |
| `train_and_save.py` | 5 epochs head-only + 5 epochs fine-tuning, saves `model.pth` |
| `audit.py` | scores every image with `model.pth`, writes `audit.csv` + `audit_<class>.png` contact sheets to `outputs/week_3_module_3/` |
| `crossval_audit.py` | 2-fold version: every image scored by a model that never saw it. **Writes `crossval_audit.csv`, which `pixel_flowers` uses to skip junk** |

```bash
python train_and_save.py   # expect ~90%+ val accuracy
python audit.py
python crossval_audit.py   # ~2 min, the honest audit (flags ~350 images vs ~86)
```

## Using the audit for the project
Open the contact sheets. You'll see the low-confidence images are a mix of:
- **mislabeled** (a tulip in `rose/`), so move or delete them
- **ambiguous / junk** (people, a whole field, a bouquet of several kinds), so delete them for the GAN
- **fine but unusual** (odd angle or lighting), so keep them

Caveat: images from the **train** split look more confident than they deserve, because the model
has seen them. The `split` column says which split each image came from. Images flagged in **val**
are the most trustworthy flags.

The classifier will **not** reliably flag "photo of a person holding a daisy", since it
still sees a daisy. Catching those needs a different tool: zero-shot CLIP ("a photo of a person"
vs "a close-up photo of one flower"), or rembg mask statistics. Both are good stretch exercises.

## Try / answer
1. Skip phase 1 (unfreeze straight away at lr 1e-3). Better or worse? Why?
2. Train `build_model(pretrained=False)` with the same schedule. How much does pretraining buy?
3. `freeze_backbone` freezes the weights, but `model.train()` still updates BatchNorm's running
   statistics in the frozen layers. Find out how to stop that and whether it matters here.
4. Stretch: make the audit honest for training images too, using 2-fold cross-validation (train on half A,
   score half B, then swap).
