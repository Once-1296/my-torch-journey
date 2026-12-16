# Week 3 · Module 2: custom Dataset, augmentation, train/val split

Leave FashionMNIST behind: load real flower photos of different sizes from disk, and train a
small CNN from scratch on the GPU.

## Concepts
- `Dataset` (`__len__` + `__getitem__`) vs `DataLoader` (batching, shuffling, worker processes)
- Stratified train/validation split with a fixed seed. Why val accuracy is the number that counts
- Transforms: `Resize`/`CenterCrop` vs `RandomResizedCrop`, flips, `ColorJitter`, `Normalize`
- Why augmentation is applied only to the training data
- Moving the model and every batch `.to(device)`. The week 2–3 code defined `device` but never used it
- `AdaptiveAvgPool2d` instead of a giant `Flatten → Linear`

## Files
| file | what |
|---|---|
| `dataset.py` | `FlowerDataset`, split, transforms, `make_loaders`. **Reused by module_3/4 and the project** |
| `training.py` | `train_one_epoch`, `evaluate`, `fit`. **Reused by module_3/4** |
| `model.py` | `FlowerCNN`: 4 conv blocks + global average pool |
| `explore.py` | class counts, augmentation preview, DataLoader speed for different worker counts |
| `train_and_save.py` | trains 15 epochs, saves `model.pth` |

```bash
python explore.py
python train_and_save.py
```
Expect roughly 65–75% val accuracy. That's well short of perfect, which is why module 3 exists.

## Try / answer
1. In `explore.py`, which `num_workers` is fastest on your 16 cores? Why doesn't 16 help?
2. Set `augment=False` in `train_and_save.py`. What happens to train acc vs val acc?
3. Add `transforms.ColorJitter(hue=0.5)`. Does val accuracy drop? Why might that be?
4. Print `x_batch.shape` and `x_batch.mean()` once inside the loop. Is the mean near 0? Why?
5. Swap `AdaptiveAvgPool2d` for `Flatten` + `Linear(256*6*6, 5)` and compare parameter counts
   (`sum(p.numel() for p in model.parameters())`).
