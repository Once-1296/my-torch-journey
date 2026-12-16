# Week 4 · Module 3: conditional GAN on FashionMNIST

Tell the generator *what* to make. This is the "pick a flower class" feature of pixel_flowers, on
an easy dataset.

## Concepts
- `nn.Embedding` for class labels, concatenating the embedding to the noise in G
- Conditioning D: label as an extra input channel (the pixel_flowers v2 approach)
- Feeding fakes the same labels as the real batch
- Noise = style, label = content: the class-grid and noise-walk visualizations

## Files
| file | what |
|---|---|
| `model.py` | `ConditionalGenerator`, `ConditionalDiscriminator` |
| `train.py` | 20 epochs, `epoch_XXX.png`: row = class, column = same noise |
| `sample.py` | 64 samples per class + `noise_walk.png` |

```bash
python train.py    # ~3 min
python sample.py Sneaker "Ankle boot"
```

## Try / answer
1. In the epoch grids, do all rows become recognizable at the same time? Which classes are hardest, and why?
2. Look down a single *column* (same noise, different class). What does the noise seem to control?
3. Train D with **random** labels for the real images (`disc(real, labels[torch.randperm(b)])`). What
   does G learn then?
4. Check `sample_Shirt.png` vs `sample_T-shirt.png` vs `sample_Pullover.png`. Can you tell them apart?
   Would a classifier (week 3) agree? (Module 4 uses exactly that as a score.)
5. Cut the training set to 100 images per class (`load(..., limit_per_class=100)`) and train 100 epochs.
   What happens to D(real)? This is the flower situation, and module 4 fixes it.
