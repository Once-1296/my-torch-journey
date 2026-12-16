# Week 3 · Module 4: overfitting, BatchNorm, Dropout, reading curves

Train the same CNN four ways, changing one thing at a time, and learn to read train/val curves.
GAN losses are notoriously hard to read, so get fluent with simple curves first.

## Concepts
- Overfitting: train loss keeps falling while val loss turns back up
- Regularization: augmentation, Dropout (and why it's off in `eval()`)
- BatchNorm: what it normalizes, train-mode batch stats vs eval-mode running stats
- `model.train()` / `model.eval()` actually change the computation
- Controlled experiments: same seed, same split, one change per variant

## Files
| file | what |
|---|---|
| `model.py` | `ConfigurableCNN(batchnorm, dropout)` |
| `experiments.py` | trains each variant in `constants.VARIANTS` for 30 epochs, saves `history.json` |
| `plot.py` | `curves.png`: train vs val loss/acc per variant |
| `bn_mode_demo.py` | question 4: accuracy when you forget `model.eval()` |

```bash
python experiments.py              # all 4 variants, ~5 min on the 4050
python experiments.py plain        # or just one
python plot.py                     # re-plot without training
```

## Try / answer
1. In `plain`, at which epoch does val loss start rising? What's happening to train acc then?
2. Which change helps most: augmentation, BN or dropout? Do they stack?
3. Add a variant with `LR = 1e-2`, with and without BN. Which one survives?
4. Take the trained `augment+bn` model and evaluate it while left in `train()` mode
   (batch size 64, then batch size 2). Explain the difference.
5. Add `"augment+bn+drop0.6"`. Can dropout be too strong?
