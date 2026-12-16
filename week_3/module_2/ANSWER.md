1. core wise distribution of time
- num_workers=0: one epoch of loading took 5.1s
- num_workers=2: one epoch of loading took 2.7s
- num_workers=4: one epoch of loading took 1.4s
- num_workers=8: one epoch of loading took 0.9s
- num_workers=16: one epoch of loading took 0.8s
2. it learns a bit faster on augment = False, but the end accuracy comes out to be same.
3. Accuracy drops sharply and the model is not able to learn properly after 50% acc
4. yes, it is near 0, specifically small negative numbers, no idea why.
5. one correction: it should be `nn.Linear(256*6*6,256)`. The param count explodes from 389701 to 2749253, almost 7 times more, with about 5% increase in accuracy. 


---
## Review notes (appended)

**1. ✅** Why 16 barely beats 8: once loading takes about 0.9s per epoch, the workers aren't the bottleneck any more.
The main process still has to collate batches and receive them from every worker, and 16 *logical*
cores are only 8 physical. Each worker also costs RAM and startup time, so 8 is the sweet spot here.
Set `NUM_WORKERS = 8` in constants.

**2. ⚠️ Partly.** The thing to look at is the **gap between train and val**, not the final val number.
In module_4's 30-epoch runs, `plain` (no aug) finished at train 81% / val 71–76% and kept widening,
while `augment` stayed at train ≈ val. Augmentation doesn't make the model learn faster (it makes training
*harder*). It stops memorization, and that only shows up in longer runs. 15 epochs is too short to see it.

**3. ✅** Why: `hue=0.5` can rotate the color wheel by up to 180°, so a yellow sunflower turns blue and a red
rose turns green. Color is one of the strongest class clues, and this augmentation destroys it. That makes it
a *label-breaking* augmentation. The rule: only augment with changes that keep the label true.
(If you tested it through the commented line in `model.py`'s `forward()`, note that it ran (a) on
already-normalized tensors, where ColorJitter's math assumes 0..1 values, and (b) during validation too.
The right place is in `make_transform(augment=True)`, before `ToTensor()`.)

**4.** Why it's near 0: `Normalize(MEAN, STD)` computes `(x - mean) / std` per channel. With ImageNet's
mean/std, the result is roughly mean 0, std 1. It's *slightly negative* because these flower photos are
a little darker or less saturated on average than ImageNet photos. You could compute this dataset's own mean
and use that instead.
Why it matters: if every input is positive, all the weight gradients of a neuron have the same sign, so
weights can only all go up or all go down together and the optimizer zig-zags. Centered inputs train faster.

**5. ✅ Correction is right**, and the param counts check out:
conv layers 388,416 + `Linear(256,5)` 1,285 = 389,701, vs + `Linear(9216,256)` 2,359,552 = 2,749,253.
Two notes:
- `Linear(9216,256) → Linear(256,5)` with **no ReLU between them** collapses into a single linear map
  (W2·W1 is just another matrix). The hidden 256 layer adds parameters but no power. Put `nn.ReLU()`
  between them.
- ±5% from one run is within noise: val accuracy jumped 62%→70% between consecutive epochs in the
  normal run. To claim an improvement, compare the average of the last ~5 epochs, ideally over 2+ seeds.
  Global average pooling also makes the model work at any input size, which the flatten version can't.
