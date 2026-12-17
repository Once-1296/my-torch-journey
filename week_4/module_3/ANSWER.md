1. The tshirt and shirtlike classes get learnt fast while the sandal and shoewear types take longest, likely due to more complex geometry of their shapes.
2. The noise seems to control the shape of the generated image.
3. It just mixes everything up, tries to generate shirt for a sandal, viceversa , etc like it outputs the clothes accurately but doesnt know which labels means what, and there doesnt seem to be a proper mapping.
4. They look the same, tho ig the clasisfier would disagree based on tiny differences.
5. Yea , all the images are half faded blobs of colors with some bare resemblance to the overall shape boundary.

---
## Review notes (appended)

**1. ✅ Plausible.** Tops and trousers are mostly one filled silhouette, so they come first. Sandals have thin
straps and gaps, and bags vary wildly in shape, so they take longest. There's a second kind of "hard"
too: Shirt vs T-shirt vs Pullover vs Coat *look* similar, so G can make a decent-looking item that's the
wrong one. That's Q4.

**2. ✅ Right.** Look at `noise_walk.png` as well: the same noise gives a matching *style* in every row:
brightness, width, pose, how much pattern. The label picks the *kind* of item. Noise = style, label =
content. In week 5, the `P_UNCOND` / guidance question explores the same split.

**3. ✅ Good.** Why it happens: with shuffled labels on the real images, D learns that for **real** data, the label
tells it nothing. "Real" becomes "any good-looking item, whatever the label". So G is never punished for
a sandal labeled "Shirt", and the label becomes useless input. In effect you trained an *unconditional*
GAN with an extra input it learns to ignore. The conditional signal only exists because D sees *correct*
pairs for reals.

**4. ✅ And the judge agrees with you, even on real photos.** I measured the week_4/module_4 judge on the
**real** FashionMNIST test set:

| real class | judge correct | most common mistake |
|---|---|---|
| T-shirt | 93% | Shirt 5% |
| Pullover | 90% | Coat 4% |
| Coat | 86% | Pullover 6% |
| Shirt | **68%** | T-shirt 17% |

So even a perfect generator would score only ~70% on Shirts. Keep that in mind in module 4: judge accuracy has a
ceiling per class, and a low Shirt score isn't necessarily the GAN's fault.

**5. ⚠️ Right images, wrong cause, and D(real) was never measured.** Count **steps**, not epochs:
- full data: 60k / 128 = 469 steps per epoch × 20 = **9,380 updates**
- 100 per class: 1,000 / 128 = 8 steps per epoch × 100 = **800 updates**

Your blobs are mostly **under-training**: the small run got 12× fewer updates. I measured D on training vs
unseen real images:

| | D(train real) | D(unseen real) | D(fake) |
|---|---|---|---|
| 100/class, epoch 100 (800 steps) | 0.71 | 0.63 | 0.22 |
| full data, epoch 20 (9,380 steps) | 0.57 | 0.53 | 0.33 |

At 800 steps the memorization is only *starting*: train-real is already 0.08 above unseen-real. To see it
take over, keep the step count the same as the full run. That's module 4's setup, 6,000 steps on 1,000
images, where plain BCE ends with a D gap of **+6.4 logits**. D then knows the 1,000 training images by heart, and
anything else, including good fakes, is "fake".

To check it yourself, add this after each epoch in `train.py` (it needs `x_test, y_test = load(DATASET, train=False, device=device)`):
```python
disc.eval()
with torch.no_grad():
    d_train = torch.sigmoid(disc(x_train[:1000], y_train[:1000])).mean().item()
    d_test = torch.sigmoid(disc(x_test[:1000], y_test[:1000])).mean().item()
disc.train()
print(f"D(train real) {d_train:.2f}  D(unseen real) {d_test:.2f}")
```

Before committing: revert `limit_per_class=100` and `range(max(EPOCHS, 100))` (the print still says `/20`, so the
log was lying), and the commented random-labels line.
