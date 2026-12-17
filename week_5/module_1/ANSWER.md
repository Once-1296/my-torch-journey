1.  from the 5th row for som digits and 6th row for all. so t=300 to t=400
2. which digit it is, rough blob then thickness
3. less noise leads to more memorization and hence failure to generalise, no the model is not bad , it simply learns what it sees.
4.  each image is normalized on its own, so no relation to whole batch
5. could not do
6. got runtime error
7. both training and sampling time is approx 5-6 times more in this variation than DCGAN, i still prefer it for the univariate graph making it easier to infer progress.

---
## Review notes (appended)

**1. ✅ Right: gone by t≈300–400.** The second half of the question: if the digit is unrecognizable from
t≈400 on, then **~60% of the 1000 steps** (400→999) are spent on images that are just noise. The linear
schedule destroys the image too fast early on, and then keeps adding noise to noise. The **cosine
schedule** (Nichol & Dhariwal 2021) spaces the steps so the image fades evenly across all of t. It's the
usual fix and a one-line change in `Diffusion.__init__`, worth trying for the flowers.

**2. ⚠️ Close, but compare the columns again.** In `reverse.png` nothing is visible until about t=400. Then a
faint digit-*shaped* blob appears, and it already is a specific digit. The rough shape and the digit's identity
arrive **together** (they're the same low-frequency information), and stroke edges and thickness sharpen
last (t=200→0). It's coarse-to-fine, like the GAN, but here you can watch it happen inside one sample.

**3. ❌ Not memorization.** The test-image loss is highest at small t too, so it isn't about
generalizing. Two reasons:
- **The target is the noise, scaled to std 1.** At t=20 the image is ~99% clean and the noise is tiny.
  The model has to tell a faint grain of noise apart from real stroke texture, which is genuinely ambiguous.
  And because the noise is *scaled up* to std 1 for the loss, a small pixel-level mistake becomes a large `eps` error.
- **At large t it's trivially easy:** x_t is almost exactly the noise, so "predict the noise" ≈ "copy the
  input". That's why the curve falls to ~0.0002 at t=999.

The model is **not** bad at the last steps. In `sample`, the predicted noise is multiplied by
`beta / sqrt(1 - a_bar)`, which is tiny at small t, so a large `eps` error turns into a tiny change
in the image. The losses at different t don't count equally toward sample quality.

**4. ✅ Right.** The second reason: at sampling time you may generate **one** image (the app will).
BatchNorm in `train()` mode with a batch of 1 normalizes the image by itself (garbage). In `eval()` mode it uses
running stats averaged over *every noise level*, which fits no particular t well. GroupNorm normalizes
each image across groups of its own channels: no batch, no running stats, identical in training and sampling.

**5. How to do it.** Keep the decoder blocks but feed them only the upsampled path, so their input channels shrink:
```python
# __init__
self.dec2 = ResBlock(c2, c2, emb_dim)   # was c2 + c2
self.dec1 = ResBlock(c2, c1, emb_dim)   # was c2 + c1
# body
h = self.dec2(self.up(h), emb)          # was torch.cat([self.up(h), s2], dim=1)
h = self.dec1(self.up(h), emb)          # was torch.cat([self.up(h), s1], dim=1)
```
I trained both for 2,000 steps:

| | test loss | loss at t=20 | samples |
|---|---|---|---|
| with skips | **0.0206** | 0.096 | digits |
| without | 0.0288 | 0.110 | blobby fragments, few readable |

Everything the decoder knows has to squeeze through the 8×8 middle, and 8×8 can't hold where a 1-pixel
stroke edge is. Skips hand the 32×32 and 16×16 detail straight across, so the middle only has to decide
*what* to draw. This matters even more for denoising than for the week 4 autoencoder: at small t the answer
is "almost exactly the input, minus a fine grain", which is all high-resolution detail.

**6. What the error was, and what happens once it runs.** If you changed the `range` inside `Diffusion.sample`
and ran `sample.py`, the crash is a `KeyError` in `reverse.png`. `SNAPSHOT_TS` asks for t = 900, 800, ..., 50, 0,
and `range(999, -1, -10)` only visits 999, 989, ..., 9, so those snapshots never get recorded. (The loop also never
reaches t=0, so the last step still adds noise.) Run the loop on its own and you get **pure noise**: I measured
pixel std 0.85 and mean -0.16, the statistics of noise, against real MNIST's dark background (mean -0.75).

Why: each DDPM update is sized for **one** step. It removes exactly the noise that step t→t-1 added (`beta_t`),
and `beta` is at most 0.02. Taking 100 of those steps removes about 1/10 of the noise, then stops. You can't skip
steps with that formula, because nothing in it knows that you jumped. DDIM (module 2) predicts the clean image and
re-noises it to *any* lower level via `alpha_bar`, so its step size follows the jump.

**7. ⚠️ Half right.** Training is about 6× (10 min vs ~1.5 min for the DCGAN). Sampling is far worse than 5–6×:
`sample.py` printed **15.3 s for 64 images** (0.24 s each, 1000 U-Net calls), while the GAN makes 64 in one
forward pass, a few milliseconds. That's a factor of ~**1000**. It's the real cost of diffusion, and why
module 2's DDIM matters (50 steps → 20× faster, 10 steps → 100×). Your preference is right: a loss that goes
down and *means something* is easier to debug than two losses that hover.
