1. Both have near same test MSE. just in one shoe like image and one tshirt image ig
2. in both 2,8 the quality is noticably bad on 2 bottom rows, but is not much different from 32 in top row, in 128, the top row is a little bit sharper, but the bottom 2 rows are far better. Higher value of latent dim only seems to matter if training is lesser or poor. it seems the best value is either 32 or 64.
3. they look like 2 images faded together
4. Ig its just not good at decoding? no idea what it needs to force on latent space
5. faster to train by like 10%.

---
## Review notes (appended)

**Your code is still in the Q2/Q5 state:** `LATENT_DIM = 128` and BatchNorm commented out in
`model.py`. Put both back (32, BN on) before committing, because the README and the other questions
assume the defaults. Also update the comment next to `LATENT_DIM` when you change the number: it
still says "32 numbers".

**1. ✅ Right.** The two MSEs are within noise of each other on FashionMNIST. With 3 up-blocks at 32×32
there's very little room for a checkerboard to show. It shows up in GANs, where G gets no pixel-level
"match this" signal, and on color images. Module 2 Q6 is the GAN version of this question (see the notes there).

**2. ⚠️ Half right. More dims kept helping all the way to 128.** Test MSE after 10 epochs (upsample, BN on):

| latent | test MSE |
|---|---|
| 2 | 0.085 |
| 8 | 0.041 |
| 32 | 0.021 |
| 64 | 0.016 |
| 128 | **0.012** |

So for *reconstruction*, bigger kept winning. Each doubling bought less, but none of them were flat. The
real catch is that a bigger bottleneck is **less of a bottleneck**. At 128 the network squeezes 1024
pixels into 128 numbers, which is barely compression, so it can store detail instead of learning what
"a shoe" is. That costs you in Q4: look at your `random_codes.png`, which came from the 128 model and
is pure scribbles. A 32-dim code is a better *generator* input even though it reconstructs worse.
(GANs use 100–128 noise dims, but they never have to reconstruct a particular image.)

**3. ✅ Right**, and that's the problem the question points at. Between two codes the plain AE has
never been trained on anything, so the decoder produces a blend, not a "half-shirt half-trouser" item.

**4. Let me fill this in.** The decoder only ever saw codes the encoder produced. Those codes sit in a
few scattered, oddly shaped clumps (one per kind of item), and most of the 32-dim space is empty.
A random Gaussian vector lands in that empty space almost every time, and the decoder has no idea
what to do there. That's what your scribbles are. It isn't that the decoder is bad: it's being asked
about places it never saw.

What you'd need to force: **the codes of real images must fill a known, simple shape**, for example a
standard normal N(0, I), with no gaps. Then "sample from N(0, I)" always lands somewhere the decoder has seen.
- **VAE:** the encoder outputs a mean and std per image instead of one point, a *random* code is drawn from
  that, and a KL loss pulls every image's distribution toward N(0, I). The codes overlap and fill the space.
- **GAN:** skips the encoder entirely. G is *trained* on N(0, I) inputs from step one, and D's job is to make
  every one of them look real. So the empty-space problem never comes up.
- **Diffusion (week 5):** the "code" is the starting noise itself, the same size as the image.

**5. ✅ Matches what I measured:** 2.87 s/epoch without BN vs 3.11 with, about 8% faster per epoch. But
"faster to train" can mean two things. Per *epoch*, BN converges a little faster:
MSE 0.037 vs 0.041 after epoch 1, and 0.0213 vs 0.0219 after 10. So without BN each epoch is quicker but does
slightly less. In a model this shallow BN doesn't matter much. It matters in deeper ones (week 3 module 4 Q3).
