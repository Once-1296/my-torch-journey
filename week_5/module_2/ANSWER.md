1. accuracy is very low for w=0, but increases rapidly to 99% by w=3, variety starts at 0.4 and ends at 0.22, a sharp decrease from w= 0 rto w=1, and then smaller decreases.
2. All images are jumbled, no row or column has a distinct class, one half can accurately create images but we still need the other half to accurately choose the class.
3. time taken, is approximately linearly directly proportional to the number of steps. i dont see ddim breaking? and yes ddim and ddpm are slightly different, not enough to matter acc to me, but correct me here if need be.
4. the new one has 99.xx accuracy while the old week 4 GAN has at best 96% accuracy. The newer one looks a good amount better but its variety is far more better.
5. distance to nearest image increases from 7.52/6.86 to 9.33/9.06 (generated/unseen real). Ig it could be thought of as copying? for our 2.7 k flower images it would mean the model would never get to learn the pattern of flowers? which can lead to it not being able to construct something unique (like an image with a petal shape, color and size taken from the training set but a combination of all 3 is not there in the training set.)
6. The images seem to get more plain, and the entire row looks more identical.

---
## Review notes (appended)

Your `constants.py` still has `P_UNCOND = 0`, and `cfg_diffusion.pth` and `outputs/` are from that run. I've
put `P_UNCOND` back to 0.1. Re-run `train.py` + `sample.py` once so the checkpoint and images match the README.

**1. ✅ The numbers are right** (from the P_UNCOND=0.1 run):

| w | judge | variety |
|---|---|---|
| 0 | 10% | 0.40 |
| 1 | 85% | 0.29 |
| 2 | 97% | 0.25 |
| 3 | 99% | 0.24 |
| 5 | 99.8% | 0.22 |
| 8 | 99.9% | 0.23 |

Two parts are unanswered:
- **Up close at w=8:** almost every item turns bright white. The gray and dark items you see at w=1 are gone,
  and each row converges on one stereotypical shape (compare the bags and boots in `guidance_w1.png`). The model
  is *exaggerating* "sneaker-ness", and to it the most sneaker-like sneaker is a white one. Variety
  stops falling and accuracy is already saturated, so w>3 buys nothing.
- **Which to ship:** w≈2–3. Accuracy is 97–99% and almost all of the variety drop has already happened
  between w=0 and w=2. This is exactly the shape of the truncation trade-off in pixel_flowers
  (accuracy +8, variety -32%). In an app, guidance makes a better "Quality ↔ Variety" slider than truncation.

**2. ✅ Right.** Why one network does both: "no label" is just one more entry in the label embedding,
index 10. When 10% of training steps use it, its vector learns to mean "no information about the class",
and the network learns to denoise without it. CFG needs both because it uses their **difference**:
`cond - uncond` is the direction "toward this class, away from generic clothing", and guidance steps further
along that direction. Without a real unconditional answer, there's no clean direction (Q6).

**3. ✅ You're right, it doesn't break here.** Even 10 steps gives clean items on 32×32 FashionMNIST (simple
images, a well-trained model). It would start to show around 5 steps, or on detailed color images like
the flowers. That's worth measuring with `evaluate.py` before picking a step count for the app.

Why DDIM differs from DDPM: DDPM adds **fresh random noise at every one of its 1000 steps**, so the starting
noise only partly decides the result, and the same start gives a different item. DDIM adds no noise
(it's deterministic), so the starting noise fixes the item, and 100/50/20/10 steps all trace roughly the same path
to the same shirt. That makes DDIM usable for the app's seed box: same seed, same flower, at any step count.

**4. ✅ Fair, with one correction.** The 96–97% figures were the GAN's *best single eval*. Its typical number
was more like 85–90%, and it swung ±10 points from eval to eval. Diffusion ends at 99% and climbs smoothly
(71 → 92 → 96 → 97 → 98% in your run). Most of the gap is stability, not peak quality.

**5. ❌ Read the two numbers the other way round.** Generated **9.33** vs unseen real **9.06**: the
generated items are slightly *farther* from the training set than real unseen items are. Copying would
look like generated ≪ unseen, e.g. 2–4 vs 9, with `nearest.png` showing pixel-identical pairs. Your pairs
are similar items, not copies. So after 10k steps on 1,000 images, it's **generalizing**, not memorizing.
(Both numbers went up compared with the full-data run because with 1,000 images there are fewer close neighbors.)

Your reasoning about what memorization *would* mean is right: a model that copies can only return training
flowers, never new combinations of petal shape, color and size. Diffusion models do memorize when trained much
longer on tiny datasets, so **run this same check on the flower model** (2,701 images). It's the check most
likely to catch a flower diffusion model that looks great but only hands back training photos.

**6. ⚠️ It mostly still works, which is more interesting than breaking.** I ran the sweep on your P_UNCOND=0
checkpoint:

| w | P_UNCOND=0.1 judge / variety | P_UNCOND=0 judge / variety |
|---|---|---|
| 0 | 10% / 0.40 | 11% / 0.38 |
| 2 | 97% / 0.25 | 96% / 0.26 |
| 3 | 99% / 0.24 | 98% / 0.26 |
| 8 | 99.9% / 0.23 | 99.5% / 0.28 |

What happened: the "no label" embedding was **never trained**, so it's still the random vector it was
initialized with. The network treats it as some odd class. `guidance_w0` from that model is **almost all
shirts and tops**, with no shoes, trousers or bags. That isn't p(x), it's one region of it. CFG still pushes
*away* from that region and toward the target class, so guidance roughly works, but the direction is wrong
for the classes nearest "shirt" (lower accuracy), and at high w it overshoots into artifacts (variety
*rises* again at w=8: that's noise, not variety).

So "more plain / identical rows" isn't what the numbers show. Variety is slightly *higher*. The real damage is
a broken unconditional model, and guidance that's a bit weaker and less clean. With other data or a different
random init it could be much worse, because the method relies on an embedding nobody trained.
