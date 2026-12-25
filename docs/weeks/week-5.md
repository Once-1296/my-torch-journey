# Week 5: diffusion

A second way to generate images, with no discriminator: learn to predict the noise in a noisy image, then generate
by removing noise step by step. Built as the fallback if the GAN wouldn't cooperate, and as the candidate second
generator for pixel_flowers.

## Module 1: DDPM on MNIST

**Concepts:** forward process with schedule $\beta_t$, $\bar\alpha_t = \prod_s (1 - \beta_s)$ and the closed form

$$ x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon, \qquad \mathcal{L} = \mathbb{E}_{t, x_0, \varepsilon} \lVert \varepsilon - \varepsilon_\theta(x_t, t) \rVert^2 $$

a random $t$ per image; DDPM sampling (T = 1000 network calls, fresh noise each step); a U-Net with skip
connections; sinusoidal time embedding added in every ResBlock; GroupNorm + SiLU; bf16 autocast.

| file | what |
|---|---|
| `diffusion.py` | schedule, `add_noise`, `loss`, `sample` (reused by module 2) |
| `unet.py` | `time_embedding`, `ResBlock`, `UNet` (2.1 M params) |
| `train.py` | 6k steps, ~10 min on the RTX 4050 |
| `sample.py` | `forward.png`, `reverse.png`, `samples.png`, sampling time |

![Reverse process](../assets/img/w5m1_reverse.png)

### Findings

| question | result |
|---|---|
| when is the digit gone? | by t ≈ 300-400 with the linear schedule: **~60% of the 1000 steps** are spent on pure noise. The **cosine schedule** fixes this, and the flower diffusion model uses it |
| order of emergence | nothing until t ≈ 400, then a digit-shaped blob that is already a specific digit; edges sharpen last. Coarse-to-fine, like the GAN, but visible inside one sample |
| loss is highest at small t | not memorisation (test loss has the same shape): at small t the noise is tiny and ambiguous against stroke texture, and it's scaled up to std 1 for the loss. Its effect on the image is multiplied by $\beta_t/\sqrt{1-\bar\alpha_t}$, which is tiny there |
| GroupNorm, not BatchNorm | batch-independent (sampling one image), and no running stats averaged over every noise level |
| remove skip connections | test loss 0.0206 → 0.0288 at 2k steps, samples become blobby fragments: an 8×8 middle can't hold where a 1-px edge is |
| naive 100-step sampling | pure noise (pixel std 0.85, mean -0.16 vs MNIST's -0.75): each DDPM update removes one step's worth of noise ($\beta_t \le 0.02$), so 100 of them remove ~1/10 |
| vs DCGAN | ~6× training time; sampling **~1000×** slower (15.3 s for 64 images vs a few ms). But the loss goes down and means something |

## Module 2: class-conditional diffusion with classifier-free guidance

**Concepts:** label embedding **added to the time embedding**; label dropout (10% "no label"); classifier-free
guidance

$$ \hat\varepsilon = \varepsilon_\theta(x_t, \varnothing) + w \left( \varepsilon_\theta(x_t, y) - \varepsilon_\theta(x_t, \varnothing) \right) $$

**DDIM**: predict $x_0$, jump to a much lower noise level, deterministic, 50 steps instead of 1000; EMA weights;
a nearest-training-image check for memorisation.

![DDPM vs DDIM at 100/50/20/10 steps](../assets/img/w5m2_samplers.png)

### Findings

| guidance w | judge | variety |
|---|---|---|
| 0 | 10% | 0.40 |
| 1 | 85% | 0.29 |
| 2 | 97% | 0.25 |
| 3 | 99% | 0.24 |
| 5 | 99.8% | 0.22 |
| 8 | 99.9% | 0.23 |

<figure markdown>
![Samples at guidance w = 3, one row per class](../assets/img/w5m2_guidance_w3.png){ width="340" }
<figcaption>Guidance w = 3 (row = class, DDIM 50 steps): every row is clearly its class, and items within a row
still differ in pattern, shade and shape.</figcaption>
</figure>

- **Which w to ship:** 2-3. Almost all of the variety drop happens between 0 and 2; above 3 items turn
  stereotypical (bright white sneakers). The same shape as truncation in the GAN, which made guidance the model
  for the app's "quality ↔ variety" idea.
- **w = 0** is the unconditional model: classes jumbled. One network does both because "no label" is just one more
  embedding index; CFG needs both for the direction `cond − uncond`.
- **DDIM didn't break even at 10 steps** on 32×32 FashionMNIST. It's deterministic, so the same start noise gives the
  same item at any step count: usable for an app's seed box. DDPM's fresh noise each step gives a different item.
- **vs the week 4 GAN:** 99% vs a typical 85-90% (best single eval 96-97%), and it climbs smoothly
  (71 → 92 → 96 → 97 → 98%) while the GAN swung ±10 points. Most of the gap is stability.
- **Memorisation check at 100 images/class:** nearest-training distance 9.33 for generated vs 9.06 for unseen real
  images: generated items are *not* closer than real ones, so it generalises. Copying would look like 2-4 vs 9.
- **`P_UNCOND = 0`:** guidance still roughly works, but the "no label" embedding is never trained, so w = 0 gives
  almost only shirts and tops; guidance pushes away from the wrong region, weakening accuracy for nearby classes and
  overshooting at high w.

## What the project got

The flower diffusion model (`pixel_flowers/diffusion.py`, `train_diffusion.py`): cosine schedule, a bigger U-Net
with attention, CFG and DDIM. It was trained head-to-head against the GAN and lost on FD (111.9 vs 52.9, see
[Evaluation](../pixel-flowers/evaluation.md#gan-vs-diffusion)). The guidance-vs-truncation trade-off and the
copying check stay documented for a future, bigger diffusion attempt.
