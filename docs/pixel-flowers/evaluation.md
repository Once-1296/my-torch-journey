# Evaluation & results

## Metrics

`evaluate.py` generates **500 samples per class** and measures them in the judge's 512-dim feature space.
Every run is appended to `outputs/pixel_flowers/eval.csv`.

| metric | definition | catches | blind to |
|---|---|---|---|
| **accuracy** | % of samples the judge puts in the requested class | wrong or unrecognisable flowers | collapse (one perfect daisy = 100%) |
| **variety** | mean pairwise feature distance within a class ÷ the same for real images | collapse (→ 0) | junk that is all different (> 1) |
| **FD** | Fréchet distance between Gaussian fits of generated and real features | both bad flowers and collapse | — |

$$ \mathrm{FD} = \lVert \mu_g - \mu_r \rVert^2 + \operatorname{Tr}\left(\Sigma_g + \Sigma_r - 2(\Sigma_g \Sigma_r)^{1/2}\right) $$

This is how FID works, with the flower judge instead of Inception, so the numbers are only comparable between
runs here (same judge, same sample count), not with FID values from papers. The **real** row is the reference:
accuracy on the judge's 20% hold-out, and FD between two random halves of the real data (the noise floor).

## Shipped model: v4, 25k-step EMA snapshot

| | acc | variety | FD | daisy | dandelion | rose | sunflower | tulip |
|---|---|---|---|---|---|---|---|---|
| real images | 94.5% | 1.00 | 9.9 | | | | | |
| v3 GAN, 40k | 83.7% | 1.09 | 54.9 | 110 | 34 | 151 | 113 | 164 |
| v4, 10k | 89.2% | 0.98 | 60.4 | 74 | 34 | 29 | 140 | 144 |
| v4, 20k | 90.8% | 1.05 | 30.1 | 58 | 31 | 31 | 83 | 60 |
| **v4, 25k (shipped)** | **93.3%** | 1.05 | **25.5** (24.6 at seed 1) | 50 | 25 | 28 | 61 | 52 |
| v4, 30k-50k | 87-89% | 1.06-1.13 | 31-37 | | | | | |
| v4, 55k | 88.5% | 1.12 | 28.2 (27.7) | | | | 96 | |
| v4, 60k-75k | 86-88% | 1.07-1.09 | 32-37 | | | | | |
| v4, 80k | 91.4% | 1.08 | 30.8 (32.0) | 58 | 55 | 42 | 75 | 78 |

*All rows measured on the v4 heads with the v4 judge (per-class columns are FD).*

![Per-class FD, v3 vs v4](../assets/img/per_class_fd.png){ width="560" }

- **FD halves** against v3 and every class improves. Roses go from the worst class (151) to one of the best (28):
  the head-level data removed the clusters that made "a rose = a red clump".
- Best at 25k, then a plateau at FD ~28-37 while D's real-fake gap widens: D starts memorising.
  Sunflowers swing the most (FD 61-146 after 25k).
- Re-scoring with a different seed moves FD by ~1, so differences under ~2 between snapshots aren't meaningful.

![FD and accuracy over training](../assets/img/fd_over_training.png)

*The two lines use different data and judges (each version is scored on its own training set), so compare
their shapes, not their heights; the like-for-like comparison is the table above.*

## GAN vs diffusion

Before shipping, a class-conditional diffusion model was trained under the **same conditions** as the v3 GAN
(same 2,701 images at 64 px, batch 64, 40k steps) and scored with the same judge.

| | judge accuracy | variety | FD |
|---|---|---|---|
| real images | 92.0% | 1.00 | 8.9 |
| **GAN v3, 40k** | 87.9% | 0.99 | **52.9** |
| GAN v3, truncation 0.7 | 96.2% | 0.68 | 77.5 |
| diffusion 30k, guidance 3 | 75.2% | 1.05 | 126.2 |
| **diffusion 30k, guidance 5** | 90.8% | 0.97 | **111.9** |
| diffusion 30k, guidance 7 | 95.0% | 0.90 | 129.3 |
| diffusion 40k, guidance 5 | 87.8% | 0.99 | 114.7 |

![GAN vs diffusion FD](../assets/img/gan_vs_diffusion.png){ width="560" }

- Diffusion matches the GAN on accuracy and variety, but its **FD is about twice as high**: the judge recognises
  its flowers, but they sit further from the real distribution.
- Guidance past 5 behaves like truncation: accuracy up, variety down, FD worse.
- 30k beats 40k at every guidance, so diffusion starts to overfit 2.7k images by 40k.
- Per class, diffusion was better at daisies (FD 103 vs 110; 82 at guidance 7) and far worse at sunflowers (243 vs 73).
- A GAN retrain from scratch scored 86.4% / FD 65.4 at 40k (best snapshot 25k: 90.9% / 52.1), so gaps of
  ~2 accuracy points or ~10 FD between runs are noise. The diffusion gap (~60 FD) is far outside that.

<div class="grid" markdown>

<figure markdown>
![GAN v3 at 40k](../assets/img/v3_grid_40k.png)
<figcaption>GAN v3, 40k steps (64 px).</figcaption>
</figure>

<figure markdown>
![Diffusion at 30k](../assets/img/diffusion_grid_30k.png)
<figcaption>Diffusion, 30k steps, guidance 3 (progress grid).</figcaption>
</figure>

</div>

!!! bug "A sampler bug that almost decided the comparison"
    The first diffusion evaluation used a per-pixel `clamp(-1, 1)` on the predicted x0 and scored 59% / FD 152:
    neon green, yellow and magenta flowers whose color depended on the noise, not the class. At the first DDIM step
    $1/\sqrt{\bar\alpha_t} \approx 316$, so small ε errors pushed every channel to ±1. Dynamic thresholding
    (Imagen) scales each image down instead of clipping each pixel; the model itself didn't change.

## Truncation (v3)

| | accuracy | variety | FD |
|---|---|---|---|
| no truncation | 87.9% | 0.99 | 52.9 |
| truncation 0.7 | 96.2% | 0.68 | 77.5 |

Truncation buys 8 points of accuracy for a third of the variety, and FD says it is worse overall.

## Best-of-N reranking

The judge alone picked badly: it is 99.9% sure a yellow blob is a daisy, because a classifier only answers
"which class" and its probabilities saturate (most candidates tie at 1.00). The app's score is

$$ s(x) = \log p_\text{judge}(y \mid x) + \frac{1}{5}\sum_{k=1}^{5} \cos\big(f(x), f(r_k)\big) - \lambda \cdot \text{lit\_border}(x) $$

where $r_k$ are the 5 nearest real training images of class $y$ in judge feature space. Over 16 seeds × 5 classes at
best-of-4, the similarity term changed 24 of 80 picks, nearly all from a blob or fragment to a clean flower. The
border penalty removed the grey-square samples: 0 of 100 picks at best-of-4. The GAN's own discriminator was tried
as the ranker and was worse: it ranked textured blobs as its most "real" daisies.
