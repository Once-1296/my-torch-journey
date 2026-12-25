# Architecture

Four networks are involved. Only two of them ship in the app (the generator and the judge, as ONNX).

| network | role | params | ships |
|---|---|---|---|
| `Generator128` | (noise, class) → 128×128 RGB head | 5.54 M | yes (22 MB ONNX) |
| `Discriminator128` | real/fake score, class-aware | 6.97 M | no |
| Judge (ResNet18) | classifier for evaluation and best-of-N | 11.2 M | yes (45 MB ONNX) |
| `FlowerUNet` | class-conditional diffusion, 64 px | 11.5 M | no (lost to the GAN) |

## Generator (v4)

```mermaid
flowchart TB
    z["z ~ N(0, I), 128"] --> cat(("concat"))
    y["class y"] --> emb["Embedding(5, 64)"] --> cat
    cat --> fc["Linear 192 → 512·4·4<br/>BatchNorm1d, ReLU"]
    fc --> r["reshape 512 × 4 × 4"]
    r --> u1["up_block 512→512 (8×8)"]
    u1 --> u2["up_block 512→256 (16×16)"]
    u2 --> u3["up_block 256→128 (32×32)"]
    u3 --> sa["Self-attention (SAGAN), γ = 0 at init"]
    sa --> u4["up_block 128→64 (64×64)"]
    u4 --> u5["up_block 64→32 (128×128)"]
    u5 --> out["Conv 3×3 → 3, Tanh"]
```

`up_block` = nearest `Upsample(×2)` → `Conv2d 3×3` → `BatchNorm2d` → `ReLU`. Upsample + Conv instead of
`ConvTranspose2d` avoids checkerboard artifacts on smooth color gradients ([week 4, module 1](../weeks/week-4.md#module-1-convolutional-autoencoder)).

**Self-attention** at 32×32: a 3×3 conv only sees its neighbours; attention lets a petal on one side "see" the
opposite petal, which radial symmetry and rose spirals need. Keys and values are max-pooled to half resolution
(4× cheaper). The output is `x + γ · attention(x)` with γ initialised to 0, so training starts as exactly the
v3 recipe, which was known to train on this data.

## Discriminator (v4)

A **projection discriminator** with **spectral norm** on every layer:

$$ D(x, y) = \underbrace{w^\top h(x)}_{\text{realness}} + \underbrace{\langle e_y, h(x) \rangle}_{\text{class match}}, \qquad h(x) = \sum_{i,j} \phi(x)_{:,i,j} $$

`φ`: five stride-2 4×4 convs (3→64→128→256→512→512, 128 → 4 px) with LeakyReLU(0.2), self-attention at 32×32.
Spectral norm bounds each layer's Lipschitz constant, so D can't turn into a cliff with useless gradients; the
projection term replaced v2's "label as an extra input channel".

## Judge

ImageNet ResNet18, new 5-way head, fine-tuned on the same cut-outs the GAN learns from (8 epochs, Adam 3e-4,
20% fixed hold-out). **94.5% held-out accuracy** on the v4 heads. Its 512-dim penultimate features are the space
for the variety and Fréchet-distance metrics and for best-of-N similarity.

!!! note "Why a new judge"
    The week 3 classifier (93% on full photos) scored **31%** on 64 px cut-outs on black: it called nearly
    everything a tulip. A judge has to be trained on the kind of image it judges.

## Diffusion U-Net (the comparison model)

Week 5's U-Net scaled up: four resolutions (64 → 32 → 16 → 8), base 32 channels with multipliers (1, 4, 4, 8),
ResBlocks with GroupNorm + SiLU + dropout 0.1, multi-head self-attention at 16×16, sinusoidal time embedding
**plus** a class embedding (index 5 = "no label", for classifier-free guidance). Cosine noise schedule, T = 1000,
DDIM sampling with 50 steps and dynamic thresholding.

## v3 (64 px) for reference

The same design one stage shallower: `FlowerGenerator` (3.16 M) with four up-blocks and no attention, and
`FlowerDiscriminator` (2.76 M) with four stride-2 convs.

## What was tried and dropped

A **BigGAN-style generator** (residual blocks, conditional BatchNorm fed by noise + label) collapsed in all
three 600-3,000-step pilots: D(real) = D(fake) to three decimals, D loss exactly 2.0, one blob per class whatever
the noise. It was the generator: the same D separated real from fake within 100 steps on its own, and the plain
generator above kept a healthy D gap with it. `train.py` now warns when it detects that signature.
