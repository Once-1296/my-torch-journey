# my-torch-journey

Learning PyTorch from scratch, one module at a time, while building a real project alongside it:
**Pixel Flowers**, a desktop app that generates pixel-art flowers, bouquets and wind-swept flower fields
with a class-conditional GAN.

![A generated flower field on the meadow background](assets/img/app_field_wind.gif){ width="640" }

<div class="grid cards" markdown>

-   :material-download: **Use the app**

    Standalone builds for Linux, Windows and macOS: no Python or GPU needed.

    [:octicons-arrow-right-24: Getting started](getting-started.md)

-   :material-brain: **How it works**

    A 128 px GAN trained on 2,446 cut-out flower heads, exported to ONNX and run on the CPU.

    [:octicons-arrow-right-24: Architecture](pixel-flowers/architecture.md)

-   :material-chart-line: **Results**

    GAN vs diffusion, the v3 → v4 jump, and every number behind the choices.

    [:octicons-arrow-right-24: Evaluation](pixel-flowers/evaluation.md)

-   :material-school: **Weeks 1-5**

    The learning modules: tensors to DDIM, with the experiments and what each one taught.

    [:octicons-arrow-right-24: Weekly modules](weeks/index.md)

</div>

## At a glance

| area | detail |
|---|---|
| **Model** | Class-conditional GAN, 128×128, Upsample+Conv generator (5.5M params) with SAGAN self-attention; spectral-norm projection discriminator (7.0M) |
| **Training** | Hinge loss, TTUR (D 4e-4 / G 1e-4), DiffAugment, EMA generator, mode-seeking loss, bf16 autocast. 80k steps in 2 h 15 min on an RTX 4050 (6 GB) |
| **Data** | tf_flowers (4,317 photos, 5 classes) → OWLv2 head detection → rembg cut-out → CLIP filter → **2,446 single flower heads** |
| **Quality** | Fréchet distance **25.5** (v3: 54.9), judge accuracy **93.3%** (real images: 94.5%) on the shipped 25k snapshot |
| **Beat** | A class-conditional DDPM/DDIM with classifier-free guidance trained on the same data and budget (FD 111.9 vs 52.9) |
| **App** | Tkinter + sv-ttk, onnxruntime on the CPU, numpy + Pillow only; best-of-N reranking, Lab-palette pixelation, scenes, wind animation, GIF export |
| **Shipping** | PyInstaller builds (~110 MB) for 3 OSes, built and self-tested in GitHub Actions on every tag |

## What the app makes

<figure markdown>
![Five generated flowers: daisy, dandelion, rose, sunflower, tulip](assets/img/app_singles.png){ width="640" }
<figcaption>Single flowers, one per class (seed 3, best of 4, 32-pixel grid).</figcaption>
</figure>

<div class="grid" markdown>

![A mixed bouquet on the village background](assets/img/app_bouquet.png)

![A sunflower field at sunset](assets/img/app_field_sunflower.png)

</div>

## The project in one paragraph

The first two GANs (v1, v2) produced a "mesh of colors". The weekly modules were written to fix that, one
missing piece at a time: real-image data loading, a classifier to audit the dataset, a GAN training loop known
to work, conditioning, the small-data stabilisation tricks, and diffusion as a fallback. v3 brought those
together at 64 px; a head-level dataset and a deeper 128 px generator (v4) halved the Fréchet distance. Diffusion
was trained under identical conditions and lost. The app was then made standalone: no torch, no OpenCV, ONNX on
the CPU, and the same seed gives the same flower on every machine.

## Other material

- **[Research-style paper (PDF)](paper.md)**: architecture, diagrams, results and conclusions in one document.
- **[Known limitations](limitations.md)**: what doesn't work yet, and why.
- **[Resume snippet](https://github.com/Once-1296/my-torch-journey/blob/main/RESUME.md)**: the project summarised for a CV.
