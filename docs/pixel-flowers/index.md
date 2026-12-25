# Pixel Flowers

Pixel Flowers generates a flower head for a chosen class with a GAN, converts it to pixel art with a
non-learned pipeline, and composes single flowers, bouquets and animated fields from those sprites.

```mermaid
flowchart LR
    subgraph offline["Offline (PyTorch, GPU)"]
        A[tf_flowers<br/>4,317 photos] --> B[audit + OWLv2 heads<br/>rembg + CLIP]
        B --> C[2,446 heads<br/>128 px on black]
        C --> D[GAN training<br/>80k steps, bf16]
        C --> J[judge: ResNet18<br/>94.5% held-out]
        D --> E[EMA snapshots<br/>evaluate.py]
        J --> E
        E --> F[export_onnx.py<br/>opset 17]
    end
    subgraph app["Desktop app (CPU, no torch)"]
        F --> G[onnxruntime<br/>generator + judge]
        G --> H[best-of-N rerank]
        H --> I[pixelate.py<br/>Lab palette, petal lines]
        I --> K[scenes.py<br/>single / bouquet / field + wind]
        K --> L[PNG / GIF]
    end
```

| page | what it covers |
|---|---|
| [Architecture](architecture.md) | the generator, discriminator, judge and diffusion U-Net, layer by layer |
| [Data pipeline](data.md) | from 4,317 photos to 2,446 single-head cut-outs, and why v3's data made "a rose = a red clump" |
| [Training](training.md) | the loss, the tricks, the schedule, and the pilots that failed first |
| [Evaluation & results](evaluation.md) | accuracy / variety / FD, GAN vs diffusion, v3 vs v4 |
| [Pixelation & scenes](rendering.md) | turning a smooth 128 px head into a sprite; building fields and bouquets |
| [Packaging & CI](packaging.md) | ONNX export, no-torch runtime, PyInstaller, GitHub Actions |
| [Version history](history.md) | v1 → v4, what broke and what fixed it |

## Source layout

```
pixel_flowers/
  config.py                  paths, class names, thresholds, image sizes
  preprocess/                detect_objects.py, clean.py (v3) and heads.py (v4)
  data.py                    the training images as one GPU tensor
  models/                    generator.py, discriminator.py (v3), gan128.py (v4), unet.py (diffusion)
  train.py                   GAN training (v4 default, --v3), resumable, EMA snapshots
  gan_tricks.py              hinge loss, DiffAugment, EMA
  diffusion.py, train_diffusion.py
  train_judge.py, quality.py, evaluate.py, generators.py, sample.py
  export_onnx.py             generator + judge -> weights/*.onnx, checked against torch
  app.py, runtime.py, pixelate.py, scenes.py, backgrounds.py, imageops.py   the app (no torch)
  build_app.py               PyInstaller build + selftest
  archive/v1, archive/v2     earlier attempts
```
