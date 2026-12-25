# my-torch-journey

Learning PyTorch from scratch, one module at a time, while building a real project alongside it:
**[pixel_flowers](pixel_flowers/)**, a desktop app that generates pixel-art flowers for a chosen class
(daisy, dandelion, rose, sunflower, tulip).

The weekly modules (weeks 1-5) are small, self-contained experiments, each teaching a piece the project
needed. They're finished: all new work goes straight into `pixel_flowers/`, which now ships as a standalone
desktop app for Linux and Windows (no Python or torch needed to run it, see its README).

- **Docs site:** [once-1296.github.io/my-torch-journey](https://once-1296.github.io/my-torch-journey/): features,
  architecture, results, known limitations, and every weekly module (source in `docs/`, `mkdocs serve` to preview)
- **Paper:** [`paper/pixel-flowers-paper.pdf`](paper/pixel-flowers-paper.pdf): architecture, diagrams, results and
  conclusions (LaTeX source and figure script in `paper/`)
- **Resume snippet:** [`RESUME.md`](RESUME.md)

## Setup

Tested with Python 3.12 on Arch Linux, RTX 4050 Laptop (6 GB VRAM), 32 GB RAM.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

`tkinter` comes with Python (on Arch: `pacman -S tk` if it's missing).

**Long training runs:** KDE will suspend the laptop mid-training (it just paused a run for an hour).
Prefix long jobs with `systemd-inhibit` to keep the machine awake while they run:

```bash
systemd-inhibit --what=sleep:idle --why="training" python train.py
```

### Data

`data/` and `outputs/` are gitignored. The flower photos go in `data/raw/<class>/*.jpg`, using the
[TensorFlow flowers dataset](https://www.tensorflow.org/datasets/catalog/tf_flowers)
(~4.3k images, 5 classes). FashionMNIST/MNIST download automatically when a module first runs.

## Layout

```
week_1/          tensors, autograd, linear models, training loop basics
week_2/          FashionMNIST MLP + Tkinter "draw and classify" app, saving/loading weights
week_3/          CNNs, custom Datasets, transfer learning, regularization
week_4/          autoencoders, DCGAN, conditional GAN, GAN stabilization tricks
week_5/          diffusion: DDPM, class conditioning, classifier-free guidance, DDIM
pixel_flowers/   the project: preprocessing, models, training, app, packaging (see its README)
.github/         workflows: build + selftest the app (Linux, Windows, macOS), publish the docs site
docs/, mkdocs.yml the documentation site (MkDocs Material, deployed to GitHub Pages)
paper/           the research-style write-up: LaTeX source, figures, make_figures.py, the PDF
data/            datasets (not in git)
outputs/         checkpoints, training progress images (not in git)
```

Each module folder follows the same pattern: `model.py` (network + training loop),
`train_and_save.py` (trains and writes `model.pth`), `app.py` (GUI to try the model).

## Roadmap

✅ = done. The weekly modules are complete; each one lists what the project got out of it.

**Week 1–2: foundations** ✅
- Tensors, autograd, `nn.Module`, optimizers, `DataLoader`, saving/loading `state_dict`, Tkinter app

**Week 3: CNNs and real image data**
- ✅ module_1: Conv/Pool layers on FashionMNIST
- ✅ module_2: custom `Dataset`, transforms and augmentation, train/val split, using the flower photos
  → *project: proper data loading*
- ✅ module_3: transfer learning (fine-tune a pretrained ResNet18) as a flower classifier
  → *project: tool to throw out junk images, and to check whether a generated "rose" is a rose*
- ✅ module_4: BatchNorm, Dropout, overfitting, plotting train/val curves
  → *project: knowing when the training curves are lying to you*

**Week 4: generating images**
- ✅ module_1: convolutional autoencoder on FashionMNIST (`ConvTranspose2d` vs `Upsample + Conv`,
  checkerboard artifacts) → *project: the generator's decoder half*
- ✅ module_2: DCGAN on MNIST, the simplest GAN that works → *project: a training loop that's known to work*
- ✅ module_3: conditional GAN on FashionMNIST (class embeddings) → *project: "generate a tulip"*
- ✅ module_4: making GANs stable: hinge loss, spectral norm, DiffAugment, EMA generator, D/G learning rates
  → *project: training on a small dataset*

**Week 5: diffusion (fallback if the GAN won't cooperate, and worth learning anyway)**
- ✅ module_1: DDPM with a small U-Net on MNIST → *project: a generator whose loss you can trust*
- ✅ module_2: class-conditional diffusion with classifier-free guidance and DDIM on FashionMNIST, compared
  with the week 4 GANs using the same judge → *project: alternative generator, "Quality ↔ Variety" dial*

**Project milestones**: see [pixel_flowers/README.md](pixel_flowers/README.md#plan).
