# Getting started

## Run the app (no Python needed)

Download the archive for your OS from the
[latest release](https://github.com/Once-1296/my-torch-journey/releases/latest).

=== "Linux"

    ```bash
    tar xzf PixelFlowers-linux-x86_64.tar.gz
    PixelFlowers/PixelFlowers            # run it
    PixelFlowers/install.sh              # optional: add it to the application menu (--remove undoes it)
    ```
    Built on Ubuntu 22.04 (glibc 2.35), so it runs on most current distributions. It ships as `.tar.gz`
    because zip archives lose the executable bit with some unzippers.

=== "Windows"

    Unzip `PixelFlowers-windows-x86_64.zip` and run `PixelFlowers\PixelFlowers.exe`.
    The build is unsigned, so SmartScreen asks once: **More info → Run anyway**.

=== "macOS"

    Unpack `PixelFlowers-macos-arm64.tar.gz` and open `PixelFlowers.app` with **right-click → Open** the first
    time (unsigned). Apple Silicon only; this build is best effort and only tested by CI.

Each build is ~110 MB and includes the ONNX weights. Everything runs on the CPU.

## Run from source

Tested with Python 3.12 on Arch Linux, RTX 4050 Laptop (6 GB VRAM), 32 GB RAM.

```bash
git clone https://github.com/Once-1296/my-torch-journey && cd my-torch-journey
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # True for training on the GPU
```

`tkinter` ships with Python (on Arch: `pacman -S tk` if it's missing).

The app itself only needs `pixel_flowers/requirements-app.txt` (numpy, Pillow, onnxruntime, sv-ttk) plus the
exported weights:

```bash
cd pixel_flowers
python export_onnx.py      # newest GAN + judge -> weights/ (needs trained checkpoints)
python app.py              # or ./launch.sh
```

Without trained checkpoints, take `weights/` from the
[`weights-v4` release](https://github.com/Once-1296/my-torch-journey/releases/tag/weights-v4)
(`pixel-flowers-weights.zip`) and unzip it into `pixel_flowers/weights/`.

## Data

`data/` and `outputs/` are gitignored. The flower photos go in `data/raw/<class>/*.jpg`, using the
[TensorFlow flowers dataset](https://www.tensorflow.org/datasets/catalog/tf_flowers) (~4.3k images, 5 classes,
CC BY 4.0). FashionMNIST and MNIST download automatically the first time a weekly module runs.

## Reproduce the shipped model

From inside `pixel_flowers/`, with the venv active:

```bash
(cd ../week_3/module_3 && python crossval_audit.py)       # once: the wrong-label list (~2 min)
systemd-inhibit --what=sleep:idle --why=preprocessing python -m preprocess.heads   # ~1 h, resumable
systemd-inhibit --what=sleep:idle --why=training python train.py                   # ~2 h 20 min, resumable
python train_judge.py                                      # ~1 min
python evaluate.py ../outputs/pixel_flowers/snapshots/ema_v4_step_*.pth
python export_onnx.py ../outputs/pixel_flowers/snapshots/ema_v4_step_025000.pth
```

!!! tip "Long runs on a laptop"
    Desktop environments suspend idle laptops mid-training. Prefix long jobs with
    `systemd-inhibit --what=sleep:idle` as above. `python train.py --status` prints step, it/s, ETA and the
    latest D gap from another terminal.

## Build the docs and the paper

```bash
pip install -r requirements-docs.txt
mkdocs serve                              # http://127.0.0.1:8000
python paper/make_figures.py              # charts + images (needs outputs/ from training)
(cd paper && latexmk -pdf pixel-flowers-paper.tex)
```
