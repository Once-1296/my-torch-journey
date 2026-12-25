# Packaging & CI

## Goal

A desktop app anyone can unzip and run, on Linux, Windows and macOS, without Python, CUDA or a GPU.

## No torch in the app

| dependency | size | replaced by |
|---|---|---|
| torch + CUDA | ~4 GB in a bundle | **onnxruntime** (CPU provider) |
| OpenCV | ~170 MB wheel, half the build | `imageops.py`: the handful of operations needed, in numpy + Pillow |
| scipy | | numpy |

The app depends on numpy, Pillow, onnxruntime and sv-ttk only. Built archives are ~110 MB.

## ONNX export (`export_onnx.py`)

- Generator (EMA weights) and judge exported at **opset 17**, checked against torch on the same inputs (max abs diff ~1e-5; export fails above 1e-3).
- `meta.json` records the architecture, step, size, noise dimension and classes; `real_features.npz` holds the judge
  features of the training images for best-of-N.
- Noise comes from numpy, so the same seed gives the same flower on every OS (seeds changed once, in v4, when the
  noise moved from torch to numpy).
- CPU timings (v4, 16-thread laptop CPU): 144 heads in ~0.8 s, judged in ~1.1 s; a single flower at best-of-4 in ~0.16 s.

Why this avoided the usual cross-OS onnxruntime trouble: only the CPU package (`onnxruntime`, never
`onnxruntime-gpu` beside it), only the CPU execution provider, opset 17, pinned versions, and every build run on its
own OS before publishing.

## PyInstaller build (`build_app.py`)

```bash
python -m venv /tmp/build && /tmp/build/bin/pip install -r requirements-build.txt   # clean: no torch
/tmp/build/bin/python build_app.py    # dist/PixelFlowers/ + an archive for this OS
```

- One-directory (`--onedir`), windowed build; each OS is built on that OS (PyInstaller can't cross-compile).
- **Selftest of the built executable** before archiving: every scene, a wind GIF, and a themed Tk window with an
  image. That last check exists because a build once passed everything else and showed an empty window: Pillow's
  Tk bridge (`PIL._tkinter_finder`) is imported lazily, PyInstaller missed it, and it's now a hidden import.
- On Linux the build prunes shared libraries nothing links to (a distro Python's Tcl drags in Graphviz plugins and
  ~60 MB of codecs) and strips symbols.
- A windowed Windows build has no stdout, and an uncaught exception there opens a message box that would hang CI,
  so `--selftest` logs to a file and always exits with a code.

## GitHub Actions (`.github/workflows/build-app.yml`)

```mermaid
flowchart LR
    T["tag v* / manual run"] --> W["download weights<br/>(release weights-v4)"]
    W --> L["ubuntu-22.04<br/>build + selftest under xvfb"]
    W --> Wi["windows-latest<br/>build + selftest"]
    W --> M["macos-latest<br/>build + selftest (best effort)"]
    L --> R["attach archives<br/>to the release"]
    Wi --> R
    M --> R
```

Ubuntu 22.04 is used for its older glibc, so the Linux build runs on more distributions. The weights are a release
asset rather than a git file: `python build_app.py --pack-weights` makes `pixel-flowers-weights.zip`.

## Documentation site (`.github/workflows/docs.yml`)

Builds this site with MkDocs Material on every push to `main` that touches `docs/`, `mkdocs.yml` or `paper/`, and
deploys it to GitHub Pages.
