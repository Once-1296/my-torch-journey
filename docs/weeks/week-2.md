# Week 2: saving models and a Tkinter app

Week 1's FashionMNIST MLP behind a GUI: draw a piece of clothing, the model classifies it. Each module grows the
same app.

## Module 1: "draw and classify"

**Files:** `week_2/module_1/app.py`, `model.py`

- A 280×280 Tkinter `Canvas` mirrored into a Pillow `Image` with `ImageDraw`, so strokes can be fed to the model.
- Classification: resize to 28×28, **invert** (the user draws black on white, FashionMNIST is white on black),
  `ToTensor`, `unsqueeze(0)` to add the batch dimension, `argmax` over the logits.
- The model trained at startup, every time the app opened.

## Module 2: save and load weights

**Files:** `constants.py`, `train_and_save.py`, `app.py`

- `torch.save(model.state_dict(), MODEL_FILE)`: save the **state dict, not the pickled model**, so the file
  doesn't depend on the class's import path.
- The app builds the architecture, calls `load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))` and
  `model.eval()` once at startup, and trains only if the file is missing.
- Paths resolved relative to the file (`Path(__file__).resolve().parent`), so scripts run from any directory.

## Module 3: a usable layout and top-3 predictions

- A 1000×800 drawing area with a sidebar (frames packed left/right).
- `softmax` over the logits and `torch.topk(probs, 3)`: the three most likely classes with their probabilities in
  a text panel, instead of a single message box.

## Module 4: an embedded probability chart

- A Matplotlib figure inside Tkinter with `FigureCanvasTkAgg`, redrawn as a bar chart of the top-3 probabilities on
  each classification (y-axis fixed to 0-1).

## Week 3 module 1: the same app with a CNN

Covered here because it reuses this app: the MLP is replaced by `Conv2d(1, 16, 3, padding=1) → ReLU →
MaxPool2d(2) → Flatten → Linear(16·14·14, 10)`, the first convolutional model.

## What the project got

The Pixel Flowers app is still Tkinter: load weights once at startup, keep inference off the UI path, show the
result as an image. The `constants.py` + `model.py` + `train_and_save.py` + `app.py` module pattern starts here.
