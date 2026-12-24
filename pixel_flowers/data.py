"""The training images as one tensor, for train.py, train_judge.py, evaluate.py and quality.py.

    x, y = load_dataset(device)                 # v4 heads at 64px, floats in [-1, 1]
    x, y = load_dataset(device, size=128, uint8=True)   # what train.py uses for the 128px GAN

dataset "v4": the flower heads from preprocess/heads.py that CLIP scored >= MIN_SINGLE_SCORE.
dataset "v3": every image from preprocess/clean.py (one cut-out per photo, clusters included).
"""
import csv

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from config import CLASSES, HEADS_CSV, IMAGE_SIZE, MIN_SINGLE_SCORE, PROCESSED_DIR

DEFAULT_DATASET = "v4" if HEADS_CSV.exists() else "v3"


def dataset_paths(dataset=DEFAULT_DATASET):
    """[(path, class index)], sorted, so the order (and judge_split) is the same every run."""
    if dataset == "v3":
        return [(p, label) for label, c in enumerate(CLASSES) for p in sorted((PROCESSED_DIR / c).glob("*.png"))]
    with open(HEADS_CSV) as f:
        rows = [r for r in csv.DictReader(f) if float(r["single"]) >= MIN_SINGLE_SCORE]
    return sorted((r["path"], CLASSES.index(r["cls"])) for r in rows)


def load_dataset(device, size=IMAGE_SIZE, dataset=DEFAULT_DATASET, uint8=False):
    """All images as one tensor on `device` [N, 3, size, size] + labels [N].
    uint8=True keeps [0, 255] bytes (4x less memory; convert per batch with to_float)."""
    images, labels = [], []
    for path, label in dataset_paths(dataset):
        img = Image.open(path).convert("RGB")
        if img.size != (size, size):
            img = img.resize((size, size), Image.Resampling.LANCZOS)
        images.append(pil_to_tensor(img))
        labels.append(label)
    x = torch.stack(images).to(device)
    return (x if uint8 else to_float(x)), torch.tensor(labels, device=device)


def to_float(x):
    """uint8 [0, 255] -> float [-1, 1]"""
    return x.float().div(127.5).sub(1)
