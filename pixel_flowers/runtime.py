"""The app's model runtime: ONNX generator + judge on the CPU, numpy only (no torch).

    model = FlowerModel()                                  # loads weights/ (export_onnx.py writes it)
    heads = model.heads([2, 2, 4], seed=7, best_of=4)      # 3 smooth PIL flower heads: rose, rose, tulip

Same seed -> same flowers on every machine: the noise comes from numpy's generator (PCG64), which is
the same everywhere, and the CPU execution provider is the only one used (GPU providers are where
onnxruntime's Windows/Linux differences live, and a 0.1 s model doesn't need them).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

NEAREST = 5  # best-of-N realism: mean similarity to the 5 nearest real flowers of the class (see quality.py)
BORDER_PENALTY = 2.0  # best-of-N: score minus this x the share of the image border that isn't black


def weights_dir():
    """$PIXEL_FLOWERS_WEIGHTS, else weights/ inside the PyInstaller bundle, else next to this file."""
    if os.environ.get("PIXEL_FLOWERS_WEIGHTS"):
        return Path(os.environ["PIXEL_FLOWERS_WEIGHTS"])
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "weights"
    return Path(__file__).resolve().parent / "weights"


def session(path):
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def softmax_log(logits):
    logits = logits - logits.max(1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(1, keepdims=True))


def lit_border(images):
    """[N, 3, S, S] in [-1, 1] -> share of the 4-px border that isn't background-dark, per image. Real
    training heads are always on black; the GAN sometimes draws a grey square behind the flower."""
    pixels = (images + 1) * 127.5
    border = np.concatenate([pixels[:, :, :4].reshape(len(images), 3, -1), pixels[:, :, -4:].reshape(len(images), 3, -1),
                             pixels[:, :, :, :4].reshape(len(images), 3, -1), pixels[:, :, :, -4:].reshape(len(images), 3, -1)], 2)
    return (border.max(axis=1) > 24).mean(axis=1)


class FlowerModel:
    def __init__(self, directory=None):
        d = Path(directory or weights_dir())
        if not (d / "generator.onnx").exists():
            raise FileNotFoundError(f"No generator.onnx in {d}: run export_onnx.py first")
        self.meta = json.loads((d / "meta.json").read_text())
        self.classes, self.size, self.noise_dim = self.meta["classes"], self.meta["size"], self.meta["noise_dim"]
        self.generator = session(d / "generator.onnx")
        self.judge = session(d / "judge.onnx") if (d / "judge.onnx").exists() else None
        if self.judge is not None:
            real = np.load(d / "real_features.npz")
            self.real_features = real["features"].astype(np.float32)
            self.real_labels = real["labels"].astype(np.int64)

    def noise(self, n, seed, truncation=None):
        """Standard normal [n, noise_dim]. With truncation t, values outside [-t, t] are redrawn
        (BigGAN's truncation trick: fewer broken flowers, less variety)."""
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, self.noise_dim), dtype=np.float32)
        if truncation:
            bad = np.abs(z) > truncation
            while bad.any():
                z[bad] = rng.standard_normal(bad.sum(), dtype=np.float32)
                bad = np.abs(z) > truncation
        return z

    def generate(self, labels, noise, chunk=64):
        """labels [N] class indices, noise [N, noise_dim] -> float32 images [N, 3, S, S] in [-1, 1]."""
        labels = np.asarray(labels, np.int64)
        out = [self.generator.run(None, {"noise": noise[i:i + chunk], "label": labels[i:i + chunk]})[0]
               for i in range(0, len(labels), chunk)]
        return np.concatenate(out)

    def quality_scores(self, images, labels, chunk=64):
        """log P(requested class) + mean cosine similarity to the nearest real flowers of that class
        (quality.py has the reasoning). Higher = better."""
        labels = np.asarray(labels, np.int64)
        scores = []
        for i in range(0, len(labels), chunk):
            feats, logits = self.judge.run(None, {"image": images[i:i + chunk]})
            lab = labels[i:i + chunk]
            logp = softmax_log(logits)[np.arange(len(lab)), lab]
            feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
            sims = feats @ self.real_features.T
            sims[self.real_labels[None] != lab[:, None]] = -1
            top = -np.sort(-sims, axis=1)[:, :NEAREST]
            scores.append(logp + top.mean(1) - BORDER_PENALTY * lit_border(images[i:i + chunk]))
        return np.concatenate(scores)

    def heads(self, labels, seed, best_of=4, truncation=None):
        """One flower per label; each gets `best_of` candidates and the judge keeps the best.
        Returns smooth PIL RGB images (S x S)."""
        n = len(labels)
        k = best_of if self.judge is not None else 1
        cand_labels = np.repeat(np.asarray(labels, np.int64), k)
        images = self.generate(cand_labels, self.noise(n * k, seed, truncation))
        if k > 1:
            best = self.quality_scores(images, cand_labels).reshape(n, k).argmax(1)
            images = images.reshape(n, k, *images.shape[1:])[np.arange(n), best]
        pixels = ((images.transpose(0, 2, 3, 1) + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
        return [Image.fromarray(p) for p in pixels]
