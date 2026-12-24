"""Export the trained generator and judge to ONNX for the app (runtime.py), so the app runs without torch.

    python export_onnx.py                    # newest GAN (v4 if trained, else v3) + judge -> pixel_flowers/weights/
    python export_onnx.py ../outputs/pixel_flowers/snapshots/ema_v4_step_045000.pth   # a specific snapshot

Writes to weights/:
    generator.onnx       (noise [N, 128], label [N]) -> image [N, 3, S, S] in [-1, 1]
    judge.onnx           image [N, 3, S, S] -> (features [N, 512], logits [N, 5]); the resize to 64 -> 224
                         and the ImageNet normalization are inside the graph, so the app just passes images
    real_features.npz    judge features of the training images (for best-of-N realism), float16
    meta.json            arch, step, image size, noise size, class names

Every export is checked: the ONNX outputs are compared with torch's on random inputs.
Needs torch and onnx (dev only; the app needs neither).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CLASSES, IMAGE_SIZE, NOISE_DIM
from quality import MEAN, STD, FlowerJudge
from sample import default_checkpoint, load_generator

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
OPSET = 17


class ExportGenerator(nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.gen = gen

    def forward(self, noise, label):
        return self.gen(noise, label).clamp(-1, 1)


class ExportJudge(nn.Module):
    """quality.FlowerJudge.features + logits, with its preprocessing written with export-friendly ops:
    the 'area' shrink to 64px is an average pool (exact for 128 -> 64)."""
    def __init__(self, model, size):
        super().__init__()
        self.model, self.pool = model, size // IMAGE_SIZE
        self.register_buffer("mean", MEAN.clone())
        self.register_buffer("std", STD.clone())

    def forward(self, images):
        x = (images + 1) / 2
        if self.pool > 1:
            x = F.avg_pool2d(x, self.pool)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        feats = m.avgpool(m.layer4(m.layer3(m.layer2(m.layer1(x))))).flatten(1)
        return feats, m.fc(feats)


def export(module, args, path, inputs, outputs):
    torch.onnx.export(module, args, str(path), input_names=inputs, output_names=outputs, opset_version=OPSET,
                      dynamic_axes={name: {0: "n"} for name in inputs + outputs}, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = module(*args)
    expected = expected if isinstance(expected, tuple) else (expected,)
    got = session.run(None, {name: a.numpy() for name, a in zip(inputs, args)})
    diff = max(float(np.abs(e.numpy() - g).max()) for e, g in zip(expected, got))
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, max |onnx - torch| = {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit(f"{path.name} doesn't match torch, not exporting")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?", type=Path, default=None)
    args = parser.parse_args()
    cpu = torch.device("cpu")
    WEIGHTS_DIR.mkdir(exist_ok=True)

    path = args.checkpoint or default_checkpoint()
    gen, step = load_generator(cpu, path)
    arch = torch.load(path, map_location=cpu).get("arch", "v3")
    size = gen(torch.randn(2, NOISE_DIM), torch.tensor([0, 1])).shape[-1]
    print(f"generator: {path.name} ({arch}, step {step}, {size}px)")
    noise, labels = torch.randn(4, NOISE_DIM), torch.tensor([0, 1, 3, 4])
    export(ExportGenerator(gen).eval(), (noise, labels), WEIGHTS_DIR / "generator.onnx", ["noise", "label"], ["image"])

    judge = FlowerJudge(cpu)
    meta = dict(arch=arch, step=step, size=size, noise_dim=NOISE_DIM, classes=CLASSES, judge=judge.model is not None)
    if judge.model is not None:
        images = torch.rand(4, 3, size, size) * 2 - 1
        export(ExportJudge(judge.model, size).eval(), (images,), WEIGHTS_DIR / "judge.onnx", ["image"], ["features", "logits"])
        feats, real_labels = judge.real_features()
        np.savez_compressed(WEIGHTS_DIR / "real_features.npz", features=feats.cpu().numpy().astype(np.float16),
                            labels=real_labels.cpu().numpy().astype(np.int8))
    else:
        print("no judge (run train_judge.py): the app will generate without best-of-N")
    (WEIGHTS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {WEIGHTS_DIR}")


if __name__ == "__main__":
    main()
