"""Figures for the paper (paper/figures/*.pdf, vector) and the docs site (docs/assets/img/*.png).

    python paper/make_figures.py      # from the repo root, with the venv active

Charts are drawn from outputs/pixel_flowers/eval.csv and train_v4.log; images are copied (and shrunk)
from outputs/, which is gitignored, so this only runs on the machine that trained the models.
The app renders (singles, bouquet, field) come from pixel_flowers' ONNX runtime, see render_scenes().
"""
import csv
import re
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
PF = OUT / "pixel_flowers"
FIG = ROOT / "paper" / "figures"
IMG = ROOT / "docs" / "assets" / "img"
CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]

# reference categorical palette (dataviz skill), slots 1-3, validated light mode
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(IMG / f"{name}.png", dpi=170)
    plt.close(fig)


def eval_rows():
    with open(PF / "eval.csv") as f:
        return list(csv.DictReader(f))


def fd_over_training(rows):
    """FD and judge accuracy of the EMA snapshots along training: v4 (128px heads) and the v3 retrain."""
    v4 = sorted((int(r["step"]), float(r["fd"]), float(r["acc"])) for r in rows
                if r["checkpoint"].startswith("ema_v4_step") and r["seed"] == "0")
    v3 = sorted((int(r["step"]), float(r["fd"]), float(r["acc"])) for r in rows
                if r["checkpoint"].startswith("ema_step") and r["dataset"] == "v3")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.6))
    for series, color, label in [(v3, ORANGE, "v3 retrain (64 px; v3 data + judge)"), (v4, BLUE, "v4 (128 px; v4 heads + judge)")]:
        steps = [s / 1000 for s, _, _ in series]
        a.plot(steps, [f for _, f, _ in series], color=color, marker="o", ms=4, label=label)
        b.plot(steps, [c for _, _, c in series], color=color, marker="o", ms=4, label=label)
    a.text(26, 6, "shipped: 25k, FD 25.5", fontsize=7.5, color=INK)
    a.set(xlabel="training step (thousands)", ylabel="Fréchet distance (lower is better)", ylim=(0, 260))
    b.set(xlabel="training step (thousands)", ylabel="judge accuracy (%)", ylim=(50, 100))
    a.legend(loc="upper right", fontsize=8)
    a.set_title("Distribution distance", fontsize=9, color=INK, loc="left")
    b.set_title("Class recognisability", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "fd_over_training")


def gan_vs_diffusion(rows):
    """v3-data comparison at 40k-matched budgets: FD per configuration (horizontal bars)."""
    def find(ckpt, quality=""):
        r = next(r for r in rows if r["checkpoint"] == ckpt and r["quality"] == quality and r["dataset"] == "v3")
        return float(r["fd"]), float(r["acc"])
    configs = [("GAN v3, 40k", find("gan_checkpoint.pth"), BLUE),
               ("GAN v3, truncation 0.7", find("gan_checkpoint.pth", "0.7"), BLUE),
               ("Diffusion 30k, w=3", find("diffusion_ema_step_030000.pth", "3.0"), ORANGE),
               ("Diffusion 30k, w=5", find("diffusion_ema_step_030000.pth", "5.0"), ORANGE),
               ("Diffusion 30k, w=7", find("diffusion_ema_step_030000.pth", "7.0"), ORANGE),
               ("Diffusion 40k, w=5", find("diffusion_ema_step_040000.pth", "5.0"), ORANGE)]
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    names = [c[0] for c in configs][::-1]
    for i, (name, (fd, acc), color) in enumerate(configs[::-1]):
        ax.barh(i, fd, color=color, height=0.6)
        ax.text(fd + 2, i, f"FD {fd:.1f}  ·  acc {acc:.1f}%", va="center", fontsize=6.5, color=INK)
    ax.axvline(8.9, color=INK2, lw=1, ls="--")
    ax.text(10, -0.75, "real-vs-real floor 8.9", fontsize=7, color=INK2)
    ax.set_yticks(range(len(configs)), names)
    ax.set(xlabel="FD in judge feature space (lower is better)", xlim=(0, 215), ylim=(-0.9, len(configs) - 0.5))
    ax.grid(axis="y", visible=False)
    save(fig, "gan_vs_diffusion")


def per_class(rows):
    """Per-class FD: v3 GAN vs the shipped v4 snapshot, both measured on the v4 heads."""
    v3 = next(r for r in rows if r["checkpoint"] == "gan_checkpoint.pth" and r["dataset"] == "v4")
    v4 = next(r for r in rows if r["checkpoint"] == "ema_v4_step_025000.pth" and r["seed"] == "0")
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    w = 0.38
    for k, (r, color, label) in enumerate([(v3, ORANGE, "v3 GAN, 40k"), (v4, BLUE, "v4 GAN, 25k (shipped)")]):
        xs = [i + (k - 0.5) * (w + 0.02) for i in range(len(CLASSES))]
        vals = [float(r[f"{c}_fd"]) for c in CLASSES]
        ax.bar(xs, vals, width=w, color=color, label=label)
        for x, v in zip(xs, vals):
            ax.text(x, v + 3, f"{v:.0f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set(ylabel="per-class FD", ylim=(0, 180))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", fontsize=7, ncol=2, bbox_to_anchor=(0.5, 1.12))
    ax.set_xticks(range(len(CLASSES)), CLASSES, fontsize=7.5)
    save(fig, "per_class_fd")


def d_gap():
    """D(real) - D(fake) logit gap over the v4 run (moving average of the 100-step log lines)."""
    pat = re.compile(r"step (\d+)/\d+ .*D\(real\) ([+-][\d.]+)\s+D\(fake\) ([+-][\d.]+)")
    pts = [(int(m[1]), float(m[2]) - float(m[3]))
           for m in map(pat.search, (PF / "train_v4.log").read_text().splitlines()) if m]
    pts.sort()
    k = 20
    smooth = [(pts[i][0], sum(g for _, g in pts[i - k:i]) / k) for i in range(k, len(pts))]
    fig, ax = plt.subplots(figsize=(3.6, 2.0))
    ax.plot([s / 1000 for s, _ in pts], [g for _, g in pts], color=BLUE, alpha=0.18, lw=0.8)
    ax.plot([s / 1000 for s, _ in smooth], [g for _, g in smooth], color=BLUE)
    ax.axvline(25, color=INK2, lw=1, ls="--")
    ax.text(26, ax.get_ylim()[1] * 0.9, "shipped snapshot", fontsize=7.5, color=INK2)
    ax.set(xlabel="training step (thousands)", ylabel="D(real) − D(fake), logits")
    save(fig, "d_gap")


def shrink(src, dst, width=None):
    img = Image.open(src)
    if width and img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.Resampling.LANCZOS)
    img.convert("RGB").save(dst, optimize=True)


def copy_images():
    pairs = [
        (PF / "progress_v4" / "step_025000.png", "v4_grid_25k.png", 900),
        (PF / "progress" / "step_040000.png", "v3_grid_40k.png", 900),
        (PF / "diffusion_progress" / "step_030000.png", "diffusion_grid_30k.png", 900),
        (PF / "heads_sheets" / "rose_kept.png", "heads_rose_kept.png", 700),
        (PF / "heads_sheets" / "rose_rejected.png", "heads_rose_rejected.png", 700),
        (OUT / "week_3_module_2" / "augmentation.png", "w3m2_augmentation.png", 800),
        (OUT / "week_3_module_4" / "curves.png", "w3m4_curves.png", 1000),
        (OUT / "week_4_module_1" / "reconstructions.png", "w4m1_reconstructions.png", 700),
        (OUT / "week_4_module_2" / "epoch_015.png", "w4m2_epoch15.png", 500),
        (OUT / "week_4_module_3" / "epoch_020.png", "w4m3_epoch20.png", 500),
        (OUT / "week_4_module_4" / "curves.png", "w4m4_curves.png", 1000),
        (OUT / "week_4_module_4" / "samples_bce.png", "w4m4_samples_bce.png", 500),
        (OUT / "week_4_module_4" / "samples_hinge+sn+diffaug+ema.png", "w4m4_samples_best.png", 500),
        (OUT / "week_5_module_1" / "reverse.png", "w5m1_reverse.png", 900),
        (OUT / "week_5_module_2" / "samplers.png", "w5m2_samplers.png", 900),
        (OUT / "week_5_module_2" / "guidance_w3.png", "w5m2_guidance_w3.png", 500),
    ]
    for src, name, width in pairs:
        if src.exists():
            shrink(src, IMG / name, width)
            if name == "v4_grid_25k.png":  # the only raw grid the paper shows
                shutil.copy(IMG / name, FIG / name)
        else:
            print("missing:", src)


def render_scenes():
    """Single flowers, a bouquet and two fields from the shipped ONNX model (seeded, reproducible)."""
    sys.path.insert(0, str(ROOT / "pixel_flowers"))
    from runtime import FlowerModel
    from scenes import scene_labels, make_layout, SpriteBank, frames
    from backgrounds import finish, haze_color
    from app import save_gif

    model = FlowerModel()
    style = dict(colors=12, outline=True, sharpness=0.6, lines=0.4, flatten=0.4)
    up = lambda img, s: img.resize((img.width * s, img.height * s), Image.Resampling.NEAREST)
    bg = (24, 24, 32)
    strip = Image.new("RGB", (32 * 5 + 4 * 4, 32), bg)
    for i, c in enumerate(CLASSES):
        labels = scene_labels("single", [c])
        bank = SpriteBank(model.heads(labels, seed=3, best_of=4), style)
        sprite = finish(Image.fromarray(make_layout("single", labels, 3, grid=32).render(bank), "RGBA"), bg)
        strip.paste(sprite.convert("RGB"), (i * 36, 0))
    up(strip, 6).save(IMG / "app_singles.png")
    for scene, classes, picture, seed, name in [("bouquet", ["rose", "tulip", "daisy"], "village", 2, "app_bouquet"),
                                                ("field", CLASSES, "meadow", 1, "app_field"),
                                                ("field", ["sunflower"], "mountains_sunset", 4, "app_field_sunflower")]:
        labels = scene_labels(scene, classes)
        layout = make_layout(scene, labels, seed, horizon=0.42)
        bank = SpriteBank(model.heads(labels, seed=seed, best_of=4), style)
        haze = haze_color(picture, layout.size, layout.horizon) if layout.horizon else None
        if layout.animated:
            shots = [finish(Image.fromarray(f, "RGBA"), picture, layout.horizon) for f in frames(layout, bank, haze)]
            if name == "app_field":
                save_gif(shots, IMG / "app_field_wind.gif", 3)
            img = shots[0]
        else:
            img = finish(Image.fromarray(layout.render(bank), "RGBA"), picture, layout.horizon)
        up(img.convert("RGB"), 5).save(IMG / f"{name}.png")
    for name in ("app_singles", "app_bouquet", "app_field", "app_field_sunflower"):
        shutil.copy(IMG / f"{name}.png", FIG / f"{name}.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    rows = eval_rows()
    fd_over_training(rows)
    gan_vs_diffusion(rows)
    per_class(rows)
    d_gap()
    copy_images()
    render_scenes()
    print("figures in", FIG, "and", IMG)
