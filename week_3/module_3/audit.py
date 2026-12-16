"""Use the trained classifier to find suspicious images in the dataset.

Writes outputs/week_3_module_3/audit.csv (every image, worst first) and one contact
sheet per class showing the images the model trusts least.
Only the val-split flags are trustworthy here, see crossval_audit.py for the honest version.
"""
import csv

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from constants import RAW_DIR, OUTPUT_DIR, MODEL_FILE, IMG_SIZE, BATCH_SIZE, NUM_WORKERS, LOW_CONFIDENCE
from dataset import CLASSES, list_images, train_val_split, make_transform, FlowerDataset
from training import get_device
from model import build_model

SHEET_SIZE = 30  # images per contact sheet


@torch.no_grad()
def predict_all(model, samples, device):
    """Return softmax probabilities for every sample, shape [N, num_classes]."""
    loader = DataLoader(FlowerDataset(samples, make_transform(IMG_SIZE, augment=False)),
                        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    probs = []
    for x_batch, _ in loader:
        probs.append(F.softmax(model(x_batch.to(device)), dim=1).cpu())
    return torch.cat(probs)


def save_contact_sheet(rows, class_name, path):
    cols = 6
    fig, axes = plt.subplots((len(rows) + cols - 1) // cols, cols, figsize=(cols * 2.5, 13), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        ax.imshow(plt.imread(row["path"]))
        ax.set_title(f"{row['predicted']} {row['pred_conf']:.2f}\n{row['split']}: {row['file']}", fontsize=7)
    fig.suptitle(f"{class_name}: least confident images (title = model's guess)")
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


def write_report(samples, probs, splits, name):
    """samples: [(path, label)], probs: [N, num_classes], splits: path -> str shown on the sheets.
    Writes <name>.csv (worst first) and <name>_<class>.png contact sheets to OUTPUT_DIR."""
    rows = []
    for (path, label), p in zip(samples, probs):
        pred = p.argmax().item()
        rows.append(dict(
            path=str(path), file=path.name, label=CLASSES[label], predicted=CLASSES[pred],
            true_conf=p[label].item(), pred_conf=p[pred].item(), split=splits[path],
        ))
    rows.sort(key=lambda r: r["true_conf"])  # most suspicious first

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    flagged = [r for r in rows if r["true_conf"] < LOW_CONFIDENCE]
    print(f"{len(flagged)}/{len(rows)} images have true-label confidence < {LOW_CONFIDENCE}")
    for class_name in CLASSES:
        class_rows = [r for r in rows if r["label"] == class_name]
        n_flagged = sum(1 for r in class_rows if r["true_conf"] < LOW_CONFIDENCE)
        save_contact_sheet(class_rows[:SHEET_SIZE], class_name, OUTPUT_DIR / f"{name}_{class_name}.png")
        print(f"  {class_name:10s} {n_flagged:4d} flagged")
    print(f"CSV and contact sheets saved to {OUTPUT_DIR}")


def main():
    if not MODEL_FILE.exists():
        raise SystemExit(f"{MODEL_FILE} not found, run train_and_save.py first")
    device = get_device()
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    model.eval()

    samples = list_images(RAW_DIR)
    _, val = train_val_split(samples)
    val_paths = {path for path, _ in val}
    splits = {path: "val" if path in val_paths else "train" for path, _ in samples}

    write_report(samples, predict_all(model, samples, device), splits, "audit")


if __name__ == "__main__":
    main()
