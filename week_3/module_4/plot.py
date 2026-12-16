"""Plot train vs val curves from history.json (run on its own to re-plot without training)."""
import json

import matplotlib.pyplot as plt

from constants import OUTPUT_DIR, HISTORY_FILE


def plot_history(history):
    fig, axes = plt.subplots(2, len(history), figsize=(4 * len(history), 7), squeeze=False, sharey="row")

    for col, (name, epochs) in enumerate(history.items()):
        x = range(1, len(epochs) + 1)
        for row, metric in enumerate(["loss", "acc"]):
            ax = axes[row][col]
            ax.plot(x, [e[f"train_{metric}"] for e in epochs], label="train")
            ax.plot(x, [e[f"val_{metric}"] for e in epochs], label="val")
            ax.set_xlabel("epoch")
            ax.set_ylabel(metric)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(name)
                ax.legend()

        best = max(e["val_acc"] for e in epochs)
        print(f"{name:18s} best val acc {best:.1f}% | final train {epochs[-1]['train_acc']:.1f}% "
              f"val {epochs[-1]['val_acc']:.1f}%")

    plt.tight_layout()
    out = OUTPUT_DIR / "curves.png"
    plt.savefig(out)
    print(f"Saved {out}")
    plt.show()


if __name__ == "__main__":
    plot_history(json.loads(HISTORY_FILE.read_text()))
