"""Plot judge accuracy and D's train-test gap per variant (run alone to re-plot)."""
import json

import matplotlib.pyplot as plt

from constants import OUTPUT_DIR, HISTORY_FILE


def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, points in history.items():
        steps = [p["step"] for p in points]
        ax1.plot(steps, [p["judge_acc"] for p in points], marker="o", ms=3, label=name)
        ax2.plot(steps, [p["d_gap"] for p in points], marker="o", ms=3, label=name)
        print(f"{name:24s} final judge acc {points[-1]['judge_acc']:5.1f}% | best {max(p['judge_acc'] for p in points):5.1f}% "
              f"| final D gap {points[-1]['d_gap']:+.2f}")
    ax1.set_title("judge accuracy on generated images (higher = better)")
    ax1.set_xlabel("step")
    ax1.set_ylabel("%")
    ax2.set_title("D logit: train images - unseen images (near 0 = no memorizing)")
    ax2.set_xlabel("step")
    ax2.axhline(0, color="gray", lw=0.8)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    out = OUTPUT_DIR / "curves.png"
    plt.savefig(out)
    print(f"Saved {out}")
    plt.show()


if __name__ == "__main__":
    plot_history(json.loads(HISTORY_FILE.read_text()))
