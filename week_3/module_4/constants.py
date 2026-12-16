import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
OUTPUT_DIR = REPO_ROOT / "outputs" / "week_3_module_4"
HISTORY_FILE = OUTPUT_DIR / "history.json"

# Reuse dataset.py and training.py from module_2
sys.path.append(str(REPO_ROOT / "week_3" / "module_2"))

IMG_SIZE = 96
BATCH_SIZE = 64
EPOCHS = 30      # long enough for overfitting to show up in the curves
LR = 1e-3
NUM_WORKERS = 8
SEED = 0         # same starting weights for every variant -> fair comparison

# name: (augment, batchnorm, dropout)
VARIANTS = {
    "plain":            (False, False, 0.0),
    "augment":          (True,  False, 0.0),
    "augment+bn":       (True,  True,  0.0),
    "augment+bn+drop":  (True,  True,  0.3),
    "bn":               (False, True,  0.0),
    "augment+bn+drop0.6": (True, True,  0.6),
}
