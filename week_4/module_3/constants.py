import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR.parents[1] / "outputs" / "week_4_module_3"
CHECKPOINT = MODULE_DIR / "cgan.pth"

# Reuse mnist_data.py from module_1
sys.path.append(str(MODULE_DIR.parent / "module_1"))

DATASET = "fashion"
NUM_CLASSES = 10
NOISE_DIM = 100
EMBED_DIM = 50
BATCH_SIZE = 128
EPOCHS = 20
LR = 2e-4
BETAS = (0.5, 0.999)
