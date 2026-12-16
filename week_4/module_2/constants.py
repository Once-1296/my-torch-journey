import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR.parents[1] / "outputs" / "week_4_module_2"
CHECKPOINT = MODULE_DIR / "dcgan.pth"

# Reuse mnist_data.py from module_1
sys.path.append(str(MODULE_DIR.parent / "module_1"))

DATASET = "mnist"
NOISE_DIM = 100
BATCH_SIZE = 128
EPOCHS = 15
# The original DCGAN paper's settings, they still work well as a starting point
LR = 2e-4
BETAS = (0.5, 0.999)  # lower momentum than Adam's default 0.9: the target keeps moving in a GAN
