from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR.parents[1] / "outputs" / "week_4_module_1"

DATASET = "fashion"
LATENT_DIM = 32      # the bottleneck: each 32x32 image (1024 numbers) squeezed into 32 numbers
BATCH_SIZE = 128
EPOCHS = 10
LR = 1e-3
UP_MODES = ["transpose", "upsample"]  # the two ways to grow an image, compared in train_and_save.py
