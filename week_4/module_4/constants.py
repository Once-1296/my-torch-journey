import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR.parents[1] / "outputs" / "week_4_module_4"
HISTORY_FILE = OUTPUT_DIR / "history.json"

# Reuse mnist_data.py from module_1
sys.path.append(str(MODULE_DIR.parent / "module_1"))

DATASET = "fashion"
IMAGES_PER_CLASS = 100   # 1000 images total: a SMALL dataset, like the flowers (~600/class)
NUM_CLASSES = 10
NOISE_DIM = 100
BATCH_SIZE = 64
STEPS = 6000             # ~380 passes over the 1000 images: plenty of time for D to memorize
EVAL_EVERY = 500

# Each variant adds one trick on top of the previous one.
# loss: "bce" or "hinge"; lr_d/lr_g + betas: hinge+SN models use the SAGAN/BigGAN settings
# (D learns 4x faster than G: "TTUR", two time-scale update rule)
VARIANTS = {
    "bce":                    dict(loss="bce",   sn=False, diffaug=False, ema=False, lr_d=2e-4, lr_g=2e-4, betas=(0.5, 0.999)),
    "hinge+sn":               dict(loss="hinge", sn=True,  diffaug=False, ema=False, lr_d=4e-4, lr_g=1e-4, betas=(0.0, 0.9)),
    "hinge+sn+diffaug":       dict(loss="hinge", sn=True,  diffaug=True,  ema=False, lr_d=4e-4, lr_g=1e-4, betas=(0.0, 0.9)),
    "hinge+sn+diffaug+ema":   dict(loss="hinge", sn=True,  diffaug=True,  ema=True,  lr_d=4e-4, lr_g=1e-4, betas=(0.0, 0.9)),
}
