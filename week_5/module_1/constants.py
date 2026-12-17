import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR.parents[1] / "outputs" / "week_5_module_1"
CHECKPOINT = MODULE_DIR / "ddpm.pth"

# Reuse mnist_data.py from week_4/module_1
sys.path.append(str(MODULE_DIR.parents[1] / "week_4" / "module_1"))

DATASET = "mnist"
T = 1000                          # number of noise levels (DDPM paper)
BETA_START, BETA_END = 1e-4, 0.02  # linear schedule: how much noise each step adds (DDPM paper)
BASE_CHANNELS = 64
BATCH_SIZE = 128
STEPS = 6000                      # ~13 passes over MNIST
LR = 5e-4
SAMPLE_EVERY = 1000
