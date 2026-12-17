import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parents[1]
OUTPUT_DIR = REPO_ROOT / "outputs" / "week_5_module_2"
CHECKPOINT = MODULE_DIR / "cfg_diffusion.pth"
HISTORY_FILE = OUTPUT_DIR / "history.json"

# Reuse: mnist_data.py (week_4/module_1), judge + EMA (week_4/module_4), U-Net + Diffusion (module_1)
sys.path.append(str(REPO_ROOT / "week_4" / "module_1"))
sys.path.append(str(REPO_ROOT / "week_4" / "module_4"))
sys.path.append(str(REPO_ROOT / "week_5" / "module_1"))
JUDGE_FILE = REPO_ROOT / "week_4" / "module_4" / "judge.pth"

DATASET = "fashion"
NUM_CLASSES = 10
IMAGES_PER_CLASS = None   # None = all 6000. Set 100 for the small-data question (like week_4/module_4)
T = 1000
BETA_START, BETA_END = 1e-4, 0.02
BASE_CHANNELS = 64
BATCH_SIZE = 128
STEPS = 10_000
LR = 5e-4
SAMPLE_EVERY = 2000

P_UNCOND = 0.1     # 10% of training steps hide the label, so ONE network learns both p(x|class) and p(x)
GUIDANCE = 3.0     # classifier-free guidance scale used for samples (0 = ignore label, 1 = plain conditional)
DDIM_STEPS = 50    # DDIM: 50 network calls instead of 1000
