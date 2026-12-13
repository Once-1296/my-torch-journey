from pathlib import Path

# Paths (data/ and outputs/ live at the repo root and are gitignored)
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = REPO_ROOT / "outputs"
PROGRESS_DIR = OUTPUT_DIR / "progress"
CHECKPOINT_PATH = OUTPUT_DIR / "gan_checkpoint.pth"

# Must match the folder names inside data/raw
CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
NUM_CLASSES = len(CLASSES)

IMAGE_SIZE = 64
NOISE_DIM = 100
