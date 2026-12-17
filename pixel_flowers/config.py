from pathlib import Path

# Paths (data/ and outputs/ live at the repo root and are gitignored)
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = REPO_ROOT / "outputs" / "pixel_flowers"
PROGRESS_DIR = OUTPUT_DIR / "progress"
CHECKPOINT_PATH = OUTPUT_DIR / "gan_checkpoint.pth"
SAMPLES_DIR = OUTPUT_DIR / "samples"
SNAPSHOT_DIR = OUTPUT_DIR / "snapshots"   # EMA weights every SNAPSHOT_EVERY steps, for evaluate.py
EVAL_CSV = OUTPUT_DIR / "eval.csv"        # one row per evaluate.py run
JUDGE_PATH = OUTPUT_DIR / "judge.pth"      # flower classifier trained on the processed images (train_judge.py)
DIFFUSION_CHECKPOINT = OUTPUT_DIR / "diffusion_checkpoint.pth"
DIFFUSION_PROGRESS_DIR = OUTPUT_DIR / "diffusion_progress"

# Must match the folder names inside data/raw
CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
NUM_CLASSES = len(CLASSES)

# Preprocessing
AUDIT_CSV = REPO_ROOT / "outputs" / "week_3_module_3" / "crossval_audit.csv"
MIN_AUDIT_CONFIDENCE = 0.5  # drop images the classifier gives < 50% for their own label
OBJECTS_CSV = OUTPUT_DIR / "objects.csv"  # written by detect_objects.py
MIN_MASK_FILL = 0.05        # drop cut-outs covering < 5% of the photo (rembg failed)
MAX_ASPECT = 2.0            # drop cut-outs more than 2x wider than tall (fields, rows of flowers)
CROP_PADDING = 0.1          # margin around the flower's bounding box
PROCESSED_SIZE = 128        # stored size; training resizes down to IMAGE_SIZE

# Model
IMAGE_SIZE = 64
NOISE_DIM = 128
