from pathlib import Path

# Paths (data/ and outputs/ live at the repo root and are gitignored)
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"   # v3: one cut-out per photo (preprocess/clean.py)
HEADS_DIR = DATA_DIR / "heads"           # v4: one cut-out per flower head (preprocess/heads.py)

OUTPUT_DIR = REPO_ROOT / "outputs" / "pixel_flowers"
PROGRESS_DIR = OUTPUT_DIR / "progress"
CHECKPOINT_PATH = OUTPUT_DIR / "gan_checkpoint.pth"        # v3, 64px (models/generator.py)
V4_CHECKPOINT = OUTPUT_DIR / "gan_v4_checkpoint.pth"       # v4, 128px heads (models/gan128.py)
V4_PROGRESS_DIR = OUTPUT_DIR / "progress_v4"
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
HEADS_CSV = OUTPUT_DIR / "heads.csv"      # v4 heads + CLIP "one flower" score, written by heads.py
MIN_SINGLE_SCORE = 0.4                    # v4 training keeps heads CLIP scores at least this high
MIN_MASK_FILL = 0.05        # drop cut-outs covering < 5% of the photo (rembg failed)
MAX_ASPECT = 2.0            # drop cut-outs more than 2x wider than tall (fields, rows of flowers)
CROP_PADDING = 0.1          # margin around the flower's bounding box
PROCESSED_SIZE = 128        # stored size; training resizes down to IMAGE_SIZE

# Model
IMAGE_SIZE = 64      # v3 GAN, diffusion, and what the judge / evaluate.py compare at
V4_SIZE = 128        # v4 GAN output
NOISE_DIM = 128
