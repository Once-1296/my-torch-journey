from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
OUTPUT_DIR = REPO_ROOT / "outputs" / "week_3_module_2"
MODEL_FILE = Path(__file__).resolve().parent / "model.pth"

IMG_SIZE = 96        # small enough to train fast, big enough to tell a daisy from a dandelion
BATCH_SIZE = 64
EPOCHS = 15
LR = 1e-3
VAL_FRACTION = 0.2
NUM_WORKERS = 8      # background processes that decode JPEGs while the GPU trains
