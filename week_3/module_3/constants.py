import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
OUTPUT_DIR = REPO_ROOT / "outputs" / "week_3_module_3"
MODEL_FILE = Path(__file__).resolve().parent / "model.pth"

# Reuse dataset.py and training.py from module_2
sys.path.append(str(REPO_ROOT / "week_3" / "module_2"))

IMG_SIZE = 224          # ResNet was pretrained on 224x224 ImageNet images
BATCH_SIZE = 32
NUM_WORKERS = 8

# Phase 1: train only the new head, backbone frozen
EPOCHS_HEAD = 5
LR_HEAD = 1e-3
# Phase 2: also unfreeze the last block, with a much smaller learning rate
EPOCHS_FINETUNE = 5
LR_FINETUNE = 1e-4

# audit.py flags images where the model's confidence in the TRUE label is below this
LOW_CONFIDENCE = 0.5
