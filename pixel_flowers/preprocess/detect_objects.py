"""Flag raw photos that contain people, cars, furniture, pets... using a COCO object detector.

The flower classifier can't catch "person holding a daisy" (there IS a daisy), and rembg
happily cuts out the person instead. A detector trained on COCO's 80 everyday object
classes can. Writes OUTPUT_DIR/objects.csv, which clean.py uses to skip those photos.
"""
import csv

import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.transforms.functional import to_tensor

from config import RAW_DIR, CLASSES, OBJECTS_CSV

MIN_SCORE = 0.9      # detector confidence (lower and it "sees" oranges and cakes in daisies)
MIN_AREA = 0.02      # box must cover >= 2% of the photo (ignores tiny background objects)
# Only objects that clearly mean "not a flower photo". Food/vase/teddy bear classes are left
# out on purpose: the detector confuses yellow/white flowers with them all the time.
BLOCKED = {"person", "car", "truck", "bus", "bicycle", "motorcycle", "chair", "bench",
           "couch", "bed", "dining table", "dog", "horse"}  # not "cat": dandelion fluff


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT  # downloads ~170MB once
    model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()
    names = weights.meta["categories"]

    paths = [p for c in CLASSES for p in sorted((RAW_DIR / c).glob("*.jpg"))]
    flagged = []
    for n, path in enumerate(paths, 1):
        img = to_tensor(Image.open(path).convert("RGB")).to(device)
        out = model([img])[0]  # detection models take a LIST of images (sizes may differ)
        image_area = img.shape[1] * img.shape[2]
        for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
            name = names[label]
            area = ((box[2] - box[0]) * (box[3] - box[1])).item() / image_area
            if score >= MIN_SCORE and area >= MIN_AREA and name in BLOCKED:
                flagged.append(dict(path=str(path), object=name, score=round(score.item(), 2), area=round(area, 3)))
                break  # one reason per photo is enough
        if n % 500 == 0:
            print(f"{n}/{len(paths)}: {len(flagged)} flagged", flush=True)

    OBJECTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OBJECTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "object", "score", "area"])
        writer.writeheader()
        writer.writerows(flagged)

    counts = {}
    for row in flagged:
        counts[row["object"]] = counts.get(row["object"], 0) + 1
    print(f"{len(flagged)}/{len(paths)} photos flagged: {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}")
    print(f"Saved {OBJECTS_CSV}")


if __name__ == "__main__":
    main()
