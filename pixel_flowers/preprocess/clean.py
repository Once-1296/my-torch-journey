"""data/raw -> data/processed: one centered flower on black, smooth (NOT pixelated) images.

For every raw photo:
1. skip it if the cross-validated audit (week_3/module_3) says it's probably junk,
   or if detect_objects.py found a person / vase / car / ... in it
2. rembg cuts the subject out (alpha mask), keep only its largest connected blob
3. skip it if the blob is tiny (rembg failed) or very wide (a whole field of flowers)
4. crop a square around the blob's bounding box, so the flower fills the frame
5. paste on black, resize with LANCZOS (smooth) to PROCESSED_SIZE

Pixelation happens AFTER generation (pixelate.py), so the GAN learns shapes, not palette noise.
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage

from config import (RAW_DIR, PROCESSED_DIR, CLASSES, PROCESSED_SIZE, AUDIT_CSV, MIN_AUDIT_CONFIDENCE,
                    OBJECTS_CSV, MIN_MASK_FILL, MAX_ASPECT, CROP_PADDING)

WORKERS = 4
THREADS_PER_WORKER = 4  # rembg/onnxruntime threads; WORKERS * THREADS ~= CPU threads

_session = None  # one rembg model per worker process, loaded once


def _init_worker():
    global _session
    os.environ["OMP_NUM_THREADS"] = str(THREADS_PER_WORKER)  # rembg passes this to onnxruntime
    from rembg import new_session
    _session = new_session("u2net")


def largest_blob(mask):
    """Keep only the biggest connected region of the mask (drops stray fragments)."""
    labels, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    return labels == (np.argmax(sizes) + 1)


def square_crop_box(mask, padding):
    """Square box around the mask's bounding box, with `padding` extra on each side."""
    ys, xs = np.nonzero(mask)
    top, bottom, left, right = ys.min(), ys.max(), xs.min(), xs.max()
    cy, cx = (top + bottom) / 2, (left + right) / 2
    half = max(bottom - top, right - left) / 2 * (1 + padding)
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


def process_image(job):
    """Returns 'saved', or the reason the image was skipped."""
    from rembg import remove
    image_path, save_path = job
    img = Image.open(image_path).convert("RGB")
    cutout = remove(img, session=_session)  # RGBA, background alpha = 0

    mask = largest_blob(np.array(cutout.getchannel("A")) > 128)
    if mask.mean() < MIN_MASK_FILL:
        return "tiny cut-out"
    ys, xs = np.nonzero(mask)
    height, width = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    if max(width / height, height / width) > MAX_ASPECT:
        return "too wide/tall"

    # Erase everything outside the blob before cropping
    alpha = np.array(cutout.getchannel("A"))
    alpha[~mask] = 0
    cutout.putalpha(Image.fromarray(alpha))

    # crop() pads with transparent pixels if the box goes past the image edge
    cutout = cutout.crop(square_crop_box(mask, CROP_PADDING))
    background = Image.new("RGBA", cutout.size, (0, 0, 0, 255))
    flower = Image.alpha_composite(background, cutout).convert("RGB")
    flower.resize((PROCESSED_SIZE, PROCESSED_SIZE), Image.Resampling.LANCZOS).save(save_path)
    return "saved"


def load_junk_list():
    """Paths the cross-validated audit is unsure about, plus photos with non-flower objects."""
    junk = set()
    if AUDIT_CSV.exists():
        with open(AUDIT_CSV) as f:
            junk |= {row["path"] for row in csv.DictReader(f) if float(row["true_conf"]) < MIN_AUDIT_CONFIDENCE}
    else:
        print(f"WARNING: {AUDIT_CSV} not found, run week_3/module_3/crossval_audit.py")
    if OBJECTS_CSV.exists():
        with open(OBJECTS_CSV) as f:
            junk |= {row["path"] for row in csv.DictReader(f)}
    else:
        print(f"WARNING: {OBJECTS_CSV} not found, run python -m preprocess.detect_objects")
    return junk


def main():
    junk = load_junk_list()
    jobs, skipped_audit = [], 0
    for class_name in CLASSES:
        (PROCESSED_DIR / class_name).mkdir(parents=True, exist_ok=True)
        for img_file in sorted((RAW_DIR / class_name).glob("*.jpg")):
            save_path = PROCESSED_DIR / class_name / (img_file.stem + ".png")
            if str(img_file) in junk:
                skipped_audit += 1
            elif not save_path.exists():  # resumable: skip already processed images
                jobs.append((img_file, save_path))
    print(f"{skipped_audit} skipped (audit / objects), {len(jobs)} to process")

    results = {}
    with ProcessPoolExecutor(WORKERS, initializer=_init_worker) as pool:
        for n, result in enumerate(pool.map(process_image, jobs, chunksize=8), 1):
            results[result] = results.get(result, 0) + 1
            if n % 200 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} {results}", flush=True)

    for class_name in CLASSES:
        print(f"  {class_name:10s} {len(list((PROCESSED_DIR / class_name).glob('*.png')))} images")


if __name__ == "__main__":
    main()
