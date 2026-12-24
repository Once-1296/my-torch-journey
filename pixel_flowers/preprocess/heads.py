"""data/raw -> data/heads: one flower HEAD per image (v4 dataset), smooth, on black.

v3 (clean.py) cut out the whole subject of each photo, so a third of the roses, tulips and sunflowers
were clusters, bouquets, vases or single petals, and the GAN learned "rose = a red clump".
v4 finds the individual heads first, so a photo of 12 tulips gives up to 12 training images
instead of one smudge, and photos of fields (dropped in v3) contribute too:

1. detect: OWLv2 (open-vocabulary detector) boxes every "a <class> flower" in the photo   [GPU]
   -> keep confident, big enough, not-too-elongated boxes; drop boxes that contain other heads
      (that's a cluster) and boxes that overlap another head a lot (occluded)
2. cut: rembg on the box (plus a margin), keep the blob under the box centre, reject it if it
   spills over the crop edge (merged with its neighbours) or is tiny                          [CPU]
3. check: CLIP zero-shot "one <class> flower" vs "several", "a petal", "a vase", "a person"...  [GPU]
   on every head, plus the v3 cut-out of photos where no head survived (a clean single-flower photo
   the detector missed) -> heads.csv with a score each; training keeps score >= MIN_SINGLE_SCORE

    python -m preprocess.heads          # ~35 min, every stage resumable
    python -m preprocess.heads --sheet  # contact sheets of kept / rejected heads in outputs/pixel_flowers/heads_sheets/

The week 3 audit (wrong label) still applies per photo. The object detector filter doesn't: a head
cropped from a photo with a person in it is fine, and CLIP rejects crops that show the person.
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from config import (RAW_DIR, PROCESSED_DIR, CLASSES, PROCESSED_SIZE, AUDIT_CSV, MIN_AUDIT_CONFIDENCE, CROP_PADDING,
                    HEADS_DIR, HEADS_CSV, OUTPUT_DIR, MIN_SINGLE_SCORE)

BOXES_CSV = OUTPUT_DIR / "head_boxes.csv"
CUTS_CSV = OUTPUT_DIR / "head_cuts.csv"
SHEET_DIR = OUTPUT_DIR / "heads_sheets"

DETECTOR = "google/owlv2-base-patch16-ensemble"
MIN_BOX_SCORE = 0.2     # OWLv2 scores are low in general; 0.2 keeps real heads, drops most leaves/stems
MIN_HEAD_SIDE = 64      # px in the raw photo (median photo is 320x240): smaller heads are mush at 128px
MAX_BOX_ASPECT = 1.8
MAX_OVERLAP = 0.3       # a head covered > 30% by another detected head is occluded or a duplicate
CUT_MARGIN = 0.25       # rembg sees the box + 25% on each side, so the petals aren't clipped
MAX_EDGE_TOUCH = 0.15   # blob pixels on the crop (or photo) border / border length: more = merged with neighbours or cut off
MIN_BLOB_FILL = 0.08    # blob area / crop area

WORKERS = 4
THREADS_PER_WORKER = 4


# ---------- 1. detect

def box_area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def intersection(a, b):
    return box_area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def select_heads(boxes, scores, width, height):
    """boxes [x0, y0, x1, y1] in photo pixels -> the ones that are probably a single, whole, visible head."""
    order = np.argsort(scores)[::-1]
    boxes = [boxes[i] for i in order if scores[i] >= MIN_BOX_SCORE]
    # A box holding 2+ separate heads is a cluster ("a rose" fires on a bunch of roses too). The detector
    # also boxes a daisy's centre or a single petal inside a real head, so only count inner boxes that are
    # big enough to be heads (>= 8% of the outer box) and don't overlap each other
    def contains(a, b):
        return intersection(a, b) > 0.8 * box_area(b) and 0.08 * box_area(a) < box_area(b) < 0.7 * box_area(a)

    def is_cluster(a):
        inner = []
        for b in boxes:
            if b is not a and contains(a, b) and all(intersection(b, i) < 0.2 * min(box_area(b), box_area(i)) for i in inner):
                inner.append(b)
        return len(inner) >= 2
    boxes = [a for a in boxes if not is_cluster(a)]
    keep = []
    for b in boxes:
        w, h = b[2] - b[0], b[3] - b[1]
        if min(w, h) < MIN_HEAD_SIDE or max(w / h, h / w) > MAX_BOX_ASPECT:
            continue
        if any(intersection(b, k) > MAX_OVERLAP * min(box_area(b), box_area(k)) for k in keep):
            continue  # boxes are in score order, so the more confident of two overlapping heads wins
        keep.append(b)
    return keep


def detect(photos):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    done = set()
    if BOXES_CSV.exists():
        with open(BOXES_CSV) as f:
            done = {row["photo"] for row in csv.DictReader(f)}
    todo = [(c, p) for c, p in photos if str(p) not in done]
    print(f"detect: {len(done)} photos done, {len(todo)} to go")
    if not todo:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Owlv2Processor.from_pretrained(DETECTOR)
    model = Owlv2ForObjectDetection.from_pretrained(DETECTOR).to(device).eval()
    new_file = not BOXES_CSV.exists()
    with open(BOXES_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["photo", "cls", "head", "x0", "y0", "x1", "y1"])
        for n, (cls, path) in enumerate(todo, 1):
            img = Image.open(path).convert("RGB")
            inputs = proc(text=[[f"a {cls} flower"]], images=img, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs)
            side = max(img.size)  # OWLv2 pads the photo to a square, boxes are relative to that square
            res = proc.post_process_grounded_object_detection(out, threshold=0.05,
                                                             target_sizes=torch.tensor([[side, side]], device=device))[0]
            heads = select_heads(res["boxes"].tolist(), res["scores"].tolist(), *img.size)
            # one row even when there are no heads (head = -1), so the photo counts as done
            for i, b in enumerate(heads):
                writer.writerow([str(path), cls, i] + [round(v) for v in b])
            if not heads:
                writer.writerow([str(path), cls, -1, 0, 0, 0, 0])
            if n % 200 == 0:
                f.flush()
                print(f"  {n}/{len(todo)}", flush=True)


# ---------- 2. cut

_session = None


def _init_worker():
    global _session
    os.environ["OMP_NUM_THREADS"] = str(THREADS_PER_WORKER)
    from rembg import new_session
    _session = new_session("u2net")


def square(cx, cy, half):
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


def cut_head(job):
    """Returns (out_path, reason): reason 'saved' or why the head was rejected."""
    from rembg import remove
    photo, x0, y0, x1, y1, out_path = job
    img = Image.open(photo).convert("RGB")
    half = max(x1 - x0, y1 - y0) / 2 * (1 + 2 * CUT_MARGIN)
    crop_box = square((x0 + x1) / 2, (y0 + y1) / 2, half)
    crop = img.crop(crop_box)  # pads with black past the photo edge
    alpha = np.asarray(remove(crop, session=_session).getchannel("A")) > 128

    labels, n = ndimage.label(alpha)
    if n == 0:
        return out_path, "empty cut-out"
    # the blob under the box centre (or the biggest one inside the box): the head, not a neighbour
    c = alpha.shape[0] // 2
    centre = labels[c - 4:c + 4, c - 4:c + 4]
    ids, counts = np.unique(centre[centre > 0], return_counts=True)
    if len(ids):
        blob = labels == ids[np.argmax(counts)]
    else:
        sizes = ndimage.sum(alpha, labels, range(1, n + 1))
        blob = labels == 1 + int(np.argmax(sizes))
    blob = ndimage.binary_fill_holes(blob)
    if blob.mean() < MIN_BLOB_FILL:
        return out_path, "tiny blob"
    # touching the crop border = merged with neighbouring heads or leaves (only where the crop is inside the photo)
    inside = np.zeros_like(blob)
    ix0, iy0 = max(-crop_box[0], 0), max(-crop_box[1], 0)
    ix1 = min(img.width - crop_box[0], blob.shape[1]) - 1
    iy1 = min(img.height - crop_box[1], blob.shape[0]) - 1
    inside[iy0, ix0:ix1 + 1] = inside[iy1, ix0:ix1 + 1] = True
    inside[iy0:iy1 + 1, ix0] = inside[iy0:iy1 + 1, ix1] = True
    edge = (blob & inside).sum() / inside.sum()
    if edge > MAX_EDGE_TOUCH:
        return out_path, "spills over the crop"

    ys, xs = np.nonzero(blob)
    by0, by1, bx0, bx1 = ys.min(), ys.max(), xs.min(), xs.max()
    if max((bx1 - bx0) / max(by1 - by0, 1), (by1 - by0) / max(bx1 - bx0, 1)) > 2.0:
        return out_path, "too elongated"
    rgba = np.dstack([np.asarray(crop), np.where(blob, 255, 0).astype(np.uint8)])
    head = Image.fromarray(rgba, "RGBA").crop(square((bx0 + bx1) / 2, (by0 + by1) / 2,
                                                     max(bx1 - bx0, by1 - by0) / 2 * (1 + CROP_PADDING)))
    flower = Image.alpha_composite(Image.new("RGBA", head.size, (0, 0, 0, 255)), head).convert("RGB")
    flower.resize((PROCESSED_SIZE, PROCESSED_SIZE), Image.Resampling.LANCZOS).save(out_path)
    return out_path, "saved"


def cut():
    done = {}
    if CUTS_CSV.exists():
        with open(CUTS_CSV) as f:
            done = {row["path"]: row["result"] for row in csv.DictReader(f)}
    jobs = []
    with open(BOXES_CSV) as f:
        for row in csv.DictReader(f):
            if row["head"] == "-1":
                continue
            out = HEADS_DIR / row["cls"] / f"{os.path.splitext(os.path.basename(row['photo']))[0]}_{row['head']}.png"
            if str(out) not in done:
                jobs.append((row["photo"], *(int(row[k]) for k in ("x0", "y0", "x1", "y1")), out))
    print(f"cut: {len(done)} heads done, {len(jobs)} to go")
    for c in CLASSES:
        (HEADS_DIR / c).mkdir(parents=True, exist_ok=True)
    if not jobs:
        return
    new_file = not CUTS_CSV.exists()
    results = {}
    with open(CUTS_CSV, "a", newline="") as f, ProcessPoolExecutor(WORKERS, initializer=_init_worker) as pool:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["path", "result"])
        for n, (out, result) in enumerate(pool.map(cut_head, jobs, chunksize=8), 1):
            writer.writerow([str(out), result])
            results[result] = results.get(result, 0) + 1
            if n % 200 == 0 or n == len(jobs):
                f.flush()
                print(f"  {n}/{len(jobs)} {results}", flush=True)


# ---------- 3. check

PLURAL = dict(daisy="daisies", dandelion="dandelions", rose="roses", sunflower="sunflowers", tulip="tulips")


def head_candidates():
    """(path, class, source) for every head to score: the detected heads, plus the v3 cut-out
    (data/processed) of every photo that gave no head, so a clean single-flower photo the detector
    missed isn't lost. CLIP filters both the same way."""
    with open(CUTS_CSV) as f:
        saved = [row["path"] for row in csv.DictReader(f) if row["result"] == "saved"]
    with open(BOXES_CSV) as f:
        photos = {(row["cls"], os.path.splitext(os.path.basename(row["photo"]))[0]) for row in csv.DictReader(f)}
    covered = {(os.path.basename(os.path.dirname(s)), os.path.basename(s).rsplit("_", 1)[0]) for s in saved}
    candidates = [(s, os.path.basename(os.path.dirname(s)), "head") for s in saved]
    for cls, stem in sorted(photos - covered):
        v3 = PROCESSED_DIR / cls / f"{stem}.png"
        if v3.exists():
            candidates.append((str(v3), cls, "v3"))
    return candidates


def check():
    import open_clip
    import torch
    candidates = head_candidates()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    model = model.to(device).eval()
    rows = []
    with torch.no_grad():
        for cls in CLASSES:
            p = PLURAL[cls]
            positive = [f"a photo of a single {cls} flower", f"a close-up of one {cls} blossom on a black background"]
            negative = [f"a photo of several {p}", f"a bouquet of {p}", f"a bunch of {p} on a black background",
                        f"{p} in a vase", f"a single {cls} petal", f"a {cls} stem with leaves and a small bud",
                        "a photo of an animal", "a photo of a person", "an insect on a flower", f"a wilted {cls}",
                        "a blurry photo"]
            text = model.encode_text(tokenizer(positive + negative).to(device))
            text = text / text.norm(dim=-1, keepdim=True)
            mine = [c for c in candidates if c[1] == cls]
            for i in range(0, len(mine), 128):
                chunk = mine[i:i + 128]
                batch = torch.stack([preprocess(Image.open(c[0]).convert("RGB")) for c in chunk]).to(device)
                emb = model.encode_image(batch)
                probs = (100 * (emb / emb.norm(dim=-1, keepdim=True)) @ text.T).softmax(-1)
                for (path, _, source), single in zip(chunk, probs[:, :len(positive)].sum(1).tolist()):
                    rows.append(dict(path=path, cls=cls, source=source, single=round(single, 4)))
    with open(HEADS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, ["path", "cls", "source", "single"])
        writer.writeheader()
        writer.writerows(rows)
    for cls in CLASSES:
        mine = [r for r in rows if r["cls"] == cls]
        kept = [r for r in mine if r["single"] >= MIN_SINGLE_SCORE]
        print(f"  {cls:10s} {len(mine)} candidates, {len(kept)} kept "
              f"({sum(r['source'] == 'head' for r in kept)} detected heads, {sum(r['source'] == 'v3' for r in kept)} v3 cut-outs)")


def sheets():
    """Per class: a sheet of kept heads and one of CLIP-rejected heads (64px tiles, score on each)."""
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    with open(HEADS_CSV) as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(0)
    for cls in CLASSES:
        for name, keep in [("kept", True), ("rejected", False)]:
            pick = [r for r in rows if r["cls"] == cls and (float(r["single"]) >= MIN_SINGLE_SCORE) == keep]
            pick = [pick[i] for i in sorted(rng.permutation(len(pick))[:120])]
            sheet = Image.new("RGB", (12 * 64, 10 * 64))
            draw = ImageDraw.Draw(sheet)
            for i, r in enumerate(pick):
                x, y = i % 12 * 64, i // 12 * 64
                sheet.paste(Image.open(r["path"]).convert("RGB").resize((64, 64)), (x, y))
                draw.text((x + 2, y + 2), f"{float(r['single']):.2f}", fill=(255, 255, 0))
            sheet.save(SHEET_DIR / f"{cls}_{name}.png")
    print(f"sheets in {SHEET_DIR}")


def photos_to_use():
    junk = set()
    if AUDIT_CSV.exists():
        with open(AUDIT_CSV) as f:
            junk = {row["path"] for row in csv.DictReader(f) if float(row["true_conf"]) < MIN_AUDIT_CONFIDENCE}
    else:
        print(f"WARNING: {AUDIT_CSV} not found, run week_3/module_3/crossval_audit.py")
    photos = [(c, p) for c in CLASSES for p in sorted((RAW_DIR / c).glob("*.jpg")) if str(p) not in junk]
    print(f"{len(photos)} photos ({len(junk)} skipped by the audit)")
    return photos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", action="store_true", help="only write the contact sheets")
    args = parser.parse_args()
    if not args.sheet:
        detect(photos_to_use())
        cut()
        check()
    sheets()


if __name__ == "__main__":
    sys.exit(main())
