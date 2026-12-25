# Data pipeline

The data turned out to matter more than any model change. The v4 pipeline gives **one training image per flower
head**, cut out onto black, instead of one per photo.

## Source

[tf_flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers): 4,317 photos in 5 classes (CC BY 4.0).
Many photos are fields, bouquets, vases, people holding flowers, or mislabeled.

## v4: heads (shipped)

```mermaid
flowchart LR
    A["4,317 photos"] -->|"2-fold classifier audit<br/>(week 3)"| B["3,964 photos"]
    B -->|"OWLv2 open-vocabulary detector<br/>≥ 64 px, not a cluster, not occluded"| C["4,916 head boxes"]
    C -->|"rembg cut-out<br/>(752 tiny, 1,008 merged / clipped)"| D["3,124 clean cuts"]
    D --> E["+ v3 cut-out where no head survived"]
    E -->|"CLIP: 'one ‹class› flower' vs<br/>several / bouquet / vase / petal / person / insect ≥ 0.4"| F["2,446 training images"]
```

| class | daisy | dandelion | rose | sunflower | tulip | total |
|---|---|---|---|---|---|---|
| v4 heads | 446 | 656 | 393 | 507 | 444 | **2,446** |
| v3 photos | 438 | 724 | 598 | 437 | 504 | 2,701 |

Fewer images than v3, but v3's rose and tulip sets were about one third clusters, bouquets and vases, which is
where "a rose = a red clump" came from.

<div class="grid" markdown>

<figure markdown>
![Kept rose heads](../assets/img/heads_rose_kept.png)
<figcaption>Kept: one rose per image.</figcaption>
</figure>

<figure markdown>
![Rejected rose crops](../assets/img/heads_rose_rejected.png)
<figcaption>Rejected by CLIP: clusters, vases, fragments.</figcaption>
</figure>

</div>

**What didn't work:** shape filters (solidity, roundness) couldn't tell two touching roses from one; CLIP alone
was too noisy (CLIP can't count). Detecting heads first and checking each crop with CLIP works.
`python -m preprocess.heads --sheet` redraws the contact sheets for review.

## v3: one cut-out per photo

| filter | removed |
|---|---|
| 2-fold classifier audit (true-label confidence < 0.5) | 353 |
| COCO object detector (person, chair, car, dining table...) | 167 |
| rembg cut-out < 5% of the photo (failed, or many tiny flowers) | 981 |
| cut-out more than 2× wider than tall (fields, rows) | 150 |

The first two overlap: 485 photos were skipped before rembg. Each photo is cropped to the flower's bounding box
(10% margin) and resized with LANCZOS to 128 px on black.

## Design decisions

- **Keep images smooth.** v2 resized with NEAREST and quantised to 16 colors *before* training, so every
  image had its own palette noise and the GAN learned noise. Pixelation now happens after generation.
- **Crop to the flower**, so it fills the frame instead of being a speck in a field.
- **Whole dataset on the GPU** as one uint8 tensor (`data.py`): no DataLoader, batches by index.
- **Real-only flips** as augmentation: a mirrored flower is still a real flower, so G may learn it. Everything
  else goes through DiffAugment on both sides (see [Training](training.md)).
