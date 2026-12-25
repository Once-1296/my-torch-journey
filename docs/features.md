# Features

Pixel Flowers turns a generated flower head into pixel art and builds scenes from it. Every option below is in
the app's sidebar; nothing needs a GPU.

## Scenes

| scene | canvas | what is generated |
|---|---|---|
| **Single flower** | 16-64 px grid | one head |
| **Bouquet** | 80 × 80 | 9 heads: a shaded back tier, a front tier with a bigger focal flower, leaves, baby's breath, a seeded wrap |
| **Field** | 128 × 80 | 30 unique heads, placed ~150-250 times in perspective, with grass, haze and species patches |

Tick several flower types to mix them in a bouquet or field.

<div class="grid" markdown>

![Bouquet](assets/img/app_bouquet.png)

![Field](assets/img/app_field.png)

</div>

## Flower types

Daisy, dandelion, rose, sunflower, tulip: the five classes of tf_flowers. The generator is class-conditional,
so the class is an input, not a filter.

## Wind

In a field, flowers and grass sway with a gust that sweeps across the scene. The loop lasts 4 s at 12 fps and
repeats seamlessly; a frame takes ~4 ms to draw. Rows near the horizon are drawn once into a static layer.

## Style controls

| control | effect |
|---|---|
| **Colors** | size of the Lab k-means palette per flower |
| **Flatten** | iterated bilateral filter: texture merges into flat regions, petal edges stay |
| **Petal lines** | darkens the darker pixel wherever two neighbours differ by more than a Lab distance (rose spirals, tulip overlaps, daisy centres) |
| **Sharpness** | unsharp mask before downscaling |
| **Outline** | 1-pixel selective outline |

Style changes re-draw the heads already generated (cached in a `SpriteBank`); only the scene, flower types,
seed and quality settings run the generator again.

## Quality ↔ variety

- **Best of N** (1-16, default 4): each head is picked from N candidates, ranked by the judge (class log-probability + similarity
  to the 5 nearest real flowers of that class − a penalty for a lit border). Higher N = fewer blobs.
- **Truncation** (0 = off, up to 2.0): noise values beyond ±t are redrawn. More consistent flowers, less variety.

## Backgrounds

Transparent, black, white, any color, or a picture from `assets/backgrounds/` (meadow, forest, beach, mountains,
mountains at sunset, village; CC0 art). Pictures are pixelated to the scene size with a 24-color palette. In a
field only the picture's scenery above its own ground line is used, lined up with the field's horizon, and far
flowers fade into the sky color. Any PNG dropped into the folder shows up in the list.

## Seeds

The same seed gives the same picture on every machine: the noise comes from numpy and the model runs on
onnxruntime's CPU provider only.

## Export

- **PNG**: the scene at ×4, ×8, ×12 or ×16 (nearest-neighbour, so pixels stay crisp)
- **GIF**: the wind loop, at the same scales

## Keyboard shortcuts

| key | action |
|---|---|
| ++space++ | random seed |
| ++left++ / ++right++ | previous / next seed |
| ++ctrl+s++ | save PNG |
| ++ctrl+g++ | save wind GIF |

## Self-test

`PixelFlowers --selftest` renders every scene, a wind loop, a GIF and a themed Tk window without user input and
exits 0 on success. CI runs it on every build.
