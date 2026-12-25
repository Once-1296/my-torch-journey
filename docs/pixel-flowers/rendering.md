# Pixelation & scenes

Nothing here is learned: it's numpy + Pillow, deterministic per seed, and fast enough to re-run on every slider
move.

## From a smooth head to a sprite (`pixelate.py`)

```mermaid
flowchart LR
    A["128 px head<br/>on black"] --> B["mask<br/>(bg color from border)"]
    B --> C["flatten<br/>iterated bilateral"]
    C --> D["sharpen"]
    D --> E["area shrink<br/>flower pixels only"]
    E --> F["k-means palette<br/>in Lab"]
    F --> G["despeckle"]
    G --> H["petal lines"]
    H --> I["1-px outline"]
```

1. **Mask**: the background color is taken from the image border, so a grey-background sample is masked
   correctly too.
2. **Flatten**: an iterated bilateral filter merges texture into flat regions and keeps the edges between petals.
3. **Area shrink** over flower pixels only, so the black background doesn't bleed into edge colors.
4. **Lab k-means palette**: perceptual distances, so similar reds don't split while a yellow centre stays separate.
5. **Despeckle**: lone pixels take their neighbours' color.
6. **Petal lines**: where two neighbouring pixels differ by more than a Lab distance, the darker one is
   darkened. This draws a rose's spiral, tulip petal overlaps and a daisy's centre.
7. **Outline**: a 1-pixel selective outline.

!!! note "Why petal lines are measured after quantising"
    The first version used image gradients and drew the GAN's texture noise as lines (grey speckles on
    daisies). Measuring differences *after* flattening and quantising draws only region boundaries.

![Generated singles](../assets/img/app_singles.png)

## Scenes (`scenes.py`)

The model only knows whole flower heads (it was trained on cut-outs), so bouquets and fields are **assembled**.
A `SpriteBank` turns each head into pixel sprites at whatever size, mirror, tilt, shade or haze a layout needs, and
caches them; a style change calls `restyle()` and keeps the expensive flattening unless `flatten` itself changed.

### Field

- Rows from the horizon down; head size grows from 2 to 20 px with depth.
- Flowers spaced by their size, so there are no empty patches and no wall of heads.
- Species grow in patches (smooth value noise); density varies in clumps.
- Far rows fade into the haze color, which is taken from the background picture's sky.
- Each row's grass blades cover the stems behind it.
- **Wind**: a gust sweeps across the field, swaying flowers and grass. 4 s loop at 12 fps, ~4 ms per frame;
  rows near the horizon are a static layer.

### Bouquet

- A back tier (smaller, in shade) and a front tier with a bigger focal flower; heads tilted outward.
- Leaves along the stems, baby's breath, curved stems.
- A seeded wrap: kraft / white / blush / sage / navy paper cone with a back sheet, a scalloped sleeve, or
  hand-tied stems; a ribbon with a bow.

<div class="grid" markdown>

![Bouquet](../assets/img/app_bouquet.png)

![Sunflower field](../assets/img/app_field_sunflower.png)

</div>

Everything is drawn at art resolution (one image pixel = one art pixel) with `ImageDraw`, which doesn't
anti-alias, so the output stays crisp when scaled up with nearest-neighbour.

## Backgrounds (`backgrounds.py`)

CC0 pictures are pixelated to the scene size with a 24-color palette. For a field, only the scenery above each
picture's ground line (`GROUND_LINE`) is kept and aligned with the field's horizon.
