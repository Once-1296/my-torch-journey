1. bce, memorizing ig? and we can solve it with noise?
2. No, in sample hinge+sn , accuracy is 90 + but the `bag` images look distorted.
3. dont know
4. dont know how to do
5.  the gap shrinks, but bce is still visibly worse than hinge+sn+diffaug, tho its better than other vairants trained on less data.
6. There is visible improvement so yes, worth it.

---
## Review notes (appended)

Note: your `history.json` / `curves.png` come from `IMAGES_PER_CLASS = 1000` (10k images), not the
default 100. The numbers below say which size they're from. Set it back to 100 before committing.

**1. ⚠️ You missed one, and "noise" is close but not the name of the fix.** In your 1000/class run, **two** gaps
keep growing: `bce` (to +0.87) and `hinge+sn`, which grows the most (to **+2.03**). Both variants without DiffAugment.
(Hinge and BCE logits aren't on the same scale, so compare the *trend*, not the height.)

A growing gap means D scores the images it trained on higher than unseen real images of the same classes.
It is **memorizing those specific images** instead of learning "what a coat looks like". Once it can do that,
every fake, even a good one, is "not one of my 1,000", and G's gradient stops pointing toward real clothes.

The trick that stops it is **DiffAugment**: both diffaug variants stay at about 0 the whole run. Your "noise" idea is
in the right direction: augmentation means D never sees the exact same image twice, so there's nothing to memorize.
Spectral norm and hinge loss *don't* stop memorization. They make D smoother, not more forgetful.

At the default 100/class it's much starker: `bce` ends at **+6.7**, `hinge+sn+diffaug+ema` at **+0.05**.

**2. ✅ Good catch, and here's the extreme case.** I reran `bce` at 100/class: **every column in a row is the
same image**. That's complete mode collapse, ten identical T-shirts, ten identical bags. The judge still gave it
**~80%**, because each of those copies is a recognizable item of the right class. Judge accuracy measures
"right class + recognizable" and is **blind to variety**.

That's why real papers use FID: it compares the whole *distribution* of generated features with real ones,
so 1,000 copies of one sneaker scores badly. The cheap fix here is to always look at the grids, or add a variety
number. Week 5 module 2's `sample.py` prints one next to judge accuracy for exactly this reason.

**3. Let me fill this in.** G learns only through the gradient of D's output with respect to G's pixels:
```
loss_g  ←  disc  ←  diff_augment  ←  fake  ←  gen
```
Backprop has to pass *through* the augmentation to reach G. Every op in `_translation` / `_cutout` is tensor math:
indexing with a computed grid, `F.pad`, multiplying by a 0/1 mask. Each has a gradient, which just routes the
gradient back to the pixel it came from (or to 0 for a cutout pixel).

A PIL transform turns the tensor into a PIL image (numbers on the CPU, **no autograd history**), transforms it,
and turns it back into a new tensor that isn't connected to `fake` at all. `loss_g.backward()` would then reach
nothing in G, so G gets zero gradient and doesn't learn. It would also be slow: a Python loop and a GPU→CPU→GPU copy per image,
the same as pixel_flowers v2's augmentation loop.

Why read `_translation` slowly: it never moves pixels in a loop. It builds a grid of *source indices*
(`gx + tx`) for the whole batch, pads the image with one row of zeros, and gathers. Clamping out-of-range indices to the padding
row is what fills the gap with zeros.

**4. How to do it, and what happens.** In `run_variant`, augment only the real images:
```python
loss_d = d_losses(cfg, disc(aug(real), labels), disc(fake.detach(), labels))   # fake NOT augmented
...
loss_g = g_loss(cfg, disc(fake, labels))                                        # here neither
```
I ran it at 100/class: judge accuracy **30%** (vs 86% augmenting both), and the samples show why. **G learned to
generate augmented images**: gray backgrounds (brightness shift), items shoved against the edge (translation)
and black squares cut out of them (cutout). D was told that "real" includes gray backgrounds and holes, so G
made them. This is the "leaking" augmentation the DiffAugment paper warns about, and the reason the trick
augments *both* sides.

The one exception is flips. A mirrored flower is still a real flower, so `pixel_flowers/train.py` flips the
real images only (`random_flip`), on purpose: G may learn flipped flowers.

**5. ⚠️ You ran 1,000/class, not 6,000.** That wasn't your fault: `d_gap` ran D on the whole training set in one
batch, which runs out of VRAM at 60k images. I've fixed that in `experiments.py` (it now uses a random 1,000).
The full comparison (last-4-evals average judge accuracy | final D gap):

| images/class | bce | hinge+sn+diffaug+ema |
|---|---|---|
| 100 | 79.8% (collapsed, see Q2) \| +6.7 | **86.3%** \| +0.05 |
| 6000 | **87.8%** \| +0.14 | 84.8% \| +0.04 |

So yes, the gap closes completely: with full data, plain BCE is as good on the judge, and it never memorizes
(+0.14). The tricks still give cleaner, brighter samples by eye. BCE@6000 has dark, blotchy shirts, but
they stop being *necessary*.

When they're worth it: **when D can memorize the training set**, roughly when you have thousands of
images rather than tens of thousands, and that's the flowers (2,701 images over 5 classes). Spectral norm
and hinge are cheap and are standard either way. DiffAugment is specifically the small-data trick.

**6. ⚠️ "Worth it" isn't the question. It asks *where* EMA helps.** Compare `samples_hinge+sn+diffaug.png`
with `..._ema.png` (your 1000/class run):
- **Fewer broken samples, sharper textures: yes.** Without EMA there are black blotches inside shirts, pullovers
  and bags (row 1 especially). With EMA they're gone and the items are smooth.
- **Variety: no change.** Both have similar spread within each row. EMA averages G's weights over the last
  ~1,000 steps, which cancels out the step-to-step jitter (the blotches are G mid-chase after D). It doesn't
  add new modes.

Don't use judge accuracy to settle this one. Both curves jump by 10–20 points between evals (non-EMA 73→95→81%,
EMA 91→75→83%), so a single eval isn't a reliable number for either (week 3 module 4 Q1 again: read
trends, not single points). Note also that EMA starts much lower (10% at step 500). The average still
remembers the random initial weights for the first ~1,000 steps.
