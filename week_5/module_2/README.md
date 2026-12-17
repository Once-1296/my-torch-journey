# Week 5 · Module 2: class-conditional diffusion with classifier-free guidance

Module 1's diffusion model, plus "make a sneaker", on FashionMNIST, the same data as week 4's
conditional GAN, so you can compare the two directly with the same judge classifier. This is
the candidate second generator for pixel_flowers.

## Concepts
- Conditioning a U-Net: label embedding **added to the time embedding**, so every block sees the class
- **Label dropout**: hide the label 10% of the time, so one network learns both "a sneaker" and "anything"
- **Classifier-free guidance (CFG)**: `noise = uncond + w * (cond - uncond)`, the quality ↔ variety dial
  (the same trade-off as truncation in pixel_flowers)
- **DDIM**: predict the clean image, jump to a much lower noise level. 50 steps instead of 1000, deterministic
- EMA weights for sampling (the same `EMA` class as week 4, it works for any model)
- Checking for **memorization**: nearest training image vs nearest for unseen images

## Files
| file | what |
|---|---|
| `model.py` | `ConditionalUNet`: module_1's `UNet` + a label embedding with an extra "no label" index |
| `sampling.py` | `guided` (CFG), `ddim_sample`, `generate`, `judge_accuracy` |
| `train.py` | 10k steps; every 2k: a grid (row = class) + judge accuracy, logged to `history.json` |
| `sample.py` | guidance sweep, DDPM vs DDIM, nearest-neighbor check |

Reuses `mnist_data.py` (week_4/module_1), `judge.py` + `judge.pth` + `EMA` (week_4/module_4), and
`unet.py` + `diffusion.py` (module_1). Run week 4 module 4 once first, so `judge.pth` exists (or it
trains one, ~30 s).

```bash
python train.py    # ~16 min on the RTX 4050
python sample.py   # ~3 min
```
Outputs go to `outputs/week_5_module_2/`.

## Try / answer
1. `sample.py` prints judge accuracy and "variety" for guidance 0, 1, 2, 3, 5, 8, and saves `guidance_w*.png`.
   What happens to each as `w` grows? What do the w=8 images look like up close? Which `w` would you ship?
2. `guidance_w0.png` uses only the **unconditional** half of the network. What's in each row? Why can one
   network do both jobs, and why does CFG need both?
3. `samplers.png`: row 1 is DDPM with 1000 steps, then DDIM with 100/50/20/10 steps from the **same** noise.
   Compare speed and quality. Where does DDIM start to break? Why do the DDIM rows look like the same
   items, while the DDPM row is different?
4. Compare the final judge accuracy in `history.json` with the best week 4 module 4 GAN, and the samples
   with `samples_hinge+sn+diffaug+ema.png`. Which looks better? Which has more variety? Which was easier to train?
5. Small data: set `IMAGES_PER_CLASS = 100` (1000 images, like week 4 module 4) and retrain. Then run
   `sample.py`. Compare the two "distance to nearest training image" numbers and look at `nearest.png`.
   Is the model making new items or copying its training set? What would that mean for the 2.7k flower images?
6. Set `P_UNCOND = 0` and retrain. What happens to `guidance_w0.png` and to guidance in general?
