# Week 5 · Module 1: DDPM on MNIST

A second way to generate images, with no discriminator at all. Teach a network one simple
job: *look at a noisy image and say which noise was added*. Then generate by starting from pure
noise and removing a little of it, 1000 times.

Why bother after a working GAN: the loss is plain MSE, it **goes down** and means something,
nothing can collapse, and it's known to be more forgiving on small datasets. The cost is
sampling speed. Module 2 deals with that and adds "pick a class".

## Concepts
- Forward process: noise schedule `beta_t`, `alpha_bar_t`, and jumping straight to any `x_t` in closed form
- Training objective: predict the noise (`eps`), MSE, a random `t` per image
- Reverse process (DDPM sampling): T network calls, a little fresh noise added at every step
- U-Net: down to 8×8 and back up, with **skip connections** carrying detail across
- Telling the network the noise level: sinusoidal time embedding added inside every ResBlock
- GroupNorm instead of BatchNorm, SiLU instead of ReLU
- Mixed precision: `torch.autocast` with bf16 for faster training

## Files
| file | what |
|---|---|
| `diffusion.py` | `Diffusion`: schedule, `add_noise`, `loss`, `sample` (the DDPM loop). **Reused by module 2** |
| `unet.py` | `time_embedding`, `ResBlock`, `UNet` (2.1M parameters). **Reused by module 2** |
| `train.py` | 6k steps, `step_XXXXX.png` every 1k steps (same starting noise), `curves.png` |
| `sample.py` | `forward.png`, `reverse.png`, `samples.png` + sampling time |

`mnist_data.py` comes from `week_4/module_1`.

```bash
python train.py    # ~10 min on the RTX 4050
python sample.py
```
Outputs go to `outputs/week_5_module_1/`.

## Try / answer
1. `forward.png` (top row: clean, bottom row: t=999). At about which t can you no longer tell which
   digit it is? With this linear schedule, what fraction of the 1000 steps is spent on images that
   are already unrecognizable?
2. `reverse.png` (left: pure noise, right: final). In which order does the digit appear: rough blob,
   which digit it is, stroke edges? Compare with your DCGAN answer (week 4 module 2, Q1).
3. `curves.png` right: the loss is **highest at small t**, where there's barely any noise. Why is guessing
   the noise hardest when there's very little of it? Does that mean the model is bad at the last steps?
4. Why GroupNorm instead of BatchNorm here? Think about week 3 module 4 Q4, and about sampling a single image.
5. Remove the skip connections: in `UNet.body`, don't `cat` `s1`/`s2`, and fix the `dec1`/`dec2`
   input channels. What happens to the loss and the samples? What do skips carry that the 8×8 middle can't?
6. Try sampling with fewer steps the naive way: in `Diffusion.sample`, loop over `range(T - 1, -1, 10)`
   (100 steps) with the same update. What do you get, and why doesn't skipping steps just work?
   (Module 2 fixes this with DDIM.)
7. Compare with the DCGAN (week 4 module 2): training time, sampling time per image (printed by
   `sample.py`), and how much each training curve tells you. Which would you rather debug?
