1. Overall blob shape, which digit it is then thickness
2. Because then a perfect discriminator will almost always flag as generator won't be perfect. We need to accomodate noise.
3. The curve partially flips at 10x stronger LR and fully flips at 10x weaker one. The images also stay noisy blob shapes in the 10x weaker one, while remaining somewhat recognizable in 10x stronger one.
4. Yea the loss crashes to 0 and D real stays at 1, cos detach is needed for the D fake stats.
5. yea i can see 3 being drawn in the same way almost always
6. could not get it to work, see `model.py`.


---
## Review notes (appended)

**1. ✅ Right**, and it's the usual order for GANs: low frequencies (blob, position, brightness) come
first and fine detail last. Keep this answer in mind for week 5. Diffusion builds images in the same
coarse-to-fine order, but you can *watch* it happen inside a single sample.

**2. ⚠️ The intuition is there, but the reason is about gradients.** G never sees a real image. Everything
it learns arrives as D's gradient, "move this pixel this way to look more real". A perfect D outputs
D(G(z)) ≈ 0 for every fake with a saturated sigmoid, so its output barely changes when the fake changes
a little. Then:
- With the original loss `log(1 - D(G(z)))`, the gradient is ~0 and G learns nothing.
- With the non-saturating loss used here it doesn't vanish, but it gets large and erratic: D's
  boundary is a cliff, and the direction it points doesn't say "toward real digits", only "away from here".

D(real) around 0.7 and D(fake) around 0.3 means D is still *uncertain*, so its output slopes gently toward the real
data, and that slope is the useful gradient. This is the problem hinge loss and spectral norm solve in module 4.

**3. ✅ Good observations.** What's behind them:
- **D 10× stronger:** D wins, D(real)→1 and D(fake)→0, the case from Q2. G still learns something because
  the non-saturating loss keeps a gradient alive, so the digits stay *somewhat* recognizable but noisy and unstable.
- **D 10× weaker:** D can't keep up, so D(fake) ends up *above* D(real) (your "fully flipped" curve). A D
  that's fooled by everything gives G no direction at all. Anything passes, so G never leaves the blob stage.

The lesson: neither player should win. The D lr is a dial, and module 4's TTUR (D 4e-4, G 1e-4) sets it on
purpose, *in favor* of D, once spectral norm stops D from turning into a cliff.

**4. ⚠️ It does crash, and not the way you describe.** Without the detach I get this at the **first** G step:
```
RuntimeError: Trying to backward through the graph a second time
```
`loss_d.backward()` now runs back through G as well, and frees G's saved activations on the way. The G step
then reuses the same `fake` and tries to backpropagate through G again. If you saw "D loss → 0, D(real) = 1"
instead, something else was also changed in that run. Check that you only deleted `.detach()`.

What's wrong *even if* you made it run (`loss_d.backward(retain_graph=True)`):
- D's loss gradient flows into G and asks G to make fakes **easier** to spot, the opposite of G's goal.
  Here `opt_g.zero_grad()` happens to wipe it before the G step, so the only damage is a wasted backward pass
  through G (2× compute). In a loop where the G step doesn't zero first, it would actively sabotage G.

**5. ⚠️ The observation is right, but the commented code doesn't do "5 G steps".**
```python
# for _ in range(5):
opt_g.step()
```
Calling `opt_g.step()` five times reuses the **same** gradients from one batch, so it's one big step in the
same direction (with Adam, ~5× the move), not five updates. A real G step needs fresh noise, a forward
pass and a backward pass each time:
```python
for _ in range(5):
    fake = gen(torch.randn(b, NOISE_DIM, device=device))
    loss_g = bce(disc(fake), ones)
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()
```
Why this causes collapse: with D frozen for 5 G steps, G finds the single output D currently likes most
(one particular "3") and moves *all* of z there. D then rejects it, G jumps to the next favorite, and so on.
Your "3 drawn the same way" grid is that, mode collapse. Also remove the stray comment, because as it stands the
file looks like it's running an experiment that it isn't.

**6. How to make it work.** You put each `Upsample` (×2) in front of a stride-2 conv with kernel 4, which
**halves** the size again. So no block grows anything, and the first layer gets a 2×2 input for a 4×4
kernel with no padding:
```
RuntimeError: Calculated padded input size per channel: (2 x 2). Kernel size: (4 x 4). Kernel size can't be greater than actual input size
```
After `Upsample` you want a conv that **keeps** the size: kernel 3, stride 1, padding 1, exactly module_1's
`up_block`. The first layer (1×1 → 4×4) is easiest to leave as a ConvTranspose (module_4 uses a Linear instead):
```python
def up(in_channels, out_channels):
    return [nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU()]

self.net = nn.Sequential(
    nn.ConvTranspose2d(noise_dim, 256, kernel_size=4, stride=1, padding=0, bias=False),  # 1 -> 4
    nn.BatchNorm2d(256), nn.ReLU(),
    *up(256, 128),   # 4 -> 8
    *up(128, 64),    # 8 -> 16
    nn.Upsample(scale_factor=2, mode="nearest"),
    nn.Conv2d(64, 1, kernel_size=3, padding=1),  # 16 -> 32
    nn.Tanh(),
)
```
I trained both for 15 epochs. The digits are equally good and on MNIST I can't see a checkerboard in either.
Thin white strokes on black hide it well. It's a bigger risk on smooth color gradients like the flowers, which
is why pixel_flowers v3 uses Upsample + Conv (v2 had ConvTranspose).

Before committing: restore the ConvTranspose generator (or use the fixed version above), so `dcgan.pth` and the
README match the code.
