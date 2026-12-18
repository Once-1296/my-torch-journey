"""Diffusion for flowers: week_5 modules 1 + 2 in one file (self-contained, no imports from week_5).

- cosine noise schedule (week_5/module_1 Q1: the linear one wastes ~60% of its steps on pure noise)
- training loss: predict the noise
- sampling: DDIM + classifier-free guidance, eps recomputed from the thresholded x0 (without it,
  guidance > 1 blows the images out). Dynamic thresholding (Imagen), not a plain clamp: at the first
  step 1/sqrt(alpha_bar) ~ 316 amplifies eps errors, and clamping each pixel pinned colors to the
  corners of the RGB cube (neon green / yellow / magenta flowers, judge accuracy 61% -> 79% at guidance 3)
"""
import math

import torch
import torch.nn.functional as F

T = 1000


class Diffusion:
    def __init__(self, device, T=T):
        self.T = T
        # Cosine schedule (Nichol & Dhariwal 2021): alpha_bar falls like cos^2, so the image fades evenly
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bars = (f / f[0]).clamp(min=1e-5)
        betas = (1 - alpha_bars[1:] / alpha_bars[:-1]).clamp(max=0.999)
        self.alpha_bars = torch.cumprod(1 - betas, dim=0).float().to(device)

    def add_noise(self, x0, t, noise):
        a_bar = self.alpha_bars[t].view(-1, 1, 1, 1)
        return a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * noise

    def loss(self, model, x0, labels):
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.add_noise(x0, t, noise), t, labels), noise)

    @torch.no_grad()
    def sample(self, model, labels, noise, guidance=5.0, steps=50):
        """DDIM with classifier-free guidance. noise: [N, 3, 64, 64] starting point (fixes the result)."""
        x = noise.clone()
        null = torch.full_like(labels, model.null_label)
        ts = torch.linspace(self.T - 1, 0, steps, device=x.device).long()
        for i, t in enumerate(ts):
            t_batch = t.expand(len(x))
            if guidance == 1:
                eps = model(x, t_batch, labels)
            else:
                cond, uncond = model(torch.cat([x, x]), torch.cat([t_batch, t_batch]),
                                     torch.cat([labels, null])).chunk(2)
                eps = uncond + guidance * (cond - uncond)
            a_bar = self.alpha_bars[t]
            a_next = self.alpha_bars[ts[i + 1]] if i + 1 < steps else torch.ones((), device=x.device)
            x0 = (x - (1 - a_bar).sqrt() * eps) / a_bar.sqrt()
            # Scale each image down by its 99.5th-percentile |value| (if above 1), then clip the rest
            s = x0.flatten(1).abs().quantile(0.995, dim=1).clamp(min=1).view(-1, 1, 1, 1)
            x0 = x0.clamp(-s, s) / s
            eps = (x - a_bar.sqrt() * x0) / (1 - a_bar).sqrt()
            x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
        return x
