"""Classifier-free guidance and the DDIM sampler.

Both plug into the same interface as module_1: predict_noise(x, t) -> noise estimate.
"""
import torch


# 1. Classifier-free guidance (Ho & Salimans 2022)
# Ask the network twice: "what noise, if this is a sneaker?" and "what noise, no label?".
# The difference points from "any item" toward "sneaker". Step further along it than the
# conditional model would:   noise = uncond + scale * (cond - uncond)
#   scale 0 -> ignore the label, 1 -> plain conditional model, >1 -> exaggerate the class.
def guided(model, labels, scale):
    null = torch.full_like(labels, model.null_label)

    def predict_noise(x, t):
        if scale == 1:
            return model(x, t, labels)
        # one batched call instead of two: [x, x] with [labels, null]
        cond, uncond = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([labels, null])).chunk(2)
        return uncond + scale * (cond - uncond)
    return predict_noise


# 2. DDIM (Song et al. 2021): same trained model, far fewer steps.
# At each step, use the noise estimate to guess the CLEAN image x0, then jump straight to
# the noise level of the next (much lower) t along that guess. No fresh noise is added, so
# the same starting noise always gives the same image (useful for a "seed" box in an app).
@torch.no_grad()
def ddim_sample(diffusion, predict_noise, shape, device, steps=50, noise=None):
    x = torch.randn(shape, device=device) if noise is None else noise.clone()
    ts = torch.linspace(diffusion.T - 1, 0, steps, device=device).long()
    for i, t in enumerate(ts):
        a_bar = diffusion.alpha_bars[t]
        a_next = diffusion.alpha_bars[ts[i + 1]] if i + 1 < steps else torch.ones((), device=device)
        eps = predict_noise(x, t.expand(shape[0]))
        x0 = ((x - (1 - a_bar).sqrt() * eps) / a_bar.sqrt()).clamp(-1, 1)  # the current guess of the clean image
        # Recompute the noise to match the CLAMPED guess. Guidance inflates eps; re-noising with the
        # raw one would push x further out each step, and the images blow out to pure white/black.
        eps = (x - a_bar.sqrt() * x0) / (1 - a_bar).sqrt()
        x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps                  # re-noise it to the next level
    return x


@torch.no_grad()
def generate(model, diffusion, labels, device, scale, steps, noise=None, chunk=250):
    """Images for the given labels, with guidance `scale` and `steps` DDIM steps.
    Works in chunks: with guidance every image is 2 in the batch, and 2000 at once won't fit in 6 GB."""
    if noise is None:
        noise = torch.randn(len(labels), 1, 32, 32, device=device)
    return torch.cat([ddim_sample(diffusion, guided(model, lb, scale), nz.shape, device, steps, nz)
                      for lb, nz in zip(labels.split(chunk), noise.split(chunk))])


@torch.no_grad()
def judge_accuracy(judge, images, labels):
    """% of images the week_4 judge classifier assigns to the class they were generated for."""
    return (judge(images).argmax(1) == labels).float().mean().item() * 100
