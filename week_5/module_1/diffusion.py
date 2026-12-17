"""DDPM (Ho et al. 2020): learn to remove noise, then generate by removing noise from pure noise.

Forward process (fixed, no learning): add a little Gaussian noise T times until the image is
pure noise. Thanks to a closed form we can jump straight to any step t.
Reverse process (learned): a network looks at a noisy image x_t and the step t, and predicts
the noise that was added. Subtract a bit of it, add a little fresh noise, repeat T times.
"""
import torch
import torch.nn.functional as F


class Diffusion:
    def __init__(self, T, beta_start, beta_end, device):
        self.T = T
        # beta_t: variance of the noise added at step t. alpha_bar_t: how much of the ORIGINAL
        # image survives after t steps (1.0 at t=0, ~0 at t=T-1).
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    # 1. Forward process in one jump: x_t = sqrt(a_bar) * x0 + sqrt(1 - a_bar) * noise
    def add_noise(self, x0, t, noise):
        a_bar = self.alpha_bars[t].view(-1, 1, 1, 1)
        return a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * noise

    # 2. Training: pick a random t per image, noise it, ask the model which noise was added.
    # That's the whole loss: plain MSE, no discriminator, nothing adversarial. It really goes down.
    def loss(self, predict_noise, x0, t=None):
        if t is None:
            t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(predict_noise(self.add_noise(x0, t, noise), t), noise)

    # 3. Sampling: start from pure noise and undo one step at a time, T network calls.
    # predict_noise(x, t) -> noise estimate. A function, not a model, so module_2 can pass in
    # a guided version without changing this loop.
    @torch.no_grad()
    def sample(self, predict_noise, shape, device, record_at=()):
        """Returns the final images, plus {t: x_t} snapshots for each t in record_at."""
        x = torch.randn(shape, device=device)
        snapshots = {}
        for t in reversed(range(self.T)):
            t_batch = torch.full((shape[0],), t, device=device)
            eps = predict_noise(x, t_batch)
            alpha, a_bar, beta = self.alphas[t], self.alpha_bars[t], self.betas[t]
            # Remove the predicted noise (scaled for this step)...
            mean = (x - beta / (1 - a_bar).sqrt() * eps) / alpha.sqrt()
            # ...then add back a little fresh noise, except on the very last step
            x = mean + beta.sqrt() * torch.randn_like(x) if t > 0 else mean
            if t in record_at:
                snapshots[t] = x.clone()
        return x.clamp(-1, 1), snapshots
