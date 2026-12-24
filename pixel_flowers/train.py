"""Train the conditional flower GAN (hinge + spectral norm + projection D + DiffAugment + EMA).

    python train.py            # v4: 128px heads (models/gan128.py), resumes from gan_v4_checkpoint.pth
    python train.py --v3       # v3: the 64px pair on the v3 data, resumes from gan_checkpoint.pth
    python train.py --status   # from another terminal: step, speed, ETA, latest losses, newest sample grid

Writes progress grids (row = class, column = same noise, from the EMA generator), EMA snapshots
every SNAPSHOT_EVERY steps for evaluate.py, and a resumable checkpoint every SAVE_EVERY steps.
Everything it prints also goes to outputs/pixel_flowers/train_v4.log (`tail -f` it), and the latest
numbers to train_v4_status.json (what --status reads).
"""
import argparse
import datetime
import json
import time

import torch
from torchvision.utils import save_image

from config import (CHECKPOINT_PATH, NOISE_DIM, NUM_CLASSES, IMAGE_SIZE, OUTPUT_DIR, PROGRESS_DIR, SNAPSHOT_DIR,
                    V4_CHECKPOINT, V4_PROGRESS_DIR, V4_SIZE)
from data import load_dataset, to_float
from gan_tricks import hinge_d_loss, hinge_g_loss, diff_augment, EMA
from models.discriminator import FlowerDiscriminator
from models.gan128 import Discriminator128, Generator128
from models.generator import FlowerGenerator

LR_D, LR_G = 4e-4, 1e-4   # TTUR: D learns faster than G
BETAS = (0.0, 0.9)
SAVE_EVERY = 2000
SNAPSHOT_EVERY = 5000   # keep EMA weights from along the way: the last step isn't always the best

VERSIONS = {
    "v3": dict(gen=FlowerGenerator, disc=FlowerDiscriminator, size=IMAGE_SIZE, dataset="v3", steps=40_000, batch=64,
               amp=False, mode_seeking=0.0,
               checkpoint=CHECKPOINT_PATH, progress=PROGRESS_DIR, snapshot="ema_step", sample_every=500,
               log=OUTPUT_DIR / "train.log", status=OUTPUT_DIR / "train_v3_status.json"),
    # batch 32 + bf16 autocast (1.75x faster than fp32, half the memory, on the RTX 4050): ~9.5 it/s.
    # 80k steps = 2.56M images seen, the same as v3 (40k x 64); resume with --steps 120000 if FD still improves
    # mode_seeking: without it the 128px G mostly ignored its noise (noise variety 0.06-0.12 at 1-2k steps,
    # v3: 0.29); with weight 1: 0.46-0.54 and a healthy D gap (measured in pilots)
    "v4": dict(gen=Generator128, disc=Discriminator128, size=V4_SIZE, dataset="v4", steps=80_000, batch=32,
               amp=True, mode_seeking=1.0,
               checkpoint=V4_CHECKPOINT, progress=V4_PROGRESS_DIR, snapshot="ema_v4_step", sample_every=1000,
               log=OUTPUT_DIR / "train_v4.log", status=OUTPUT_DIR / "train_v4_status.json"),
}


def mode_seeking_loss(fake, z):
    """MSGAN (Mao et al. 2019): two noise vectors with the same label should give different images.
    The batch's two halves share labels; loss = 1 / mean(|G(z1) - G(z2)| / |z1 - z2|), small when G
    reacts to its noise. Fights a conditional G drawing one flower per class whatever the noise."""
    half = len(z) // 2
    ratio = (fake[:half] - fake[half:]).float().abs().mean(dim=[1, 2, 3]) / (z[:half] - z[half:]).abs().mean(dim=1)
    return 1 / (ratio.mean() + 1e-5)


def random_flip(x):
    """Real-data augmentation: a mirrored flower is still a real flower (unlike DiffAugment,
    G is allowed to learn this one, so it's applied to real images only)."""
    flip = torch.rand(x.size(0), device=x.device) < 0.5
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)


def stuck(history):
    """The collapse the first v4 pilots hit: D can't tell real from fake at all (gap ~0, D loss exactly 2.0)."""
    recent = history[-10:]
    return len(recent) == 10 and all(abs(h["d_real"] - h["d_fake"]) < 0.01 and abs(h["loss_d"] - 2) < 0.005
                                     for h in recent)


def show_status(cfg):
    """python train.py --status: read what the running (or last) training wrote."""
    if not cfg["status"].exists():
        raise SystemExit(f"no {cfg['status'].name} yet: training hasn't reached step 100 (or hasn't started)")
    st = json.loads(cfg["status"].read_text())
    age = time.time() - st["time"]
    last = st["history"][-1]
    print(f"step {st['step']}/{st['steps']} ({100 * st['step'] / st['steps']:.1f}%), {st['rate']:.1f} it/s, "
          f"~{st['eta_min']:.0f} min left (ETA {st['eta_clock']})")
    print(f"last update {age:.0f} s ago" + ("  <- training probably stopped" if age > 120 and st["step"] < st["steps"] else ""))
    print(f"losses: D {last['loss_d']:.3f}  G {last['loss_g']:.3f}  mode-seeking {last['ms']:.3f} | "
          f"D(real) {last['d_real']:+.2f}  D(fake) {last['d_fake']:+.2f}")
    gaps = [h["d_real"] - h["d_fake"] for h in st["history"][-10:]]
    print(f"D gap over the last {len(gaps)} reports: {sum(gaps) / len(gaps):+.3f} (healthy: around +0.1 to +0.5)")
    if stuck(st["history"]):
        print("WARNING: D can't tell real from fake (gap ~0, D loss = 2.000): the collapse from the pilots. Stop and check.")
    print(f"newest grid: {st['latest_grid']}" if st.get("latest_grid") else "no sample grid yet")
    print(f"last snapshot: {st['latest_snapshot']}" if st.get("latest_snapshot") else "no snapshot yet")
    print(f"full log: {cfg['log']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3", action="store_true", help="train the 64px v3 GAN instead of v4")
    parser.add_argument("--steps", type=int, default=None, help="override the number of steps")
    parser.add_argument("--status", action="store_true", help="print the progress of a running training and exit")
    args = parser.parse_args()
    version = "v3" if args.v3 else "v4"
    cfg = VERSIONS[version]
    if args.status:
        return show_status(cfg)
    steps = args.steps or cfg["steps"]
    cfg["log"].parent.mkdir(parents=True, exist_ok=True)
    log_file = open(cfg["log"], "a", buffering=1)  # line-buffered: tail -f sees every line as it's written

    def log(message):
        line = f"{datetime.datetime.now():%H:%M:%S} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")

    status = dict(steps=steps, history=[], latest_grid=None, latest_snapshot=None)
    batch = cfg["batch"]
    # bf16 autocast for the forward passes; weights, optimizer state, EMA and losses stay fp32
    autocast = lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["amp"] and device.type == "cuda")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True  # TF32 matmuls/convs: ~2x faster on RTX cards, fine for GANs
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cfg["progress"].mkdir(parents=True, exist_ok=True)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    x, y = load_dataset(device, cfg["size"], cfg["dataset"], uint8=True)
    log(f"=== {version}: {len(x)} images at {cfg['size']}px ("
        + ", ".join(f"{(y == i).sum().item()}" for i in range(NUM_CLASSES)) + f"), {steps} steps, batch {batch}, "
        f"bf16 {cfg['amp'] and device.type == 'cuda'}, mode seeking {cfg['mode_seeking']}, on {device}")

    gen = cfg["gen"](NOISE_DIM, NUM_CLASSES).to(device)
    disc = cfg["disc"](NUM_CLASSES).to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=LR_G, betas=BETAS)
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR_D, betas=BETAS)
    ema = EMA(gen)

    # Fixed grid inputs: 8 noise vectors (columns) x 5 classes (rows)
    gen_seed = torch.Generator(device=device).manual_seed(0)
    fixed_z = torch.randn(8, NOISE_DIM, device=device, generator=gen_seed).repeat(NUM_CLASSES, 1)
    fixed_labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(8)

    start_step = 0
    if cfg["checkpoint"].exists():
        ckpt = torch.load(cfg["checkpoint"], map_location=device)
        gen.load_state_dict(ckpt["gen"])
        disc.load_state_dict(ckpt["disc"])
        ema.model.load_state_dict(ckpt["ema"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        start_step = ckpt["step"]
        log(f"resumed from step {start_step} ({cfg['checkpoint'].name})")
        if cfg["status"].exists():  # keep the loss history across restarts
            status["history"] = json.loads(cfg["status"].read_text()).get("history", [])

    def save(path, **extra):
        torch.save(dict(step=step, arch=version, ema=ema.model.state_dict(), **extra), path)

    start = time.time()
    for step in range(start_step + 1, steps + 1):
        idx = torch.randint(0, len(x), (batch,), device=device)
        real, labels = random_flip(to_float(x[idx])), y[idx]
        fake_labels = labels
        if cfg["mode_seeking"]:  # pairs of fakes with the same label for the mode-seeking term
            fake_labels = torch.cat([labels[:batch // 2], labels[:batch // 2]])
        z = torch.randn(batch, NOISE_DIM, device=device)

        # D step: real -> above +1, fake -> below -1, both seen through DiffAugment
        with autocast():
            fake = gen(z, fake_labels)
            real_logits = disc(diff_augment(real), labels).float()
            fake_logits = disc(diff_augment(fake.detach()), fake_labels).float()
        loss_d = hinge_d_loss(real_logits, fake_logits)
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()

        # G step
        with autocast():
            gen_logits = disc(diff_augment(fake), fake_labels).float()
        loss_g = hinge_g_loss(gen_logits)
        ms = mode_seeking_loss(fake, z) if cfg["mode_seeking"] else torch.zeros((), device=device)
        loss_g = loss_g + cfg["mode_seeking"] * ms
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        ema.update(gen)

        if step % 100 == 0:
            rate = (step - start_step) / (time.time() - start)
            eta = (steps - step) / rate / 60
            numbers = dict(step=step, loss_d=loss_d.item(), loss_g=loss_g.item(), ms=ms.item(),
                           d_real=real_logits.mean().item(), d_fake=fake_logits.mean().item())
            log(f"step {step}/{steps} ({rate:.1f} it/s, {eta:.0f} min left) | D {numbers['loss_d']:.3f}  "
                f"G {numbers['loss_g']:.3f}  MS {numbers['ms']:.3f} | D(real) {numbers['d_real']:+.2f}  "
                f"D(fake) {numbers['d_fake']:+.2f}")
            status["history"] = (status["history"] + [numbers])[-500:]
            if stuck(status["history"]) and step % 1000 == 0:
                log("WARNING: D can't tell real from fake for 1000 steps (gap ~0, D loss = 2.000): the collapse from the pilots")
            eta_clock = (datetime.datetime.now() + datetime.timedelta(minutes=eta)).strftime("%H:%M")
            status.update(step=step, rate=rate, eta_min=eta, eta_clock=eta_clock, time=time.time())
            cfg["status"].write_text(json.dumps(status))

        if step % cfg["sample_every"] == 0:
            grid = cfg["progress"] / f"step_{step:06d}.png"
            with torch.no_grad():
                save_image((ema.model(fixed_z, fixed_labels) + 1) / 2, grid, nrow=8)
            status["latest_grid"] = str(grid)
            log(f"sample grid: {grid}")

        if step % SNAPSHOT_EVERY == 0:
            snapshot = SNAPSHOT_DIR / f"{cfg['snapshot']}_{step:06d}.pth"
            save(snapshot)
            status["latest_snapshot"] = str(snapshot)
            log(f"snapshot: {snapshot.name}")

        if step % SAVE_EVERY == 0 or step == steps:
            save(cfg["checkpoint"], gen=gen.state_dict(), disc=disc.state_dict(),
                 opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict())
            log(f"checkpoint saved at step {step} (a restart resumes from here)")
    log(f"=== done: {steps} steps. Next: python evaluate.py ../outputs/pixel_flowers/snapshots/{cfg['snapshot']}_*.pth")
    if "rate" in status:  # (a restart of a finished run trains nothing and has no new numbers)
        cfg["status"].write_text(json.dumps(status))


if __name__ == "__main__":
    main()
