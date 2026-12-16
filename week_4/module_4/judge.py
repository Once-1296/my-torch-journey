"""A FashionMNIST classifier used as a GAN score: "of 1000 generated Sneakers, how many does
a good classifier call Sneaker?" Trained once on the FULL dataset, then saved.

Real GAN papers use FID (Inception-network statistics). This is the same idea, but simpler.
"""
import torch
import torch.nn as nn

from constants import MODULE_DIR
from mnist_data import load, batches

JUDGE_FILE = MODULE_DIR / "judge.pth"


def make_judge():
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), nn.Flatten(), nn.Linear(128 * 4 * 4, 10))


def get_judge(device):
    judge = make_judge().to(device)
    if JUDGE_FILE.exists():
        judge.load_state_dict(torch.load(JUDGE_FILE, map_location=device))
        return judge.eval()

    print("Training the judge classifier (once)...")
    x, y = load("fashion", device=device)
    x_test, y_test = load("fashion", train=False, device=device)
    opt = torch.optim.Adam(judge.parameters(), lr=1e-3)
    for epoch in range(5):
        judge.train()
        for xb, yb in batches(x, y, 128):
            loss = nn.functional.cross_entropy(judge(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    judge.eval()
    with torch.no_grad():
        acc = (judge(x_test).argmax(1) == y_test).float().mean().item() * 100
    print(f"Judge test accuracy: {acc:.1f}%")
    torch.save(judge.state_dict(), JUDGE_FILE)
    return judge


@torch.no_grad()
def judge_accuracy(judge, gen, noise_dim, device, n_per_class=100):
    """% of generated images the judge assigns to the class they were generated for."""
    labels = torch.arange(10, device=device).repeat_interleave(n_per_class)
    fake = gen(torch.randn(len(labels), noise_dim, device=device), labels)
    return (judge(fake).argmax(1) == labels).float().mean().item() * 100
