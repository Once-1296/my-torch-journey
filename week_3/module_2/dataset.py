"""Flower photos -> tensors.

Self-contained on purpose (no import of constants.py) so module_3, module_4 and the
pixel_flowers project can import it too.
"""
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]

# ImageNet mean/std per channel. Standard choice for photos, and REQUIRED for
# pretrained models (module_3) since they were trained on images normalized this way.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# 1. Finding the files
def list_images(raw_dir):
    """Return [(path, label), ...] for every image in raw_dir/<class>/*.jpg"""
    samples = []
    for label, class_name in enumerate(CLASSES):
        for path in sorted((Path(raw_dir) / class_name).glob("*.jpg")):
            samples.append((path, label))
    return samples


# 2. Train/validation split
# The model never trains on val images, so val accuracy tells us how well it
# generalizes to NEW images. Train accuracy alone can't tell memorizing from learning.
def train_val_split(samples, val_fraction=0.2, seed=42):
    """Stratified split: every class keeps the same train/val ratio.
    Fixed seed + same files -> same split every run, so results are comparable."""
    rng = random.Random(seed)
    train, val = [], []
    for label in range(len(CLASSES)):
        class_samples = [s for s in samples if s[1] == label]
        rng.shuffle(class_samples)
        n_val = int(len(class_samples) * val_fraction)
        val += class_samples[:n_val]
        train += class_samples[n_val:]
    return train, val


# 3. Transforms
# Augmentation = random changes applied every time an image is loaded, so the model
# sees a slightly different version each epoch. Only for training, never for validation.
def make_transform(img_size, augment):
    if augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),  # random zoom + crop
            transforms.RandomHorizontalFlip(),                          # a flipped flower is still a flower
            # No hue jitter: color is a big hint for the class (yellow sunflower vs red rose)
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize(img_size),       # shorter side -> img_size (keeps aspect ratio)
        transforms.CenterCrop(img_size),   # then cut the square out of the middle
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


# 4. The Dataset
# A Dataset only has to answer two questions: how many items? and give me item i.
# DataLoader handles batching, shuffling and parallel loading on top of that.
class FlowerDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")  # some JPEGs are grayscale/CMYK
        if self.transform:
            img = self.transform(img)
        return img, label


# 5. DataLoaders
def make_loaders(raw_dir, img_size, batch_size, augment=True, num_workers=4, val_fraction=0.2):
    train_samples, val_samples = train_val_split(list_images(raw_dir), val_fraction)
    train_data = FlowerDataset(train_samples, make_transform(img_size, augment))
    val_data = FlowerDataset(val_samples, make_transform(img_size, augment=False))

    loader_args = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),  # faster CPU -> GPU copies
        persistent_workers=num_workers > 0,     # don't respawn workers every epoch
    )
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    return train_loader, val_loader


def denormalize(x):
    """Undo Normalize so a tensor can be displayed as an image again (values 0..1)."""
    mean = torch.tensor(MEAN, device=x.device).view(-1, 1, 1)
    std = torch.tensor(STD, device=x.device).view(-1, 1, 1)
    return (x * std + mean).clamp(0, 1)
