"""2-fold cross-validated audit: every image is scored by a model that never trained on it.

    model_A = fresh, trained on half A  ->  scores half B
    model_B = fresh, trained on half B  ->  scores half A

Writes outputs/week_3_module_3/crossval_audit.csv + crossval_audit_<class>.png.
pixel_flowers/preprocess/clean.py reads this CSV to skip junk images.
"""
from torch.utils.data import DataLoader

from constants import RAW_DIR, IMG_SIZE, BATCH_SIZE, NUM_WORKERS
from dataset import list_images, train_val_split, FlowerDataset, make_transform
from training import get_device
from model import build_model
from train_and_save import train_two_phase
from audit import predict_all, write_report


def main():
    device = get_device()
    samples = list_images(RAW_DIR)
    half_a, half_b = train_val_split(samples, val_fraction=0.5)

    probs, splits = {}, {}  # path -> softmax probs / which fold scored it
    for fold, (train_half, score_half) in enumerate([(half_a, half_b), (half_b, half_a)]):
        print(f"\n===== Fold {fold}: train on {len(train_half)}, score {len(score_half)}")
        model = build_model().to(device)  # FRESH every fold, must never see score_half
        train_loader = DataLoader(FlowerDataset(train_half, make_transform(IMG_SIZE, augment=True)),
                                  batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
        score_loader = DataLoader(FlowerDataset(score_half, make_transform(IMG_SIZE, augment=False)),
                                  batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
        train_two_phase(model, train_loader, score_loader, device)

        for (path, _), p in zip(score_half, predict_all(model.eval(), score_half, device)):
            probs[path] = p
            splits[path] = f"fold{fold}"

    write_report(samples, [probs[path] for path, _ in samples], splits, "crossval_audit")


if __name__ == "__main__":
    main()
