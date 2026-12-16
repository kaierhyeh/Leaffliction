#!/usr/bin/env python3
"""Check a trained model against the subject's requirements.

Usage: eval_train.py <root>
<root> is the folder given to `train.py -train`: it holds train/,
validation/ and model.pt. Prints a report to copy-paste.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import DEVICE, LeafCNN, make_transform

EXTS = {".jpg", ".jpeg", ".png"}
AUGS = ("Flip", "Rotate", "Skew", "Shear", "Crop", "Distortion",
        "Contrast", "Blur", "Projective")


def base_stem(path: Path) -> str:
    """'image (1)_Flip1' -> 'image (1)': the original the file comes from."""
    stem = path.stem.rstrip("0123456789")
    for aug in AUGS:
        if stem.endswith("_" + aug):
            return stem[:-len(aug) - 1]
    return path.stem


def originals(folder: Path) -> set[tuple[str, str]]:
    """(class, original stem) for every image under folder."""
    return {(f.parent.relative_to(folder).as_posix(), base_stem(f))
            for f in folder.rglob("*")
            if f.is_file() and f.suffix.lower() in EXTS}


def predict_all(model, loader, desc: str = "Evaluating"):
    preds, targets = [], []
    with torch.no_grad():
        for data, target in tqdm(loader, desc=desc, ncols=100, leave=False):
            preds += model(data.to(DEVICE)).argmax(1).cpu().tolist()
            targets += target.tolist()
    return preds, targets


def section(title: str) -> None:
    print(f"\n=== {title}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", help="folder with train/, validation/, "
                                     "model.pt")
    root = Path(parser.parse_args().root)
    ok = True

    checkpoint = torch.load(root / "model.pt", map_location=DEVICE)
    classes = checkpoint["classes"]
    transform = make_transform(checkpoint["mean"], checkpoint["std"])
    train_set = datasets.ImageFolder(root / "train", transform=transform)
    val_set = datasets.ImageFolder(root / "validation", transform=transform)

    section("Classes")
    print(f"model      : {classes}")
    print(f"train      : {train_set.classes}")
    print(f"validation : {val_set.classes}")
    if not classes == train_set.classes == val_set.classes:
        print("FAIL: class lists differ, indexes do not match")
        ok = False

    section("Image counts per class (train after balancing / validation)")
    tr_count = Counter(train_set.targets)
    va_count = Counter(val_set.targets)
    for i, name in enumerate(train_set.classes):
        print(f"{name:20} {tr_count[i]:6} {va_count.get(i, 0):6}")
    print(f"{'TOTAL':20} {len(train_set):6} {len(val_set):6}")
    if len(val_set) < 100:
        print("FAIL: validation set has fewer than 100 images")
        ok = False

    section("Leak check (an original in both train and validation)")
    leaks = originals(root / "train") & originals(root / "validation")
    print(f"shared originals: {len(leaks)}")
    for cls, stem in sorted(leaks)[:10]:
        print(f"  {cls}/{stem}")
    if leaks:
        ok = False

    model = LeafCNN(len(classes)).to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    section("Accuracy")
    results = {}
    for name, dataset in (("train", train_set), ("validation", val_set)):
        loader = DataLoader(dataset, batch_size=64)
        preds, targets = predict_all(model, loader, f"Evaluating {name}")
        acc = sum(p == t for p, t in zip(preds, targets)) / len(targets)
        results[name] = (preds, targets)
        print(f"{name:10} {acc:.2%}  ({len(targets)} images)")
        if name == "validation" and acc <= 0.90:
            print("FAIL: validation accuracy must be above 90%")
            ok = False

    section("Validation accuracy per class")
    preds, targets = results["validation"]
    n = len(classes)
    matrix = [[0] * n for _ in range(n)]
    for p, t in zip(preds, targets):
        matrix[t][p] += 1
    for i, name in enumerate(classes):
        total = sum(matrix[i])
        print(f"{name:20} {matrix[i][i] / max(total, 1):7.2%}  "
              f"({matrix[i][i]}/{total})")

    section("Confusion matrix (rows = truth, columns = prediction)")
    print(" " * 4 + "".join(f"{j:6}" for j in range(n)))
    for i, row in enumerate(matrix):
        print(f"{i:<4}" + "".join(f"{v:6}" for v in row)
              + f"   {classes[i]}")

    section("Result")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
