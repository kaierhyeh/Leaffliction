#!/usr/bin/env python3
import argparse
import random
import shutil
import sys
from pathlib import Path

import torch
import torchvision.datasets as datasets
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import Augmentation as ag
from model import BASE, DEVICE, LeafCNN, make_transform


def arg_parser():
    parser = argparse.ArgumentParser(
        description="Train a model to classify leaf diseases")
    parser.add_argument(
        "directory", nargs="?",
        help="All in one: split, balance, train and zip the dataset "
             "(output in -dst, default <directory>_learnings)")
    parser.add_argument(
        "-src", help="The dataset's directory (one subfolder per class)")
    parser.add_argument("-dst", help="The dataset's copy destination")
    parser.add_argument(
        "-train",
        help="Train model on the given splitted train/validation dataset.")
    parser.add_argument("-trans", help="Mask the set.")
    parser.add_argument("-eval", help="Evaluating")
    return parser.parse_args()


def find_classes(src: Path) -> dict[str, tuple[Path, list[Path]]]:
    """Every folder holding images, at any depth, is a class."""
    classes = {}
    for folder, files in ag.images_by_class(src).items():
        if folder.name in classes:
            raise ValueError(f"{folder}: class {folder.name} found twice")
        if any(folder.is_relative_to(other) or other.is_relative_to(folder)
               for other, _ in classes.values()):
            raise ValueError(f"{folder}: class folders cannot be nested")
        classes[folder.name] = (folder, files)
    if len(classes) < 2:
        raise ValueError(f"{src}: need at least 2 classes")
    return classes


def split_dataset(src: Path, dst: Path,
                  val_ratio: float = 0.2, seed: int = 40):
    """Copy each class of src into dst/train and dst/validation."""
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        raise NotADirectoryError(f"{src}: expected a directory")
    if dst.exists():
        if not dst.is_dir():
            raise NotADirectoryError(f"{dst}: is a file, expected a directory")
        if any(dst.iterdir()):
            raise FileExistsError(f"{dst}: directory not empty")
    if dst.resolve().is_relative_to(src.resolve()):
        raise ValueError(f"{dst}: cannot be inside {src}")
    rng = random.Random(seed)
    for name, (folder, files) in find_classes(src).items():
        files = files.copy()
        rng.shuffle(files)
        cut = int(len(files) * val_ratio)
        for i, f in enumerate(files):
            part = "validation" if i < cut else "train"
            out = dst / part / name / f.name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out)
    return list(ag.images_by_class(src).items())


def evaluate(model, loader) -> float:
    model.eval()                                  # coupe le Dropout
    correct = total = 0
    with torch.no_grad():  # pas de gradients : plus rapide
        for data, targets in loader:
            data, targets = data.to(DEVICE), targets.to(DEVICE)
            correct += (model(data).argmax(1) == targets).sum().item()
            total += targets.size(0)
    return correct / total


def channel_stats(folder: Path) -> tuple[list[float], list[float]]:
    """Per-channel mean and std over every pixel of the images in folder."""
    loader = DataLoader(datasets.ImageFolder(folder, transform=BASE),
                        batch_size=256)
    total = torch.zeros(3)
    total_sq = torch.zeros(3)
    n = 0
    for x, _ in loader:
        total += x.sum(dim=(0, 2, 3))
        total_sq += x.square().sum(dim=(0, 2, 3))
        n += x.numel() // 3  # éléments / 3 canaux = nb de pixels
    mean = total / n
    std = (total_sq / n - mean.square()).sqrt()
    return mean.tolist(), std.tolist()


def train(root: Path, n_epochs: int = 10) -> None:
    mean, std = channel_stats(root / "train")
    transform = make_transform(mean, std)
    train_dataset = datasets.ImageFolder(root / "train", transform=transform)
    val_dataset = datasets.ImageFolder(root / "validation",
                                       transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    model = LeafCNN(len(train_dataset.classes)).to(DEVICE)
    loss_func = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(n_epochs):
        model.train()                             # réactive le Dropout
        running = 0.0
        with tqdm(total=len(train_loader), ncols=100,
                  desc=f"Epoch {epoch + 1}/{n_epochs}") as bar:
            for data, targets in train_loader:
                data, targets = data.to(DEVICE), targets.to(DEVICE)
                loss = loss_func(model(data), targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running += loss.item()
                bar.update()
                bar.set_postfix(loss=f"{loss.item():.3f}")
            bar.set_postfix_str("evaluating...")
            bar.set_postfix(loss=f"{running / len(train_loader):.3f}",
                            train=f"{evaluate(model, train_loader):.1%}",
                            val=f"{evaluate(model, val_loader):.1%}")

    torch.save({"state_dict": model.state_dict(),
                "classes": train_dataset.classes,
                "mean": mean,
                "std": std}, root / "model.pt")


def create_masked_dataset(src: Path):
    import Transformation as tr  # plantcv/cv2 : ~1 s à importer
    chosen = ["Mask"]
    image_list = tr.list_images(src)
    tr.transform_save(image_list, src, src.parent / "aug_trans", chosen)


def copy_examples(root: Path) -> None:
    """Copy the first image of each validation class into root/exemple.

    Class names come from ImageFolder (top-level folders), so they match
    the names saved in the checkpoint and used by predict.py.
    """
    src, dst = root / "validation", root / "exemple"
    dataset = datasets.ImageFolder(src)
    done = set()
    for path, idx in dataset.samples:
        if idx in done:
            continue
        done.add(idx)
        out = dst / dataset.classes[idx] / Path(path).name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)


def make_zip(root: Path) -> Path:
    """Zip root (model.pt + train/validation images) next to it.

    split/ → split.zip, with split/ as the top folder inside the archive.
    """
    root = root.resolve()
    archive = shutil.make_archive(str(root), "zip",
                                  root_dir=root.parent, base_dir=root.name)
    return Path(archive)


def main():
    args = arg_parser()
    random.seed(24)

    try:
        # ./train.py <dir> : toute la chaîne en un appel, comme le sujet
        if args.directory:
            src = Path(args.directory)
            dst = Path(args.dst or f"{src.resolve().name}_learnings")
            split_dataset(src, dst)
            ag.balance_dataset(dst / "train")
            train(dst, 5)
            copy_examples(dst)
            print(f"learnings saved in {make_zip(dst)}")
            return

        if args.eval:
            copy_examples(Path(args.eval))

        if args.trans:
            create_masked_dataset(Path(args.trans))
            return
        if args.train and not args.src and not args.dst:
            train(Path(args.train), 5)
            copy_examples(Path(args.train))
            archive = make_zip(Path(args.train))
            print(f"learnings saved in {archive}")
            return
        if not args.train and args.src and args.dst:
            # ag.copy_dir(args.src, args.dst)
            split_dataset(Path(args.src), Path(args.dst))
            ag.balance_dataset(Path(args.dst) / "train")

    except (OSError, ValueError, RuntimeError) as error:
        print(f"augment Erreur : {error}", file=sys.stderr)
        sys.exit(1)
    return


if __name__ == "__main__":
    main()
