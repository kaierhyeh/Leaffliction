#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import torch
from PIL import Image

import Transformation as tr
from model import DEVICE, LeafCNN, make_transform


def arg_parser():
    parser = argparse.ArgumentParser(
        description="Predict the disease of a leaf")
    parser.add_argument("image", help="Path to the leaf image")
    parser.add_argument(
        "-model", default="images_learnings/model.pt",
        help="Path to model.pt (default: images_learnings/model.pt)")
    return parser.parse_args()


def load_image(path: Path) -> Image.Image:
    EXTS = {".jpg", ".jpeg", ".png"}
    imgpath = Path(path)
    if imgpath.is_dir():
        raise IsADirectoryError(f"{imgpath}: not a file")
    if not imgpath.is_file():
        raise FileNotFoundError(f"{imgpath}: file doesnt exist")
    if imgpath.suffix.lower() not in EXTS:
        raise ValueError(f"{imgpath}: unsupported extension")
    return Image.open(imgpath)


def load_model(path: Path):
    # map_location : charge sur la bonne puce
    checkpoint = torch.load(path, map_location=DEVICE)
    classes = checkpoint["classes"]
    model = LeafCNN(len(classes)).to(DEVICE)  # 1. réseau vide, bonne taille
    model.load_state_dict(checkpoint["state_dict"])  # 2. on y verse les poids
    model.eval()  # mode examen : Dropout éteint
    transform = make_transform(checkpoint["mean"], checkpoint["std"])
    return model, classes, transform


def predict(model, classes, transform, image: Image.Image) -> str:
    # .convert : garantit 3 canaux
    # [3, 128, 128] → [1, 3, 128, 128]
    x = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        scores = model(x)
    return classes[scores.argmax(1).item()]  # numéro → nom de classe


def show_all(images: dict, prediction: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), facecolor="black")
    for ax, (title, im) in zip(axes.flat, images.items()):
        ax.axis("off")
        ax.imshow(im)
        ax.set_title(title, color="white")
    fig.suptitle(f"Class predicted : {prediction}", fontsize=16, color="green")
    plt.tight_layout()
    plt.show()


def main():
    args = arg_parser()
    try:
        image = load_image(Path(args.image))  # valide avant de charger
        model, classes, transform = load_model(Path(args.model))
        prediction = predict(model, classes, transform, image)
        print(prediction)

        # masque de Transformation.py : feuille sur fond blanc (BGR)
        masked = tr.transform(args.image, ["Mask"])["Mask"]
        show_all({"Original": image.convert("RGB"),
                  "Transformed": cv2.cvtColor(masked, cv2.COLOR_BGR2RGB)},
                 prediction)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"predict Erreur : {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
