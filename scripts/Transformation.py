#!/usr/bin/env python3
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from plantcv import plantcv as pcv
from tqdm import tqdm
# from plantcv.parallel import WorkflowInputs

EXTS = {".jpg", ".jpeg", ".png"}
TRANSFORMATIONS = {
    "blur": "Gaussian_blur",
    "mask": "Mask",
    "roi": "Roi_objects",
    "analyze": "Analyze_object",
    "landmarks": "Pseudolandmarks",
    "disease": "Disease",
    "edges": "Edges",
}


def arg_parser():
    parser = argparse.ArgumentParser(
        description="Transform an image or balance a dataset "
                    "through image augmentation")
    parser.add_argument("image", nargs="?", help="The path to the image")
    parser.add_argument("-src", help="The dataset's directory")
    parser.add_argument(
        "-dst", help="The destination path that receives the new "
                     "transformed dataset")
    group = parser.add_argument_group("transformations (default: all)")
    for key, val in TRANSFORMATIONS.items():
        group.add_argument(f"-{key}", action="store_true", help=f"only {val}")
    args = parser.parse_args()

    if args.src and args.image:
        parser.error("choose one behaviour only")
    if not args.src and not args.image:
        parser.error("choose one behaviour")
    if args.src and not args.dst:
        parser.error("Specify destination directory with -dst")
    if not args.src and args.dst:
        parser.error("Specify source directory with -src")
    return args


def show_all(images: dict):
    fig, axes = plt.subplots(2, 4, figsize=(12, 8))
    for ax, (title, im) in zip(axes.flat, images.items()):
        if im.ndim == 3:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(im, cmap="gray")            # masque / gris
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()


# give array of greyed image as img param
def gaussian_blur(gray: np.ndarray) -> np.ndarray:
    # sat = pcv.rgb2gray_hsv(img, "s")
    s_thresh = pcv.threshold.otsu(gray, 'light')
    return pcv.gaussian_blur(s_thresh, (5, 5), 0, None)


# give array of greyed image as img param
def masker(gray: np.ndarray) -> np.ndarray:
    # b = pcv.rgb2gray_lab(img, "b")
    s_thresh = pcv.threshold.otsu(gray, 'light')
    mask = pcv.fill(s_thresh, 200)
    return pcv.fill_holes(mask)


def draw_roi_objects(
        img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """img : BGR uint8, mask : 0/255.

    Renvoie (figure à afficher, masque de la feuille seule).
    """
    h, w = img.shape[:2]

    # 1. ROI = toute l'image
    roi = pcv.roi.rectangle(img, 0, 0, h, w)

    # 2. Ne garder que le plus grand objet = la feuille
    kept = pcv.roi.filter(mask, roi, "largest")

    # 3. Dessiner la figure (sur une copie)
    out = img.copy()
    out[kept == 255] = (0, 255, 0)  # feuille en vert
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), (255, 0, 0), 3)   # ROI en bleu
    return out, kept


def analyseObject(img: np.ndarray, mask: np.ndarray):
    return pcv.analyze.size(img, mask)


def draw_pseudolandmarks(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """img: BGR uint8, mask: 0/255 leaf mask.

    Returns the image with landmarks drawn.
    """
    top, bottom, center_v = pcv.homology.x_axis_pseudolandmarks(
        img=img, mask=mask)
    out = img.copy()  # never draw on img itself
    groups = ((top, (255, 0, 0)),                       # blue    (BGR)
              (bottom, (255, 0, 255)),                    # magenta
              (center_v, (0, 128, 255)))                  # orange
    for points, color in groups:
        for x, y in np.array(points).reshape(-1, 2):    # (20, 1, 2) → (20, 2)
            # radius 3, filled
            cv2.circle(out, (int(x), int(y)), 3, color, -1)
    return out


def list_images(folder) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        raise NotADirectoryError(f"{folder}: Directory does not exist.")
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder}: expected a directory")
    return sorted(file for file in folder.rglob("*")
                  if file.is_file() and file.suffix.lower() in EXTS)


def transform(name, chosen=None) -> dict[str, np.ndarray]:
    source = Path(name)
    if not source.exists():
        raise FileNotFoundError(f"{source}: no such file")
    if not source.is_file():
        raise FileNotFoundError(f"{source}: file doesnt exist")
    if source.suffix.lower() not in EXTS:
        raise ValueError(f"{source}: unsupported extension")
    img, path, filename = pcv.readimage(str(source), mode='rgb')
    gray_b = pcv.rgb2gray_lab(img, "b")
    mask = masker(gray_b)
    roi_img, leaf = draw_roi_objects(img, mask)
    steps = {
        "Gaussian_blur": lambda: gaussian_blur(gray_b),
        "Mask": lambda: pcv.apply_mask(img, mask, "white"),
        "Roi_objects": lambda: roi_img,
        "Analyze_object": lambda: analyseObject(img, leaf),
        "Pseudolandmarks": lambda: draw_pseudolandmarks(img, leaf),
        "Disease": lambda: draw_disease(img, leaf),
        "Edges": lambda: pcv.canny_edge_detect(
            pcv.apply_mask(img, leaf, "white")),
    }
    names = chosen or steps.keys()  # rien de choisi → tout
    return {name: steps[name]() for name in names}


def process_one(image: Path, src: Path, dst: Path, chosen) -> None:
    for transname, transedimage in transform(image, chosen).items():
        name = image.stem + "_" + transname + image.suffix
        save_image(transedimage, dst / image.relative_to(src).with_name(name))


def transform_save(files: list[Path], srcname, dstname, chosen):
    src, dst = Path(srcname), Path(dstname)
    dst.mkdir(parents=True, exist_ok=True)
    if not os.access(dst, os.W_OK | os.X_OK):
        raise PermissionError(f"{dst}: no write permission")
    worker = partial(process_one, src=src, dst=dst, chosen=chosen)
    with ProcessPoolExecutor() as pool:
        list(tqdm(pool.map(worker, files, chunksize=16),
                  total=len(files), ncols=100,
                  desc="Transforming", unit="img"))


def save_image(img: np.ndarray, dst: Path) -> None:
    """img: BGR uint8. Creates the parent folder if needed."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        dst.unlink(missing_ok=True)
        raise OSError(f"{dst}: could not write image")


def draw_disease(img: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """img: BGR uint8, leaf: 0/255 leaf mask.

    Circles brown/red spots, writes the % of leaf affected.
    """
    a = pcv.rgb2gray_lab(img, "a")  # green (low) ↔ red/brown (high)
    spots = pcv.threshold.binary(a, 125, "light")       # brown/red pixels
    inner = pcv.erode(leaf, 9, 1)  # drop the leaf edge and shadow
    # spots inside the leaf, no specks
    spots = pcv.fill(pcv.logical_and(spots, inner), 20)

    ratio = 100 * np.count_nonzero(spots) / max(np.count_nonzero(leaf), 1)
    out = img.copy()
    contours, _ = cv2.findContours(spots, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 0, 255), 1)  # red (BGR)
    cv2.putText(out, f"{ratio:.1f}%", (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 255), 2)
    return out


def color_histogram(img: np.ndarray) -> np.ndarray:
    """img: BGR uint8. Computes the leaf mask itself.

    Returns the plot as a BGR image.
    """
    mask = masker(pcv.rgb2gray_lab(img, "b"))
    _, leaf = draw_roi_objects(img, mask)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    channels = {
        "blue": img[..., 0], "green": img[..., 1], "red": img[..., 2],
        "hue": hsv[..., 0], "saturation": hsv[..., 1], "value": hsv[..., 2],
        "lightness": lab[..., 0], "green-magenta": lab[..., 1],
        "blue-yellow": lab[..., 2],
    }
    n = np.count_nonzero(leaf)
    fig, ax = plt.subplots()
    for name, ch in channels.items():
        hist = cv2.calcHist([ch], [0], leaf, [256], [0, 256]).ravel() * 100 / n
        ax.plot(hist, label=name)
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Proportion of pixels (%)")
    ax.legend(title="color Channel")
    return fig


def show_image(img: np.ndarray, title: str) -> None:
    plt.figure(title)                                     # new window, titled
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")


def main():
    args = arg_parser()
    start = time.perf_counter()

    # Transform all the folder
    if (args.src):
        try:
            chosen = [name for flag, name in TRANSFORMATIONS.items()
                      if getattr(args, flag)]
            image_list = list_images(args.src)
            transform_save(image_list, args.src, args.dst, chosen)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"trans Erreur : {error}", file=sys.stderr)
            sys.exit(1)

    # transform and display only the entry
    else:
        try:
            pcv.params.line_thickness = 2
            if not Path(args.image).exists():
                raise FileNotFoundError(f"{args.image}: no such file")
            img, path, filename = pcv.readimage(args.image, mode='rgb')
            transdic = {}
            transdic.update({"Original": img})
            transdic.update(transform(args.image))
            show_all(transdic)

            color_histogram(transdic["Original"])
            plt.show()
        except (OSError, ValueError, RuntimeError) as error:
            print(f"trans Erreur : {error}", file=sys.stderr)
            sys.exit(1)
    print(f"Temps écoulé : {time.perf_counter() - start:.2f} s")
    return


if __name__ == "__main__":
    main()
