# Leaffliction

Leaffliction looks at a photo of an apple or grape leaf and tells you which
disease it has, if any. Along the way it analyses the dataset, balances it with
augmented images and highlights the leaf with image transformations.

## Quick start

### 1. Requirements

- Python **3.12** (not 3.13+: the pinned `scipy 1.15.3` has no wheel for 3.14
  and would fail to build)
- About 3 GB of free disk space (PyTorch and PlantCV are big)

### 2. Create and activate a virtual environment

A virtual environment (venv) is a private folder of Python packages for this
project only, so nothing gets installed system-wide.

With uv:

```bash
uv python pin 3.12
uv sync --python 3.12
```

Without uv (needs `python3.12` installed on your system):

```bash
python3.12 -m venv .venv       # create it once
source .venv/bin/activate      # activate it (every new terminal)
pip install --upgrade pip
pip install -r requirements.txt
```

Your prompt now starts with `(.venv)`. Type `deactivate` to leave it.
With uv, prefix commands with `uv run` (for example
`uv run scripts/train.py …`) instead of activating.

### 3. Get the dataset

Download the leaves dataset and unzip it at the root of the repository, so you
get one folder per class:

```
images/
├── Apple_Black_rot/
├── Apple_healthy/
├── Apple_rust/
├── Apple_scab/
├── Grape_Black_rot/
├── Grape_Esca/
├── Grape_healthy/
└── Grape_spot/
```

The dataset is **not** in git (the subject forbids it).

### 4. Run the pipeline

```bash
python scripts/Distribution.py images                     # 1. look at the data
python scripts/Augmentation.py "images/Apple_rust/image (1).JPG"  # 2. augment
python scripts/Transformation.py "images/Apple_rust/image (1).JPG" # 3. transform
python scripts/train.py images                            # 4. train
python scripts/predict.py "images/Apple_rust/image (1).JPG"   # 5. predict
```

### 5. Check the signature

`signature.txt` holds the SHA-1 of the learnings archive. To check it:

```bash
sha1sum images_learnings.zip      # Linux
shasum images_learnings.zip       # macOS
```

---

## The scripts

### `Distribution.py` — how many photos of each disease?

```bash
python scripts/Distribution.py <dataset_dir>
```

Before teaching anything to a model, you want to know what you are feeding it.
This script counts the images in each class folder and groups the classes by
plant type, using the start of the folder name (`Apple_rust` → `Apple`). For
each plant it opens one window with a **pie chart** (the share of each class)
and a **bar chart** (the raw counts).

You will quickly notice the classes are unequal: some diseases have far more
photos than others. A model trained on that would get lazy and favour the big
classes. That is why the next step exists.

### `Augmentation.py` — make new photos out of old ones

```bash
python scripts/Augmentation.py <image>                     # show the variants
python scripts/Augmentation.py -src <dataset_dir> -dst <output_dir>  # balance
```

Taking more photos of leaves is expensive; tweaking the ones you have is free.
A leaf that is flipped, rotated or slightly blurred is still the same leaf with
the same disease, but to a model it looks like a new example.

- **One image:** shows the original next to its variants (flip, rotation,
  skew, shear, crop, distortion, contrast, blur, projection) and saves them
  in an `augmented_directory/` folder next to the original.
- **A whole dataset:** copies it to `-dst`, then adds randomly augmented
  images to the small classes until every class has as many images as the
  largest one. The dataset is now **balanced**.

### `Transformation.py` — help the eye (and the model) see the disease

```bash
python scripts/Transformation.py <image>                   # show everything
python scripts/Transformation.py -src <dir> -dst <dir> [-mask -blur …]
```

A raw photo contains a leaf, but also a background, shadows and noise. This
script uses [PlantCV](https://plantcv.org/) to isolate the leaf and extract
useful information from it:

| Transformation  | What it shows |
|-----------------|---------------|
| Gaussian blur   | the leaf shape as a smooth black-and-white silhouette |
| Mask            | the leaf alone, on a white background |
| ROI objects     | the region of interest, with the leaf painted green |
| Analyze object  | the leaf outline and its measured size and shape |
| Pseudolandmarks | reference points along the edges and middle of the leaf |
| Disease         | brown/red spots circled, with the % of the leaf affected |
| Edges           | the outlines found inside the leaf |

It also plots a **colour histogram**: how much of each colour the leaf
contains. Sick leaves have more brown and yellow than healthy ones.

With `-src`/`-dst`, it applies the chosen transformations (all of them by
default) to every image of a folder and saves the results, in parallel on all
CPU cores.

### `model.py` — the brain, shared by training and prediction

Not a script you run. It holds what `train.py` and `predict.py` must agree on:

- **the preprocessing:** every image is resized to 128×128 pixels, turned into
  numbers and normalised (each colour channel is centred around 0);
- **the network, `LeafCNN`:** a small *convolutional neural network*. Its four
  convolution blocks act like a stack of filters: the first ones detect simple
  patterns (edges, colour patches), the later ones combine them into more
  complex shapes (spots, veins, rot). A final classifier turns those features
  into one score per disease, and the highest score wins.

### `train.py` — teach the model

```bash
python scripts/train.py <dataset_dir>
```

Each folder that holds images, at any depth, is one class, named after the
folder: `leaves` and `leaves/images` give the same 8 classes. The script stops
with an error if it finds fewer than 2 classes, two folders with the same
name, or a class folder inside another one.

This is where learning happens, in a few steps:

1. **Split** the original photos: 80 % for training, 20 % for validation.
   The validation photos are put aside and never shown to the model while it
   learns, so they give an honest exam at the end.
2. **Balance** the training part with augmented images (see above). Only the
   training part: augmenting the validation set would be cheating.
3. **Train** the network for a few *epochs* (passes over all training
   images). At each step the model guesses, measures how wrong it was (the
   *loss*) and nudges its weights to be a little less wrong next time.
   After each epoch it prints its accuracy on training and validation images.
4. **Save** the weights, the class names and the normalisation statistics in
   `model.pt`, copy one example image per class, then zip everything into
   `<dataset_dir>_learnings.zip`.

The goal of the subject is a validation accuracy above 90 % on at least 100
images.

### `predict.py` — ask the model

```bash
python scripts/predict.py <image> [-model <model.pt>]
```

By default the model is read from `images_learnings/model.pt`, which is where
`train.py images` (or unzipping `images_learnings.zip`) puts it. Use `-model`
to point to another one.

Loads the trained model, prepares the photo exactly like during training and
asks the network which disease it sees. A window then shows the original
photo, its transformed (masked) version and the predicted class, which is also
printed in the terminal.

---

## Code style

All scripts follow [flake8](https://flake8.pycqa.org/):

```bash
flake8 scripts/
```
