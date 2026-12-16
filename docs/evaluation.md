# Leaffliction — Evaluation & Defense Checklist

This checklist summarizes the tests and verification steps required by `docs/en.subject.pdf` and the 42 peer-evaluation scale.

> **Note:** Datasets (`leaves.zip`, `test_images.zip`) and trained learnings (`images_learnings.zip`) are intentionally excluded from git per project rules (host them as GitHub Release assets if needed). Before running the commands below, unzip `leaves.zip` and copy its `images/` folder directly to the repository root (`./images/`), and unzip `test_images.zip` at the repository root (`./test_images/`).

---

## 0. Setup, Signature, Norm Check & Activation

### Environment setup
With `uv` (recommended — automatically downloads Python 3.12 and creates .venv without touching your system Python):
```bash
uv sync --python 3.12
```
<details>
<summary>Or with <code>venv</code> + <code>pip</code>.</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

</details>

### Prepare the dataset
Unzip `leaves.zip` and copy the `images/` folder inside it directly to the repository root (so `./images/` contains the class folders `Apple_healthy/`, `Grape_spot/`, etc.):
```bash
unzip leaves.zip
# Ensure images/ is directly at the repo root (./images/<class_name>/)
ls ./images
```

### Verify dataset / learnings signature (mandatory)
Compare the SHA-1 hash of the learnings `.zip` archive with `signature.txt`:
```bash
sha1sum images_learnings.zip   # Linux
shasum images_learnings.zip    # macOS
cat signature.txt
```
If the hashes differ, the evaluation fails immediately.

### Verify Python Norm (`flake8`)
```bash
pip install flake8		# if you're using pip
flake8 scripts/
source .venv/bin/activate
```
Must produce **0 warnings / 0 errors**.

### Activate
```bash
source .venv/bin/activate

# deactivate the virtual environment
deactivate
```

---

## 1. Part 1 — Analysis of the Data Set

```bash
./scripts/Distribution.py ./images
# or for a single plant folder:
./scripts/Distribution.py ./Apple
```
**Expected:**
- Opens a pie chart and bar chart for each plant type.
- Labels match the subdirectory names.

---

## 2. Part 2 — Data Augmentation

### Single-image mode
```bash
./scripts/Augmentation.py "./images/Apple_healthy/image (1).JPG"
rm -rf augmented_directory		# Delete the image set for test
```
**Expected:**
- Displays original + augmented variants (at least 6 types; this implementation generates 9: `Flip`, `Rotate`, `Skew`, `Shear`, `Crop`, `Distortion`, `Contrast`, `Blur`, `Projective`).
- Saves files named `<stem>_<Augmentation><ext>` (e.g., `image (1)_Flip.JPG`, `image (1)_Rotate.JPG`, ...).

### Dataset balancing mode
```bash
./scripts/Augmentation.py -src ./images -dst ./augmented_directory
```
**Additional Part 1 verification on balanced dataset:**
```bash
./scripts/Distribution.py ./augmented_directory
```
**Expected:**
- Every class within each plant type now has an equal number of images (equal pie slices).

---

## 3. Part 3 — Image Transformation

### Help / usage
```bash
./scripts/Transformation.py -h
```

### Single-image mode
```bash
./scripts/Transformation.py "./images/Apple_healthy/image (1).JPG"
```
**Expected:**
- Displays at least 6 image transformations (Original + `Gaussian_blur`, `Mask`, `Roi_objects`, `Analyze_object`, `Pseudolandmarks`, `Disease`, `Edges`) and the 9-channel color histogram.
- Be ready to explain how each PlantCV transformation works (CIE-LAB `b` channel Otsu mask, `a` channel lesion detection, ROI largest object, pseudolandmarks, etc.).

### Directory batch mode
```bash
./scripts/Transformation.py -src ./images/Apple_healthy -dst ./dst_directory -mask
```
**Expected:**
- Saves the selected transformations for all images in `-src` into `-dst`.

---

## 4. Part 4 — Classification (`train.py`, `eval_train.py`, `predict.py`)

### Train & bundle `.zip`
```bash
./scripts/train.py ./images		# Runs augmentation and transformation too.
# Only training:
./scripts/train.py -train ./images_learnings
# For older devices:
CUDA_VISIBLE_DEVICES="" ./scripts/train.py -train ./images_learnings
```
**Expected:**
- Splits data 80% train / 20% validation **before** augmenting (no data leakage).
- Balances `train/` only, trains `LeafCNN`, saves `model.pt`, copies sample validation images to `exemple/`, and archives everything into `images_learnings.zip`.

### Batch validation proof (≥ 100 images, > 90% accuracy)
```bash
./scripts/eval_train.py ./images_learnings
# For older devices:
CUDA_VISIBLE_DEVICES="" ./scripts/eval_train.py ./images_learnings
```
**Expected:**
- Confirms class alignment between `model.pt`, `train/`, and `validation/`.
- Confirms `validation/` has ≥ 100 images and **0 shared originals** with `train/`.
- Reports validation accuracy **> 90%**, per-class accuracy, and confusion matrix (`PASS`).

### Model explanation
Be ready to explain:
- Why a custom 4-block CNN (`LeafCNN`) was chosen over classical ML or transfer learning.
- Input preprocessing (`128×128`, training-set-only channel mean/std normalization).
- Overfitting & leakage prevention (`Dropout(0.5)`, split before augmentation, train-only stats).

### Unit_test1 (Apple) & Unit_test2 (Grape)
Unzip `test_images.zip` and run predictions on individual test images:
```bash
./scripts/predict.py ./test_images/Unit_test1/Apple_healthy1.JPG
./scripts/predict.py ./test_images/Unit_test2/Grape_spot.JPG
# Specify a custom model path if needed:
./scripts/predict.py ./test_images/Unit_test1/Apple_healthy1.JPG -model ./images_learnings/model.pt

# If the test_images is unavailable
./scripts/predict.py ./images_learnings/exemple/Apple_rust/*
# For old devices
CUDA_VISIBLE_DEVICES="" ./scripts/predict.py ./images_learnings/exemple/Apple_rust/*
```
**Expected:**
- Prints predicted class to stdout.
- Displays original image and transformed (masked) image side by side with `Class predicted : <class>`.
- Matches the ground-truth label for each Apple (Unit_test1) and Grape (Unit_test2) test image.

---

## 5. Error Management (No Crash Checks)

Verify graceful error messages (non-zero exit, no unhandled traceback) for:
- Non-existent file / directory paths
- Unsupported file extensions (e.g., `.txt`)
- Empty directories or single-class directories
- Images where PlantCV fails to segment a leaf (`RuntimeError`)
