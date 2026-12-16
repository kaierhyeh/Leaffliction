<p align="right">
  <a href="#leaffliction">
    <img src="https://img.shields.io/badge/English-sienna?style=for-the-badge" />
  </a>
</p>

# Leaffliction 葉片病害影像分類

**Leaffliction** 透過電腦視覺與深度學習辨識蘋果與葡萄葉片的病害種類。專案涵蓋資料集分布分析、資料增強平衡、PlantCV 影像特徵轉換，以及從頭訓練的卷積神經網路分類器（`LeafCNN`）。

> 本專案為 42 團隊專案（原始團隊倉庫：[`GauChau/leaffliction`](https://github.com/GauChau/leaffliction)），此處完整保留原始提交紀錄，並整理技術文件與後續穩定性修復。

## 專案文件

| 文件 | 說明 |
| :--- | :--- |
| [`docs/walkthrough.md`](./docs/walkthrough.md) | 完整技術導讀：數學原理、CIE-LAB 去背、`LeafCNN` 架構推導與答辯 Q&A（中／英） |
| [`docs/tutorial.md`](./docs/tutorial.md) | 從零實作逐步指南：各階段工具、概念與避坑建議（中／英） |
| [`docs/evaluation.md`](./docs/evaluation.md) | 42 評分與答辯驗收指令清單 |
| [`docs/en.subject.pdf`](./docs/en.subject.pdf) | 官方題目規範（Version 1.00） |

---

## 快速開始

### 1. 環境需求

- **Python 3.12**（勿使用 3.13+：鎖定的 `scipy 1.15.3` 在較新版本上可能缺少預編譯 wheel 而建置失敗）
- 約 **3 GB** 可用磁碟空間（PyTorch 與 PlantCV 套件較大）

### 2. 建立並啟用虛擬環境

虛擬環境（venv）是專屬於本專案的獨立套件資料夾，不會污染系統全域 Python 環境。

使用 `uv`（推薦）：

```bash
uv python pin 3.12
uv sync --python 3.12
```

不使用 `uv`（需系統已安裝 `python3.12`）：

```bash
python3.12 -m venv .venv       # 建立一次即可
source .venv/bin/activate      # 每次開啟新終端機時啟用
pip install --upgrade pip
pip install -r requirements.txt
```

啟用後終端機提示字元會出現 `(.venv)`，輸入 `deactivate` 即可離開。
使用 `uv` 時可直接加上 `uv run` 執行指令（例如 `uv run scripts/train.py …`），不必手動啟用虛擬環境。

### 3. 取得資料集

從 [**GitHub Release `v1.0.0`**](https://github.com/kaierhyeh/Leaffliction/releases/tag/v1.0.0) 下載 `leaves.zip`（或直接下載預訓練好的 `images_learnings.zip` 跳過訓練），解壓縮並將裡面的 `images/` 資料夾直接放至專案根目錄，使每個病害類別各自成為一個子資料夾：

```text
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

資料集**不包含在 Git 倉庫中**（題目明確禁止）。

### 4. 執行完整管線

```bash
python scripts/Distribution.py images                               # 1. 分析資料集分布
python scripts/Augmentation.py "images/Apple_rust/image (1).JPG"    # 2. 單張資料增強
python scripts/Transformation.py "images/Apple_rust/image (1).JPG"  # 3. 影像特徵轉換
python scripts/train.py images                                      # 4. 訓練模型並打包 .zip
python scripts/eval_train.py images_learnings                       # 5. 驗證集批次評估與防洩漏檢查
python scripts/predict.py "images/Apple_rust/image (1).JPG"         # 6. 單張推論預測
```

> 完整的逐步答辯與評分驗收流程請見 [`docs/evaluation.md`](./docs/evaluation.md)。

### 5. 驗證簽章（`signature.txt`）

`signature.txt` 記錄了模型與資料集壓縮檔的 SHA-1 雜湊值，可用以下指令比對：

```bash
sha1sum images_learnings.zip      # Linux
shasum images_learnings.zip       # macOS
```

---

## 腳本說明

### `scripts/Distribution.py` — 統計各病害類別的照片數量

```bash
python scripts/Distribution.py <dataset_dir>
```

在把資料餵給模型之前，必須先了解資料分布。此腳本會統計每個類別資料夾的影像張數，並依資料夾名稱前綴分組（例如 `Apple_rust` → `Apple`），為每種植物各自開出一個包含**圓餅圖（比例）**與**長條圖（張數）**的視窗。

你會立刻發現資料集存在明顯的類別不平衡：少數類別照片偏少，若直接訓練會導致模型偏向多數類別，這正是下一步資料增強的動機。

![原始資料集分布（平衡前）](./docs/img/distribution_raw.png)

### `scripts/Augmentation.py` — 以現有影像擴增新樣本

```bash
python scripts/Augmentation.py <image> [-dst <output_dir>]            # 單張增強與預覽
python scripts/Augmentation.py -src <dataset_dir> -dst <output_dir>   # 平衡整個資料集
```

重新拍攝大量葉片成本高昂，對既有影像進行微調卻幾乎零成本。翻轉、旋轉或輕微模糊後的葉片依然屬於同一病害，對模型而言卻是全新的訓練樣本。

- **單張圖片模式**：顯示原圖與 9 種變體（Flip、Rotate、Skew、Shear、Crop、Distortion、Contrast、Blur、Projective），並存至 `-dst` 指定目錄（預設為目前工作目錄下的 `./augmented_directory/`，不會污染原始資料集）。
- **資料集平衡模式**：先將來源資料集複製到 `-dst`，再對少數類別隨機補齊增強影像，直到所有類別的圖片數量都與最大類別相等。

![單張 9 種資料增強效果](./docs/img/augmentation.jpg)

![資料增強平衡後之類別分布](./docs/img/distribution_balanced.png)

### `scripts/Transformation.py` — 提取葉片與病斑特徵

```bash
python scripts/Transformation.py <image>                              # 顯示所有轉換與直方圖
python scripts/Transformation.py -src <dir> -dst <dir> [-mask -blur …]
```

原始照片包含背景、陰影與雜訊。此腳本使用 [PlantCV](https://plantcv.org/) 分離葉片並提取視覺特徵：

| 轉換項目 | 說明 |
| :--- | :--- |
| `Gaussian_blur` | 以平滑黑白輪廓呈現葉片形狀 |
| `Mask` | 去除背景，在白底上僅保留葉片 |
| `Roi_objects` | 標記感興趣區域並將主體葉片著綠 |
| `Analyze_object` | 描繪葉片外框並量測尺寸與幾何形態 |
| `Pseudolandmarks` | 沿葉片上下邊緣與中軸標記幾何參考點 |
| `Disease` | 圈選褐紅色病斑並標註感染面積百分比 |
| `Edges` | 偵測去背葉片內部的 Canny 邊緣輪廓 |

同時會繪製 **9 通道色彩直方圖**（RGB / HSV / LAB），呈現葉片各色域像素強度分布；染病葉片往往比健康葉片出現更多黃褐與紅色區間。

加上 `-src` / `-dst` 時，會利用所有 CPU 核心平行轉換整個資料夾並輸出結果（預設全部轉換，亦可透過旗標指定單項）。

![PlantCV 7 種影像特徵轉換](./docs/img/transformation.jpg)

### `scripts/model.py` — 訓練與預測共用的核心模組

非直接執行的腳本，用來確保 `train.py` 與 `predict.py` 採用完全一致的定義：

- **前處理管線**：統一將圖片縮放為 `128×128`、轉成張量，並依訓練集各通道均值與標準差正規化。
- **網路架構 `LeafCNN`**：由 4 個卷積池化區塊構成的輕量 CNN。淺層偵測邊緣與色塊，深層組合成病斑與葉脈紋理，最後由全連接分類頭輸出各類別分數。

### `scripts/train.py` — 訓練模型並打包產出

```bash
python scripts/train.py <dataset_dir>
```

任意深度下包含圖片的資料夾都會自動識別為一個類別（因此傳入 `leaves` 或 `leaves/images` 皆可得相同 8 類）；若少於 2 類、類別同名或類別資料夾巢狀嵌套，會安全報錯中止。

執行流程：

1. **切分（Split）**：將原始影像按 80% 訓練／20% 驗證切分。驗證集完全隔離，確保評估結果客觀。
2. **平衡（Balance）**：僅對訓練集進行資料增強補齊，避免驗證集資料洩漏。
3. **訓練（Train）**：逐 epoch 訓練模型並即時顯示訓練與驗證準確率。
4. **存檔打包（Save & Zip）**：將權重、類別清單與正規化統計量存為 `model.pt`，複製各類範例圖至 `exemple/`，最後全部打包成 `<dataset_dir>_learnings.zip`。

題目目標是在至少 100 張驗證影像上達到 **> 90%** 準確率（本專案實測於 1,442 張驗證影像達 **96.12%**）。

### `scripts/eval_train.py` — 批次驗證與防洩漏檢查

```bash
python scripts/eval_train.py <learnings_dir>
```

載入 `model.pt` 對整個 `train/` 與 `validation/` 進行批次評估，驗證類別索引一致、驗證集 ≥ 100 張、零資料洩漏，並輸出各類別準確率與混淆矩陣。

![eval_train.py 批次驗證與零洩漏檢查結果](./docs/img/eval_result.png)

### `scripts/predict.py` — 單張葉片病害推論

```bash
python scripts/predict.py <image> [-model <model.pt>]
```

預設讀取 `images_learnings/model.pt`（亦可用 `-model` 指定其他模型）。載入權重並套用與訓練完全相同的前處理後，在終端機印出預測類別，並開啟視窗並排顯示**原始影像**、**去背轉換影像**與預測結果。

---

## 程式碼規範

所有 Python 腳本皆符合 [flake8](https://flake8.pycqa.org/) 規範：

```bash
flake8 scripts/
```

---

<br/>
<br/>
<br/>

<p align="right">
  <a href="#leaffliction-葉片病害影像分類">
    <img src="https://img.shields.io/badge/-TOP-sienna?style=for-the-badge" />
  </a>
</p>

# Leaffliction

Leaffliction looks at a photo of an apple or grape leaf and tells you which disease it has, if any. Along the way it analyses the dataset, balances it with augmented images, and highlights the leaf with PlantCV image transformations.

> Originally built as a 42 team project ([`GauChau/leaffliction`](https://github.com/GauChau/leaffliction)). This repository preserves the full team commit history alongside bilingual documentation and post-submission fixes.

## Documentation

| Document | Description |
| :--- | :--- |
| [`docs/walkthrough.md`](./docs/walkthrough.md) | Full technical walkthrough: math, CIE-LAB masking, `LeafCNN` architecture & defense Q&A (ZH / EN) |
| [`docs/tutorial.md`](./docs/tutorial.md) | Step-by-step build roadmap, tools & pitfalls (ZH / EN) |
| [`docs/evaluation.md`](./docs/evaluation.md) | Peer-evaluation & defense test checklist |
| [`docs/en.subject.pdf`](./docs/en.subject.pdf) | Official subject specification (Version 1.00) |

---

## Quick start

### 1. Requirements

- Python **3.12** (not 3.13+: the pinned `scipy 1.15.3` has no wheel for newer versions and would fail to build)
- About **3 GB** of free disk space (PyTorch and PlantCV are big)

### 2. Create and activate a virtual environment

A virtual environment (venv) is a private folder of Python packages for this project only, so nothing gets installed system-wide.

With `uv` (recommended):

```bash
uv python pin 3.12
uv sync --python 3.12
```

Without `uv` (needs `python3.12` installed on your system):

```bash
python3.12 -m venv .venv       # create it once
source .venv/bin/activate      # activate it (every new terminal)
pip install --upgrade pip
pip install -r requirements.txt
```

Your prompt now starts with `(.venv)`. Type `deactivate` to leave it.
With `uv`, prefix commands with `uv run` (for example `uv run scripts/train.py …`) instead of activating.

### 3. Get the dataset

Download `leaves.zip` from [**GitHub Release `v1.0.0`**](https://github.com/kaierhyeh/Leaffliction/releases/tag/v1.0.0) (or grab the pretrained `images_learnings.zip` to jump straight to evaluation/prediction), unzip it, and place the `images/` folder directly at the repository root so you get one folder per class:

```text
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
python scripts/Distribution.py images                               # 1. look at the data
python scripts/Augmentation.py "images/Apple_rust/image (1).JPG"    # 2. augment
python scripts/Transformation.py "images/Apple_rust/image (1).JPG"  # 3. transform
python scripts/train.py images                                      # 4. train
python scripts/eval_train.py images_learnings                       # 5. evaluate & leak check
python scripts/predict.py "images/Apple_rust/image (1).JPG"         # 6. predict
```

> For the full step-by-step defense and verification checklist, see [`docs/evaluation.md`](./docs/evaluation.md).

### 5. Check the signature

`signature.txt` holds the SHA-1 of the learnings archive. To check it:

```bash
sha1sum images_learnings.zip      # Linux
shasum images_learnings.zip       # macOS
```

---

## The scripts

### `scripts/Distribution.py` — how many photos of each disease?

```bash
python scripts/Distribution.py <dataset_dir>
```

Before teaching anything to a model, you want to know what you are feeding it. This script counts the images in each class folder and groups the classes by plant type, using the start of the folder name (`Apple_rust` → `Apple`). For each plant it opens one window with a **pie chart** (the share of each class) and a **bar chart** (the raw counts).

You will quickly notice the classes are unequal: some diseases have far more photos than others. A model trained on that would get lazy and favour the big classes. That is why the next step exists.

![Raw dataset distribution before balancing](./docs/img/distribution_raw.png)

### `scripts/Augmentation.py` — make new photos out of old ones

```bash
python scripts/Augmentation.py <image> [-dst <output_dir>]            # show & save variants
python scripts/Augmentation.py -src <dataset_dir> -dst <output_dir>   # balance a dataset
```

Taking more photos of leaves is expensive; tweaking the ones you have is free. A leaf that is flipped, rotated, or slightly blurred is still the same leaf with the same disease, but to a model it looks like a new example.

- **One image:** shows the original next to its 9 variants (flip, rotation, skew, shear, crop, distortion, contrast, blur, projection) and saves them to `-dst` (defaults to `./augmented_directory/` in the current working directory so the source dataset stays clean).
- **A whole dataset:** copies it to `-dst`, then adds randomly augmented images to the small classes until every class has as many images as the largest one. The dataset is now **balanced**.

![Nine custom data augmentations on a single leaf](./docs/img/augmentation.jpg)

![Balanced class distribution after augmentation](./docs/img/distribution_balanced.png)

### `scripts/Transformation.py` — help the eye (and the model) see the disease

```bash
python scripts/Transformation.py <image>                              # show everything
python scripts/Transformation.py -src <dir> -dst <dir> [-mask -blur …]
```

A raw photo contains a leaf, but also a background, shadows, and noise. This script uses [PlantCV](https://plantcv.org/) to isolate the leaf and extract useful information from it:

| Transformation | What it shows |
| :--- | :--- |
| `Gaussian_blur` | the leaf shape as a smooth black-and-white silhouette |
| `Mask` | the leaf alone, on a white background |
| `Roi_objects` | the region of interest, with the leaf painted green |
| `Analyze_object` | the leaf outline and its measured size and shape |
| `Pseudolandmarks` | reference points along the edges and middle of the leaf |
| `Disease` | brown/red spots circled, with the % of the leaf affected |
| `Edges` | the outlines found inside the leaf |

It also plots a **colour histogram**: how much of each colour the leaf contains. Sick leaves have more brown and yellow than healthy ones.

With `-src`/`-dst`, it applies the chosen transformations (all of them by default) to every image of a folder and saves the results in parallel on all CPU cores.

![PlantCV 7-transform feature extraction grid](./docs/img/transformation.jpg)

### `scripts/model.py` — the brain, shared by training and prediction

Not a script you run. It holds what `train.py` and `predict.py` must agree on:

- **the preprocessing:** every image is resized to 128×128 pixels, turned into numbers, and normalised (each colour channel is centred around 0);
- **the network, `LeafCNN`:** a small *convolutional neural network*. Its four convolution blocks act like a stack of filters: the first ones detect simple patterns (edges, colour patches), the later ones combine them into more complex shapes (spots, veins, rot). A final classifier turns those features into one score per disease, and the highest score wins.

### `scripts/train.py` — teach the model

```bash
python scripts/train.py <dataset_dir>
```

Each folder that holds images, at any depth, is one class, named after the folder: `leaves` and `leaves/images` give the same 8 classes. The script stops with an error if it finds fewer than 2 classes, two folders with the same name, or a class folder inside another one.

This is where learning happens, in a few steps:

1. **Split** the original photos: 80% for training, 20% for validation. The validation photos are put aside and never shown to the model while it learns, so they give an honest exam at the end.
2. **Balance** the training part with augmented images (see above). Only the training part: augmenting the validation set would be cheating.
3. **Train** the network for a few *epochs* (passes over all training images). At each step the model guesses, measures how wrong it was (the *loss*), and nudges its weights to be a little less wrong next time. After each epoch it prints its accuracy on training and validation images.
4. **Save** the weights, the class names, and the normalisation statistics in `model.pt`, copy one example image per class, then zip everything into `<dataset_dir>_learnings.zip`.

The goal of the subject is a validation accuracy above 90% on at least 100 images (verified at **96.12%** across 1,442 validation images).

### `scripts/eval_train.py` — batch evaluation & leakage check

```bash
python scripts/eval_train.py <learnings_dir>
```

Loads `model.pt` and evaluates the entire `train/` and `validation/` folders, verifying class alignment, ≥ 100 validation images, zero train/validation leakage, per-class accuracy, and a confusion matrix.

![eval_train.py batch validation and leakage report](./docs/img/eval_result.png)

### `scripts/predict.py` — ask the model

```bash
python scripts/predict.py <image> [-model <model.pt>]
```

By default the model is read from `images_learnings/model.pt`, which is where `train.py images` (or unzipping `images_learnings.zip`) puts it. Use `-model` to point to another one.

Loads the trained model, prepares the photo exactly like during training, and asks the network which disease it sees. A window then shows the original photo, its transformed (masked) version, and the predicted class, which is also printed in the terminal.

---

## Code style

All scripts follow [flake8](https://flake8.pycqa.org/):

```bash
flake8 scripts/
```
