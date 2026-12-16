<p align="right">
  <a href="#leaffliction-step-by-step-guide">
    <img src="https://img.shields.io/badge/English-sienna?style=for-the-badge" />
  </a>
</p>

# Leaffliction 逐步實作指南

這是一份專案實作路線圖：依序整理各階段步驟、每一步需要學習的知識、推薦工具以及常見地雷。
本指南提供方向與關鍵字，不直接給出程式碼，實作本身交由你自己完成。

> 本文件為個人學習與參考文件。題目規定繳交的 Git 儲存庫中**只能包含你的程式與 `signature.txt`**；若是繳交至 42 Vogsphere，請勿推送本指南（或將其加入 `.gitignore`）。

---

## 總覽

| # | 階段 | 交付產出 | 難度 |
|---|------|----------|------|
| 0 | 環境建置與資料集 | 虛擬環境、套件依賴、下載資料集 | ★☆☆ |
| 1 | 資料集分析 | `Distribution.py` | ★☆☆ |
| 2 | 資料增強 | `Augmentation.py` + `augmented_directory` | ★★☆ |
| 3 | 影像轉換 | `Transformation.py` | ★★★（PlantCV） |
| 4 | 模型訓練 | `train.py` → `.zip`（模型 + 影像） | ★★★ |
| 5 | 預測推論 | `predict.py` | ★★☆ |
| 6 | 繳交與答辯 | `signature.txt`、答辯準備 | ★☆☆ |

實作順序很重要：每一個階段都會複用前一個階段的成果。`Distribution` 用來觀察類別不平衡，`Augmentation` 用來修正不平衡，`Transformation` 則提供可重用的函式給 `train` 與 `predict` 呼叫。

**一開始就應注意的架構建議**：請把核心功能（資料增強、影像轉換、影像載入）寫成**可被匯入的模組（importable modules）**，而不只是獨立腳本，因為 `train.py` 與 `predict.py` 都會重複使用其中的一部分。

---

## 階段 0：環境建置與資料集

### 待辦事項
1. 取得 42 提供的資料集，通常是 `leaves.zip`：包含**蘋果（Apple）**與**葡萄（Grape）**葉片影像（取自 PlantVillage 資料集），約 8 個類別。
2. 選擇**與所有套件相容的 Python 版本**。PlantCV、TensorFlow 與 PyTorch 常落後於最新版的 Python，建議目標為 **3.11 或 3.12**。若本機預設版本較新，可透過 `pyenv`、`uv` 或 Homebrew 安裝舊版。
3. 建立虛擬環境並準備 `requirements.txt`（這個檔案可以放進 repo）。
4. 安裝 `flake8` 並養成定期檢查的習慣（`alias norminette_python=flake8`）。
5. 將資料集放在 **Git 儲存庫之外**，或立刻加入 `.gitignore`。題目嚴禁將資料集推送到 Git。

### 需要學習的內容
- `venv` / `pip` / `requirements.txt`（或 `uv`）
- `.gitignore`
- 資料集結構：`find . -maxdepth 2`、各資料夾的圖片數量、圖片格式與解析度（常見為 256×256）

### 預計使用的套件
`numpy`、`matplotlib`、`opencv-python`、`Pillow`、`plantcv`、`scikit-learn`，再加上一個深度學習框架（見階段 4）。

---

## 階段 1：`Distribution.py`（資料集分析）

### 目標
接收一個資料夾路徑（例如 `./Apple`），統計每個子資料夾中的圖片數量，並顯示**圓餅圖（pie chart）**與**長條圖（bar chart）**。標籤直接使用子資料夾名稱。

### 需要學習的內容
- **檔案走訪**：`pathlib.Path`（`iterdir`、`glob`、`rglob`）或 `os.walk`。依副檔名過濾圖片（`.jpg`、`.JPG`、`.png`……注意大小寫）。
- **命令列參數（CLI）**：`sys.argv`，或更好用 `argparse`（後續每個程式都會用到）。
- **Matplotlib**：用 `plt.subplots` 並排顯示兩張圖、`ax.pie`（搭配 `autopct` 顯示百分比）、`ax.bar`、標題與 X 軸標籤旋轉。

### 注意事項
- **「每種植物各別呈現」**：如果傳入的資料夾同時包含 Apple **與** Grape，請依植物種類分開顯示。
- **做好錯誤處理**：不存在的路徑、空資料夾、非圖片檔案都要優雅處理。**答辯時任何崩潰（crash）皆為 0 分。**
- 記錄類別之間的**數量不平衡**：這正是階段 2 的動機，記下最大類別的圖片數量。

---

## 階段 2：`Augmentation.py`（平衡資料集）

### 目標
- **單張圖片模式**：針對傳入的單張圖片，產生並**顯示 6 種增強結果**（Flip、Rotate、Skew、Shear、Crop、Distortion 或其他技術），並以 `image (1)_Flip.JPG` 等格式存檔。
- **資料集平衡模式**：擴增較少數的類別，直到所有類別圖片數大致相等，並產出 `augmented_directory`。

### 需要學習的內容
- **幾何轉換（Geometric Transformations）**：
  - Flip：水平或垂直鏡像翻轉。
  - Rotate：旋轉角度、中心點、邊界填充處理。
  - **仿射轉換（Affine Transformation）**：可用來實作 shear、skew 與 rotation，請理解 2×3 轉換矩陣。
  - **透視轉換（Perspective Transformation）**：由 4 個對應點求得 3×3 矩陣，能做出更自然的傾斜效果（skew / projective）。
  - Crop + Resize：裁切後縮放（相當於局部放大）。
  - Distortion：彈性變形、桶狀失真或網格映射（`remap`）。
- **可用工具**：
  - OpenCV：`cv2.flip`、`cv2.getRotationMatrix2D`、`cv2.warpAffine`、`cv2.getPerspectiveTransform`、`cv2.warpPerspective`、`cv2.remap`。
  - Pillow：`ImageOps.mirror`、`Image.rotate`、`Image.transform`。
  - 也有專用套件（`albumentations`、`torchvision.transforms`），雖然方便，但自己用 OpenCV 或 Pillow 手寫能讓你理解更透徹，評審答辯時也常會問細節。
- **可控亂數**：使用 `random.seed` / `numpy.random.default_rng(seed)` 確保結果可重現。

### 注意事項
- **含空白與括號的檔名**（如 `image (1).JPG`）：請善用 `pathlib`（`stem`、`suffix`），並在 shell 執行時幫路徑加上雙引號。
- **平衡策略**：計算每個類別距離最大類別還差幾張，再從該類別的原始圖片中抽取並產生對應數量的增強圖片。
- 不要直接修改原始資料集：請先**複製一份**（`shutil.copytree`）作為 `augmented_directory` 再操作。
- ⚠️ **資料洩漏（Data Leakage）**：如果你在切分訓練集與驗證集**之前**就先做資料增強，同一張原圖的不同變體會同時出現在訓練集與驗證集裡，導致驗證準確率被虛高，也就是題目警告的「可疑結果（suspicious）」。**務必先切分 train/validation，再只對 train 做增強。** 即使切分出現在階段 4，現在就應該先想好這一點。

---

## 階段 3：`Transformation.py`（影像特徵提取）

這是最容易卡關的部分，主要是因為 PlantCV。請預留足夠時間閱讀官方文件。

### 目標
- **單張圖片模式**：顯示至少 6 種影像轉換。題目範例包含：Original、Gaussian blur、Mask、ROI objects、Analyze object、Pseudolandmarks、Color histogram。
- **資料夾批次模式**：支援 `-src <來源資料夾> -dst <目標資料夾> [選項]`，將轉換結果存檔而非顯示。
- 使用 `argparse` 提供清楚的 `-h` 說明。

### 需要學習的概念
- **色彩空間（Color Spaces）**：RGB/BGR（注意 OpenCV 讀取預設為 **BGR**！）、HSV、**CIE-LAB**。LAB 的 `a`（綠–洋紅）或 `b`（藍–黃）通道、以及 HSV 的飽和度 `S`，非常適合將葉片與背景分離。
- **二值化閥值（Thresholding）**：固定閥值（binary）、Otsu、Triangle，能將單通道灰階圖轉為黑白遮罩。
- **形態學運算（Morphology）**：侵蝕（erosion）、膨脹（dilation）、開閉運算、`fill`（濾除小雜訊並填補遮罩孔洞）。
- **遮罩（Mask）**：將二值遮罩套回原圖以單獨留下葉片。
- **輪廓與感興趣區域（Contours & ROI）**：找出主要物件並框定 ROI。
- **形態分析（Shape Analysis）**：面積、周長、凸包（convex hull）、擬合橢圓等。
- **擬地標（Pseudolandmarks）**：沿著葉片邊緣與中心軸分布的參考點，用來描述葉片輪廓幾何。
- **色彩直方圖（Color Histogram）**：統計遮罩區域內各通道（RGB、HSV、LAB）的像素強度分布。

### 常用工具
- **PlantCV v4**（務必確認版本：v3 與 v4 的 API 差異非常大，網路上許多舊教學還是 v3）。重點函式包括：
  - `pcv.readimage`、`pcv.params.debug`（視覺化每一步非常實用）
  - `pcv.rgb2gray_lab` / `pcv.rgb2gray_hsv`
  - `pcv.threshold.binary` / `pcv.threshold.otsu`
  - `pcv.fill`、`pcv.gaussian_blur`、`pcv.apply_mask`
  - `pcv.roi.rectangle`、`pcv.roi.filter`
  - `pcv.analyze.size`、`pcv.analyze.color`
  - `pcv.homology.x_axis_pseudolandmarks`
- **PlantCV 官方教學**（如 *VIS tutorial*、*Single plant RGB image workflow*）幾乎與本題需求完全吻合，強烈建議從那裡開始。
- 使用 Matplotlib 排版網格顯示（`plt.subplots` 排 2～3 列），並以 `cv2.imwrite` 或 `pcv.print_image` 存檔。

### 注意事項
- 先設計出一套**對大多數圖片都穩定的去背遮罩管線**（選通道 + 閥值 + 填洞），後面所有轉換都依賴它。
- 染病葉片常有褐色病斑：若只對綠色設太嚴格的閥值，會把病斑「挖出破洞」。請務必在所有類別上測試。
- 批次模式必須能正常處理**小型資料集**（題目有特別強調），且遇到單張異常圖片不能讓程式崩潰。
- 把各項轉換封裝成純函式（image → image），方便 `train.py` 與 `predict.py` 呼叫。

---

## 階段 4：`train.py`（病害分類模型訓練）

### 目標
接收資料集資料夾，準備圖片（增強與/或轉換），訓練分類模型，並輸出一個 **`.zip`** 檔案，裡面包含訓練好的模型**以及**增強/轉換後的圖片。驗證集準確率必須在**至少 100 張圖片上超過 90%**。

### 模型選擇建議

| 方案 | 優點 | 缺點 |
|------|------|------|
| **輕量級自建 CNN（PyTorch 或 Keras）** ✅ | 在此資料集上很容易超過 90%，能自動學習「病斑特徵」，也是多數評審最期待的做法 | 需要先學會 CNN 基礎，訓練需要一些時間 |
| 傳統 ML（scikit-learn 搭配 PlantCV 特徵） | 訓練快、能直接複用階段 3、可解釋性高 | 在 8 類別上較難突破 90%，需要大量特徵工程 |
| 遷移學習（預訓練 ResNet / MobileNet） | 準確率極高、收斂快 | 答辯時可能被質疑「不是自己訓練的模型」，應避免或準備好充分理由 |

**建議做法：從頭訓練一個小型 CNN（from scratch）**，選用 **PyTorch** 或 **Keras**：
- **Keras**：程式碼較簡潔，`image_dataset_from_directory` 可直接幫你載入與切分，是上手最快的路線。
- **PyTorch**：訓練迴圈需要手寫、流程更透明，也更有學習價值。在 Apple Silicon Mac 上可透過 `mps` 後端啟用 GPU 加速。

具備基本 ML 概念（梯度下降、損失函數、多層感知器）就夠了，重點只需補足卷積（convolution）相關觀念。

### 需要學習的內容
- **卷積（Convolutions）**：濾波器／卷積核（kernel）、步幅（stride）、填充（padding）、特徵圖（feature maps）、**池化（pooling）**，以及為何 CNN 在影像任務優於 MLP。
- **典型架構**：3～4 個 `[Conv → ReLU → MaxPool]` 區塊，接 `Flatten` 或 `GlobalAveragePooling`，再接全連接層與 Softmax（輸出 8 類分數）。
- **訓練細節**：
  - 損失函數 *Cross-Entropy Loss*、優化器 **Adam**、學習率（learning rate）
  - Epochs、Batch Size
  - 像素正規化（0–1 或均值/標準差標準化）、縮放尺寸（例如 128×128 可大幅加快訓練）
- **過擬合（Overfitting）**：如何辨識（訓練 loss 持續下降、驗證 loss 開始上升）與對策（Dropout、資料增強、Early Stopping、BatchNorm）。
- **評估指標**：準確率（accuracy）、**混淆矩陣（confusion matrix）**（`sklearn.metrics.confusion_matrix`）、loss 與 accuracy 曲線。
- **模型存檔**：PyTorch 的 `.pt` / `state_dict` 或 Keras 的 `.keras`。記得一併儲存**類別名稱列表**（例如存進 checkpoint 字典或 JSON），讓 `predict.py` 能把索引轉回病害名稱。
- **建立壓縮檔**：使用 Python 內建 `zipfile` 或 `shutil.make_archive`。

### 建議管線流程
1. 掃描圖片與對應標籤（子資料夾名稱）。
2. **分層切分（Stratified Split）** train/validation，例如 80/20（`sklearn.model_selection.train_test_split(..., stratify=labels)`），並確認驗證集 **≥ 100 張**。
3. **只對訓練集（train）**做資料增強與平衡（複用階段 2）。
4. （選配）套用階段 3 的影像轉換（例如去背遮罩）。若訓練時有做，**推論時也必須套用完全一致的前處理**。
5. 開始訓練，每個 epoch 追蹤驗證準確率，保留表現最好的模型。
6. 印出或記錄最終驗證準確率，方便**答辯時直接證明 > 90%**。
7. 打包 `.zip`：包含模型、類別資訊、增強或轉換後的圖片；同時保留 `validation/` 紀錄以便向評審證明沒有資料洩漏。

### 注意事項
- **固定亂數種子（seed）**，確保切分與訓練可重現。
- 蘋果與葡萄可以分開訓練兩個模型，或合併訓練單一 8 類模型；兩者皆可，選一種並準備好理由即可。
- 訓練較花時間：先用小尺寸（64 或 128 px）與少量 epoch 確認整條管線能跑通，再調高設定。
- 「不要事先窺視驗證集（Make sure you don't have any knowledge about the validation set）」：切勿盯著驗證集圖片逐張調參，驗證集只能用來客觀衡量表現。

---

## 階段 5：`predict.py`（單張推論預測）

### 目標
執行 `./predict.py path/to/image.JPG` 後，載入模型、並排顯示**原始圖片與轉換後圖片**，並顯示**預測類別**（例如放在圖表標題並輸出到終端機）。

### 需要學習的內容
- 載入已訓練模型並切至推論模式（PyTorch：`model.eval()` + `torch.no_grad()`）。
- 套用**與訓練階段完全相同的前處理**（縮放尺寸、正規化統計量、遮罩等）——前處理不一致是預測失準的頭號原因。
- 對輸出分數取 `argmax`，再對應回類別名稱。

### 注意事項
- 決定 `predict.py` 要直接從 `.zip` 讀取（`zipfile` 不需解壓）還是從解壓後的資料夾讀取。**計算完 `signature.txt` 後絕對不要再重新壓縮 `.zip`**，否則 SHA-1 雜湊值會改變。
- 答辯時的實用加分工具：準備一個能吃整個資料夾（例如驗證集）並計算總準確率的評估腳本（如 `eval_train.py`），這是最直接證明 > 90% 的方式。

---

## 階段 6：繳交與答辯

### `signature.txt`
1. 執行 `train.py` 產生最終 `.zip`（包含增強後資料集與訓練好的模型）。
2. 計算雜湊值：`sha1sum name.zip > signature.txt`（Linux）或 `shasum name.zip > signature.txt`（macOS）。
3. 推送到繳交 repo 時**只放程式碼、`signature.txt`**（以及需要的 `requirements.txt`），**絕不推送資料集或 `.zip`**。
4. 妥善保存 `.zip` 檔且**不要再修改它**。答辯時評審會重算 SHA-1，只要不符就是 0 分——哪怕只是重新壓縮或重跑訓練都會改變雜湊值。

### 答辯前檢查清單
- [ ] 所有 Python 檔案通過 `flake8`，0 錯誤
- [ ] 所有程式都有清楚的 `-h` 使用說明
- [ ] 不會崩潰：錯誤路徑、非圖片檔、空資料夾、損毀圖片皆能優雅處理
- [ ] `Distribution` 在資料集每個目錄下都能正常繪圖
- [ ] `Augmentation` 能顯示並以正確檔名儲存至少 6 種增強圖
- [ ] `Transformation` 單張模式顯示 ≥ 6 種轉換，`-src/-dst` 批次模式正常存檔
- [ ] 能在評審提供的**小型資料集**上正常運作
- [ ] 能證明在 ≥ 100 張未見過的驗證圖片上達到 > 90% 準確率
- [ ] `signature.txt` 與 `.zip` 的 SHA-1 完全吻合
- [ ] 答辯**前**已安裝並測好完整執行環境（在學校電腦上請善用 goinfre）
- [ ] 能流暢解釋：每種資料增強、每種 PlantCV 轉換、CNN 架構，以及如何防止 data leakage 與 overfitting

---

## 參考時程規劃

| 階段 | 預估時間 |
|------|----------|
| 環境建置 + Distribution | 0.5 ～ 1 天 |
| Augmentation | 1 ～ 2 天 |
| Transformation（含閱讀 PlantCV 文件） | 2 ～ 4 天 |
| 學習 CNN + 撰寫 train | 3 ～ 5 天 |
| predict + 整理與簽章 | 1 天 |

## 延伸參考資源
- **PlantCV 文件**：「VIS / RGB single plant workflow」教學、`analyze` / `homology` / `threshold` 說明頁。
- **OpenCV-Python 教學**：*Geometric Transformations of Images*、*Morphological Transformations*、*Changing Colorspaces*、*Thresholding*。
- **CNN**：Stanford CS231n 課程筆記（ConvNets）、PyTorch 官方教學 *Training a Classifier*（CIFAR-10）或 Keras *Image classification from scratch*。
- **Overfitting 與 Data Leakage**：scikit-learn 官方指南 *Common pitfalls and recommended practices*。
- **PlantVillage 資料集**：原始論文，有助於理解各類別來源與預期效果。

---

<br/>
<br/>
<br/>

<p align="right">
  <a href="#leaffliction-逐步實作指南">
    <img src="https://img.shields.io/badge/-TOP-sienna?style=for-the-badge" />
  </a>
</p>

# Leaffliction: Step-by-Step Guide

A practical roadmap for building the project: the stages in order, what to learn at each step, recommended tools, and common pitfalls.
This guide provides direction and keywords rather than ready-made code—the implementation is up to you.

> This is a personal reference document. The subject states that **only your programs and `signature.txt`** may be present in the turn-in repository: do not push this guide to your 42 Vogsphere repo (or add it to `.gitignore`).

---

## Overview

| # | Stage | Deliverable | Difficulty |
|---|-------|-------------|------------|
| 0 | Environment & dataset | venv, dependencies, downloaded dataset | ★☆☆ |
| 1 | Dataset analysis | `Distribution.py` | ★☆☆ |
| 2 | Augmentation | `Augmentation.py` + `augmented_directory` | ★★☆ |
| 3 | Transformations | `Transformation.py` | ★★★ (PlantCV) |
| 4 | Training | `train.py` → `.zip` (model + images) | ★★★ |
| 5 | Prediction | `predict.py` | ★★☆ |
| 6 | Turn-in & defense | `signature.txt`, defense prep | ★☆☆ |

Order matters: each stage builds on the previous one. `Distribution` reveals class imbalance, `Augmentation` fixes it, and `Transformation` supplies reusable functions for `train` and `predict`.

**Early architecture tip**: write your core functions (augmentations, transformations, image loading) in **importable modules**, not only as standalone scripts—`train.py` and `predict.py` will reuse parts of them.

---

## Stage 0: Environment & Dataset

### To-do
1. Download the dataset provided by 42, typically `leaves.zip`: **apple** and **grape** leaf photos (from the PlantVillage dataset), roughly 8 classes.
2. Pick a Python version **compatible with all libraries**. PlantCV, TensorFlow, and PyTorch often lag behind the newest Python releases—aim for **3.11 or 3.12**. If your machine defaults to a newer version, install an older one with `pyenv`, `uv`, or Homebrew.
3. Create a virtual environment and a `requirements.txt` (this file can be committed).
4. Install `flake8` and get in the habit of running it regularly (`alias norminette_python=flake8`).
5. Keep the dataset **outside the Git repository**, or add it to `.gitignore` immediately. Pushing the dataset is strictly forbidden.

### Concepts to learn
- `venv` / `pip` / `requirements.txt` (or `uv`)
- `.gitignore`
- Dataset layout: `find . -maxdepth 2`, image counts per folder, file formats, and image resolution (often 256×256)

### Libraries to expect
`numpy`, `matplotlib`, `opencv-python`, `Pillow`, `plantcv`, `scikit-learn`, plus one deep learning framework (see Stage 4).

---

## Stage 1: `Distribution.py` (Dataset Analysis)

### Goal
Take a directory path (e.g. `./Apple`), count the images in each subdirectory, and display a **pie chart** and a **bar chart**. Labels come from the subdirectory names.

### Concepts to learn
- **File traversal**: `pathlib.Path` (`iterdir`, `glob`, `rglob`) or `os.walk`. Filter by extension (`.jpg`, `.JPG`, `.png`… watch out for case sensitivity).
- **CLI arguments**: `sys.argv`, or better, `argparse` (you will use it in every script).
- **Matplotlib**: `plt.subplots` for side-by-side charts, `ax.pie` (with `autopct` for percentages), `ax.bar`, titles, and rotated x-axis labels.

### Watch-outs
- **"For each plant type"**: if the given folder contains both Apple **and** Grape, display separate charts per plant.
- **Handle errors cleanly**: non-existent folders, empty directories, non-image files. **Any crash = 0.**
- Note the **class imbalance**: it justifies Stage 2. Keep track of the largest class size.

---

## Stage 2: `Augmentation.py` (Balancing the Dataset)

### Goal
- **Single-image mode**: for a given image, generate and **display 6 augmentations** (Flip, Rotate, Skew, Shear, Crop, Distortion, or others) and save them as `image (1)_Flip.JPG`, etc.
- **Dataset mode**: augment minority classes until all classes have roughly the same number of images, producing `augmented_directory`.

### Concepts to learn
- **Geometric transformations**:
  - Flip: horizontal or vertical mirror.
  - Rotate: angle, center, border fill handling.
  - **Affine transformation**: powers shear, skew, and rotation; understand the 2×3 matrix.
  - **Perspective transformation**: a more realistic skew using a 3×3 matrix computed from 4 corner correspondences.
  - Crop + resize: zoom in.
  - Distortion: elastic deformation, barrel distortion, or grid remapping (`remap`).
- **Tools**:
  - OpenCV: `cv2.flip`, `cv2.getRotationMatrix2D`, `cv2.warpAffine`, `cv2.getPerspectiveTransform`, `cv2.warpPerspective`, `cv2.remap`.
  - Pillow: `ImageOps.mirror`, `Image.rotate`, `Image.transform`.
  - Dedicated libraries exist (`albumentations`, `torchvision.transforms`). They are convenient, but coding the transforms yourself with OpenCV or Pillow gives deeper understanding—and evaluators may ask how they work.
- **Controlled randomness**: `random.seed` / `numpy.random.default_rng(seed)` for reproducible results.

### Watch-outs
- **Filenames with spaces and parentheses** (`image (1).JPG`): use `pathlib` (`stem`, `suffix`) and quote paths in your shell.
- **Balancing strategy**: for each class, compute how many images are missing relative to the largest class, then generate that many augmented images from the class's originals.
- Do not mutate the original dataset in place: work on a **copy** (`shutil.copytree`) that becomes `augmented_directory`.
- ⚠️ **Data leakage**: if you augment **before** splitting train and validation, variants of the same original image end up in both splits. Validation accuracy becomes artificially inflated—what the subject warns looks "suspicious." **Always split train/validation FIRST, and augment ONLY train.** Plan for this now even though splitting appears in Stage 4.

---

## Stage 3: `Transformation.py` (Feature Extraction)

This is the trickiest part because of PlantCV. Set aside time to read the documentation.

### Goal
- **Single-image mode**: display at least 6 image transformations. Subject examples: Original, Gaussian blur, Mask, ROI objects, Analyze object, Pseudolandmarks, Color histogram.
- **Directory mode**: `-src <dir> -dst <output_dir> [options]` saves the transformed images instead of displaying them.
- Provide a clean `-h` help message with `argparse`.

### Concepts to learn
- **Color spaces**: RGB/BGR (OpenCV loads images as **BGR**!), HSV, **CIE-LAB**. Channels like `a` (green–magenta) or `b` (blue–yellow) in LAB, or saturation in HSV, separate a leaf from the background very cleanly.
- **Thresholding**: binary, Otsu, triangle—converts a single channel into a black-and-white mask.
- **Morphology**: erosion, dilation, opening, closing, and `fill` to remove noise and close holes in the mask.
- **Masking**: applying a binary mask to isolate the leaf.
- **Contours & ROI**: finding the main object and defining a region of interest.
- **Shape analysis**: area, perimeter, convex hull, fitted ellipse, etc.
- **Pseudolandmarks**: reference points distributed along the leaf edges and midline describing its shape.
- **Color histogram**: intensity distribution per channel (RGB, HSV, LAB) restricted to the masked leaf.

### Tools
- **PlantCV v4** (check the version carefully: the API changed significantly between v3 and v4, and many online tutorials still target v3). Key functions:
  - `pcv.readimage`, `pcv.params.debug` (great for visualizing intermediate steps)
  - `pcv.rgb2gray_lab` / `pcv.rgb2gray_hsv`
  - `pcv.threshold.binary` / `pcv.threshold.otsu`
  - `pcv.fill`, `pcv.gaussian_blur`, `pcv.apply_mask`
  - `pcv.roi.rectangle`, `pcv.roi.filter`
  - `pcv.analyze.size`, `pcv.analyze.color`
  - `pcv.homology.x_axis_pseudolandmarks`
- The **official PlantCV tutorials** (*VIS tutorial*, *Single plant RGB image workflow*) match the subject almost 1-to-1—start there.
- Use Matplotlib for grid layouts (`plt.subplots` across 2–3 rows), and `cv2.imwrite` or `pcv.print_image` for saving.

### Watch-outs
- First build a **masking pipeline that works reliably across most images** (channel + threshold + fill)—every other transform depends on it.
- Diseased leaves have brown/red spots: a threshold that is too strict on green will punch holes in the mask. Test across all classes.
- Directory mode must work cleanly on **small datasets** (explicitly noted by the subject) and never crash on a problematic image.
- Keep transformations as pure functions (`image → image`) so `train.py` and `predict.py` can reuse them.

---

## Stage 4: `train.py` (Classification)

### Goal
Take a dataset directory, prepare the images (augmentation and/or transformation), train a classifier, and produce a **`.zip`** archive containing both the trained model **and** the augmented/transformed images. Validation accuracy must be **> 90% on at least 100 images**.

### Model Choice Recommendation

| Approach | Pros | Cons |
|----------|------|------|
| **Small custom CNN (PyTorch or Keras)** ✅ | Easily exceeds 90% on this dataset, learns disease features directly, and is what most evaluators expect | Requires learning CNN basics; training takes some time |
| Classical ML (scikit-learn on PlantCV features) | Fast, directly reuses Stage 3, easy to explain | Harder to beat 90% across 8 classes; heavy feature engineering |
| Transfer learning (pretrained ResNet / MobileNet) | Very high accuracy, fast convergence | Can be perceived as "not your own model" during defense; avoid or justify carefully |

**Recommendation: train a small CNN from scratch** in **PyTorch** or **Keras**:
- **Keras**: less boilerplate (`image_dataset_from_directory` handles loading and splitting)—the fastest path.
- **PyTorch**: more explicit (you write the training loop), hence more educational. On Apple Silicon Macs, GPU acceleration runs on the `mps` backend.

Basic ML fundamentals (gradient descent, loss functions, MLPs) are enough; you mainly need to add convolutions.

### Concepts to learn
- **Convolutions**: filters/kernels, stride, padding, feature maps, **pooling**, and why CNNs beat MLPs on images.
- **Typical architecture**: 3–4 `[Conv → ReLU → MaxPool]` blocks, then `Flatten` or `GlobalAveragePooling`, followed by dense layers and Softmax (8 outputs).
- **Training**:
  - *Cross-entropy* loss, **Adam** optimizer, learning rate
  - Epochs, batch size
  - Pixel normalization (0–1 or channel mean/std), resizing (e.g. 128×128 for faster training)
- **Overfitting**: how to spot it (train loss drops while val loss rises) and fight it (Dropout, data augmentation, early stopping, BatchNorm).
- **Evaluation**: accuracy, **confusion matrix** (`sklearn.metrics.confusion_matrix`), loss/accuracy curves.
- **Model serialization**: `.pt` / `state_dict` (PyTorch) or `.keras` (Keras). Also save the **class list** (in the checkpoint or JSON) so `predict.py` maps indices back to disease names.
- **Zipping**: Python's `zipfile` or `shutil.make_archive`.

### Recommended Pipeline
1. List images and labels (from subfolder names).
2. **Stratified split** into train/validation, e.g. 80/20 (`sklearn.model_selection.train_test_split(..., stratify=labels)`). Verify **≥ 100 validation images**.
3. Augment **only the training split** to balance it (reuse Stage 2).
4. (Optional) Apply Stage 3 transforms such as background masking. If used in training, apply the **exact same preprocessing during prediction**.
5. Train, monitor validation accuracy each epoch, and keep the best model.
6. Print or log final validation accuracy so you can **prove > 90% during defense**.
7. Build the `.zip`: model, classes, augmented/transformed images—and keep `validation/` separated inside the archive so you can prove zero data leakage.

### Watch-outs
- **Fix random seeds** for reproducible splits and training.
- Apple and Grape can be trained as two separate models or one combined 8-class model—either is defensible; pick one and justify it.
- Training can take a while: start with small images (64 or 128 px) and a few epochs to verify the end-to-end pipeline before scaling up.
- *"Make sure you don't have any knowledge about the validation set"*: never tune hyperparameters by inspecting validation images one by one; use validation strictly for measurement.

---

## Stage 5: `predict.py` (Inference)

### Goal
`./predict.py path/to/image.JPG` loads the model, displays **the original image and the transformed image** side by side, and shows the **predicted class** (e.g. in the figure title and terminal output).

### Concepts to learn
- Reloading a saved model in evaluation mode (`model.eval()` + `torch.no_grad()` in PyTorch).
- Applying the **exact same preprocessing used during training** (resize, normalization stats, mask, etc.)—mismatched preprocessing is the #1 cause of bogus predictions.
- `argmax` on the logits/softmax output, then mapping index → class name.

### Watch-outs
- Decide whether `predict.py` reads directly from the `.zip` (`zipfile` reads without extracting) or from an extracted folder. **Never re-zip the archive after generating `signature.txt`**—the SHA-1 hash will change.
- Useful defense helper: a script that evaluates an entire folder (such as `validation/` via `eval_train.py`) and prints overall accuracy—the cleanest way to prove > 90%.

---

## Stage 6: Turn-In & Defense

### `signature.txt`
1. Generate the final `.zip` via `train.py` (augmented dataset + trained model).
2. Compute the hash: `sha1sum name.zip > signature.txt` (Linux) or `shasum name.zip > signature.txt` (macOS).
3. Push **only** code, `signature.txt` (and optionally `requirements.txt`). **Never push the dataset or the `.zip`.**
4. Keep the `.zip` safe and **do not modify it again**. During defense, the evaluator recomputes SHA-1; any mismatch means 0—even re-zipping or re-training changes the hash.

### Pre-Defense Checklist
- [ ] `flake8` passes with 0 errors across all files
- [ ] Every program has a clear `-h` usage message
- [ ] Zero crashes on bad paths, non-image files, empty folders, or corrupted images
- [ ] `Distribution` works on every dataset folder
- [ ] `Augmentation` displays and saves ≥ 6 variants with the expected filenames
- [ ] `Transformation` displays ≥ 6 transforms (single image) and saves cleanly in `-src/-dst` mode
- [ ] Works on a **small dataset** provided by the evaluator
- [ ] Validation accuracy > 90% proven on ≥ 100 unseen images
- [ ] `signature.txt` matches the `.zip` hash
- [ ] Environment installed and tested **before** evaluation (use goinfre on cluster machines)
- [ ] Ready to explain every augmentation, every PlantCV transform, the CNN architecture, and how data leakage and overfitting were prevented

---

## Rough Schedule

| Phase | Estimated Time |
|-------|----------------|
| Setup + Distribution | 0.5 – 1 day |
| Augmentation | 1 – 2 days |
| Transformation (including reading PlantCV docs) | 2 – 4 days |
| Learning CNNs + `train.py` | 3 – 5 days |
| `predict.py` + cleanup + signature | 1 day |

## Resources to Explore
- **PlantCV docs**: *VIS / RGB single plant workflow* tutorials, plus the `analyze`, `homology`, and `threshold` reference pages.
- **OpenCV-Python tutorials**: *Geometric Transformations of Images*, *Morphological Transformations*, *Changing Colorspaces*, *Thresholding*.
- **CNNs**: Stanford CS231n notes (ConvNets); PyTorch *Training a Classifier* (CIFAR-10) or Keras *Image classification from scratch*.
- **Overfitting & data leakage**: scikit-learn's *Common pitfalls and recommended practices*.
- **PlantVillage dataset**: the original paper, for understanding the classes and expected results.
