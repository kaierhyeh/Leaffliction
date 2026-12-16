<p align="right">
  <a href="#leaffliction-walkthrough">
    <img src="https://img.shields.io/badge/English-sienna?style=for-the-badge" />
  </a>
</p>

# [🔗Leaffliction](https://github.com/GauChau/leaffliction) 專案導讀

本文件為 **Leaffliction** 電腦視覺葉片病害分類專案之完整架構導讀：包含專案規範與禁止事項、現有實作進度健檢、資料分析與資料增強數學原理、PlantCV 影像特徵提取管線、`LeafCNN` 深度學習模型架構、系統管線設計、答辯前修復路線圖以及同儕評分答辯（Peer Evaluation Q&A）。

> 💡 **卷積神經網路（Convolutional Neural Network，CNN）** 是一種專門用來處理具有網格結構資料（尤其是圖像）的深度學習模型架構。它透過可訓練的濾波器（卷積核）自動由淺入深地提取空間特徵，而不需要人工手動設計特徵。與傳統全連接神經網路（每個像素都連接到每個神經元）不同，CNN 只關注局部區域並共用權重，大幅減少了參數量並保留了圖像的空間結構。
>
> <details>
>   <summary><strong>🔧 核心結構與組件</strong></summary>
>
> - **卷積層（Convolutional Layer）**：使用小型矩陣（稱為卷積核 / Kernel 或 濾波器 / Filter，常見為 `3×3`）在輸入圖像上滑動計算內積，生成特徵圖（Feature Map），用來偵測邊緣、角落或紋理等局部特徵。**步幅（Stride）** 與 **填充（Padding）** 則用來控制輸出特徵圖的大小。
> - **激活函數（Activation Function）**：引入非線性轉換，最常用的是 `ReLU`，讓網路能夠學習並表達複雜的非線性關係。
> - **池化層（Pooling Layer）**：對特徵圖進行降採樣（常見如最大池化 Max Pooling 或平均池化 Average Pooling），用來縮小尺寸、降低運算量，並提供一定程度的平移不變性（物體稍微移動仍能辨識）。
> - **展平與全連接層（Flatten & Fully Connected Layer）**：將多維的特徵圖展平為一維向量，送入傳統全連接層進行綜合判斷，最後通常透過 `Softmax` 輸出各類別的預測機率。
> - **正則化與殘差結構**：常見技術如 `Dropout`、批次標準化（Batch Normalization），以及殘差連接（Residual Connections，如 ResNet），用來防止過擬合並讓更深層的網路穩定訓練。
> </details>
>
> <details>
>   <summary><strong>🚀 為什麼 CNN 如此有效？</strong></summary>
>
> - **權重共用（Parameter Sharing）**：同一個卷積核在整張圖片上重複使用同一組權重，即使處理高解析度影像，參數量依然可控。
> - **層級化特徵提取**：淺層網路負責捕捉基礎特徵（線條、顏色、邊緣），深層網路則將這些基礎特徵組合成更複雜的局部構造與完整物體（例如從線條 → 眼睛、鼻子 → 人臉）。
> - **遷移學習（Transfer Learning）**：可以直接使用在大型資料集上預訓練好的 CNN 模型作為骨幹，再針對特定任務用少量資料進行微調。
> </details>


## 📖 目錄
- [I. 語言選擇與架構評估](#i-語言選擇與架構評估)
- [II. 專案規範、禁止事項與現況健檢](#ii-專案規範禁止事項與現況健檢)
  - [1. 基礎模組與驗收標準](#1-基礎模組與驗收標準)
  - [2. 禁止事項與扣分紅線](#2-禁止事項與扣分紅線)
  - [3. 現有專案進度與規範落差總覽](#3-現有專案進度與規範落差總覽)
- [III. Part 1 & Part 2：資料集分析與資料增強](#iii-part-1--part-2資料集分析與資料增強)
  - [1. 資料集分布分析 (`Distribution.py`)](#1-資料集分布分析-distributionpy)
  - [2. 幾何與光度資料增強 (`Augmentation.py`)](#2-幾何與光度資料增強-augmentationpy)
  - [3. 類別平衡演算法與資料洩漏防護 (Data Leakage)](#3-類別平衡演算法與資料洩漏防護-data-leakage)
- [IV. Part 3：PlantCV 影像轉換與特徵提取](#iv-part-3plantcv-影像轉換與特徵提取)
  - [1. 為什麼使用 CIE-LAB 色彩空間而非純 RGB？](#1-為什麼使用-cie-lab-色彩空間而非純-rgb)
  - [2. 7 種影像轉換管線與 9 通道色彩直方圖](#2-7-種影像轉換管線與-9-通道色彩直方圖)
  - [3. 多核心平行批次處理與邊界防護](#3-多核心平行批次處理與邊界防護)
- [V. Part 4：深度學習分類模型與訓練推論](#v-part-4深度學習分類模型與訓練推論)
  - [1. `LeafCNN` 網路架構與特徵維度推導](#1-leafcnn-網路架構與特徵維度推導)
  - [2. 訓練集統計量正規化 (`channel_stats`)](#2-訓練集統計量正規化-channel_stats)
  - [3. 完整生命週期：訓練 → 儲存 → 預測](#3-完整生命週期訓練--儲存--預測)
  - [4. 實測表現與進階強化建議](#4-實測表現與進階強化建議)
- [VI. 系統管線與模組架構](#vi-系統管線與模組架構)
- [VII. 繳交清單與答辯前收尾檢查](#vii-繳交清單與答辯前收尾檢查)
- [VIII. 答辯防守與評分應對 (Peer Evaluation Q&A)](#viii-答辯防守與評分應對-peer-evaluation-qa)

<br/>

## I. 語言選擇與架構評估

本專案採用 **Python 3.12 + PyTorch + PlantCV + OpenCV + Pillow + Matplotlib** 實現，並以 `uv` / `pyproject.toml` 管理依賴套件。

> 「Subject 明確建議使用 Python 並推薦 `plantCV` 處理葉片影像管線。本專案將模型定義與前處理抽離至共享模組 `model.py`，確保訓練（`train.py`）與推論（`predict.py`）使用完全一致的輸入正規化統計量（`mean`/`std`）與網路結構；在批次轉換大量影像時，使用 `ProcessPoolExecutor` 進行多核心平行運算，兼顧開發效率與執行效能。」


| 評估維度 | Python 3 + PyTorch + PlantCV |
| :--- | :--- |
| **植物影像處理** | ⭐⭐⭐ Subject 官方推薦 PlantCV，原生提供擬地標、ROI 過濾與病斑分析 |
| **深度學習訓練** | ⭐⭐⭐ PyTorch 動態計算圖、自動支援 CUDA / MPS / CPU |
| **批次轉換效能** | ⭐⭐⭐ 透過 `ProcessPoolExecutor` 跨核心平行處理，避開 GIL 瓶頸 |
| **代碼規範** | ⭐⭐⭐ 透過 `flake8` (`norminette_python`) 遵循 PEP 8 |

> 💡 什麼是 **PyTorch**？<br/>
> **PyTorch** 是由 Meta（Facebook）開源的**深度學習框架**（Deep Learning Framework），你可以把它想成「會自動幫你從錯誤中學習、而且能用顯示卡加速的超級 NumPy」。
> 它在本專案裡主要幫我們做了四件事：
> 1. **張量運算與硬體加速**（Tensor + Device）：把圖片轉成多維數字陣列（Tensor），在 `model.py` 自動偵測並切換到 cuda（NVIDIA GPU）、mps（Apple Silicon）或 cpu 運算。
> 2. **現成的神經網路積木**（`torch.nn`）：卷積層 `Conv2d`、池化層 `MaxPool2d`、防止死背的 `Dropout`、全連接層 `Linear`、損失函數 `CrossEntropyLoss` 全都封裝好了，像拼樂高一樣組起來即可。
> 3. **自動微分與反向傳播**（Autograd）：模型猜錯病害時，PyTorch 會自動算出「哪幾顆神經元要負責、該往哪個方向微調權重」（只要一行 `loss.backward()`）。
> 4. **資料載入工具**（`torchvision` / `DataLoader`）：自動按資料夾名稱標記類別（ImageFolder）、縮放/正規化圖片，並分批（Batch）餵給模型訓練。

### 專案模組目錄

```
Leaffliction/
├── signature.txt                 # 最終 learnings .zip 壓縮檔之 SHA-1 簽章（答辯必驗）
├── README.md                     # 雙語專案門面、環境建置（uv / venv）與快速開始指令
├── requirements.txt              # 鎖定版本之 pip 依賴清單（torch, plantcv, opencv, pillow, tqdm, flake8 等）
├── pyproject.toml                # Python >=3.12 與專案依賴定義
├── uv.lock                       # uv 精確鎖定檔
├── .python-version               # 鎖定 Python 3.12
├── .gitignore                    # 已忽略 images/, *.zip, *.pt, augmented_directory/ 等資料集產物
├── docs/
│   ├── walkthrough.md            # 本技術導讀與答辯手冊（中／英）
│   ├── tutorial.md                  # 從零實作逐步指南（中／英）
│   ├── evaluation.md             # 42 評分與答辯驗收指令清單
│   └── en.subject.pdf            # 官方題目規範手冊（Version 1.00）
└── scripts/
    ├── Distribution.py           # Part 1：依植物種類分組繪製長條圖與圓餅圖
    ├── Augmentation.py           # Part 2：9 種影像增強與多輪均勻資料集平衡
    ├── Transformation.py         # Part 3：PlantCV 7 種特徵轉換、9 通道直方圖與平行批次輸出
    ├── model.py                  # Part 4 共享模組：DEVICE 偵測、BASE/Normalize 轉換、LeafCNN 網路
    ├── train.py                  # Part 4：自動偵測類別、切分、平衡、訓練評估並打包 .zip
    ├── eval_train.py             # Part 4 驗證工具：批次計算準確率、檢查零資料洩漏與混淆矩陣
    └── predict.py                # Part 4：載入 model.pt 進行單張推論並顯示原圖＋去背圖
```

<br/>

## II. 專案規範、禁止事項與現況健檢

### 1. 基礎模組與驗收標準
依據 [`en.subject.pdf`](./en.subject.pdf)（Version 1.00），整個系統由 **前處理管線**（Part 1–3）與 **深度學習分類核心**（Part 4 + 共享模組 `model.py`）四個階段串接而成（點擊各項展開詳細驗收標準）：

<details>
  <summary><strong>Part 1 — 資料集分析（<code>Distribution.py</code>）</strong>：統計各病害照片張數，發現類別不平衡</summary>

  - 接收目錄路徑，遞迴掃描子目錄影像，以子目錄名稱作為圖表標籤。
  - 依**每個植物種類（plant type）**輸出圓餅圖（Pie Chart）與長條圖（Bar Chart），並須相容資料集中所有目錄。
</details>

<details>
  <summary><strong>Part 2 — 資料增強（<code>Augmentation.py</code>）</strong>：用 9 種幾何與光度變換幫少數類別補齊照片</summary>

  - **單圖模式**：顯示並儲存至少 **6 種**資料增強結果，檔名格式為 `<原檔名>_<增強類型>.<副檔名>`（如 `image (1)_Flip.JPG`）。
  - **資料集平衡模式**：平衡各品種與病害的影像張數，並輸出至 `augmented_directory` 供評分使用。
</details>

<details>
  <summary><strong>Part 3 — 影像轉換（<code>Transformation.py</code>）</strong>：用 PlantCV（CIE-LAB 色彩空間）做葉片去背、標出病斑與幾何特徵</summary>

  - **單圖模式**：直接輸入圖片路徑時，顯示至少 **6 種**影像特徵轉換（範例含 Original, Gaussian blur, Mask, ROI objects, Analyze object, Pseudolandmarks, Color histogram）。
  - **目錄批次模式**：支援 `-src <目錄> -dst <目標目錄>` 及轉換選項旗標（如 `-mask`），並提供 `-h` 使用說明。
</details>

<details>
  <summary><strong>Part 4 — 影像分類（<code>model.py</code> / <code>train.py</code> / <code>predict.py</code>）</strong>：以共享 <code>LeafCNN</code> 網路訓練、打包並推論葉片病害</summary>

  - **共享大腦（`model.py`）**：抽離 `LeafCNN` 4 層卷積網路、縮放與正規化管線，確保「訓練怎麼看圖，預測就怎麼看圖」（詳見 [第 V 節](#v-part-4深度學習分類模型與訓練推論)）。
  - **`train.[ext] <目錄>`**：讀取子目錄影像、進行增強/轉換與訓練，並將**訓練模型與增強/修改後的影像**打包成 `.zip` 檔案。
  - **`predict.[ext] <圖片>`**：載入訓練好的模型，同時顯示**原始圖片與轉換後圖片**，並輸出預測病害類別。
  - **驗證準確率門檻**：必須切分 Training 與 Validation 集；**Validation 集準確率須大於 90%（$> 90\%$），且至少包含 100 張影像**。
</details>

### 2. 禁止事項與扣分紅線
a. **嚴禁將資料集上傳至 Git 倉庫（違者 0 分）**：
   > *"It is of course FORBIDDEN to turn in your data set in your Git repository."*
   - 倉庫中**僅應保留程式碼與根目錄的 `signature.txt`**。
b. **`signature.txt` SHA-1 雜湊驗證（不一致直接 0 分）**：
   > *"During the defense, the signature of the signature.txt file will be compared with the one of your data set. If the two of them are not identical, your grade will be 0."*
   - 根目錄必須存在 `signature.txt`，內容為最終提交之 `.zip`（包含資料集與訓練模型）透過 `sha1sum directory.zip`（Linux）或 `shasum directory.zip`（macOS）產生的 SHA-1 簽章。
c. **不可發生未處理崩潰（Crash = 0 分）**：
   - 任何檔案不存在、非圖片格式、空目錄或無權限錯誤皆必須優雅處理並退出，不可出現未捕獲例外或記憶體崩潰。
d. **Python 規範強制遵循 `flake8`**：
   - 規範指定 `alias norminette_python=flake8`，所有提交之 `.py` 檔案須通過 `flake8` 零錯誤檢查。
e. **嚴禁驗證集洩漏或過度擬合造假**：
   > *"Make sure you don't have any knowledge about the validation set or on overfitting prior to the assessment, so your results don't look suspicious."*

### 3. 現有專案進度與規範落差總覽

| 項目 | 規範要求 | 目前狀態 | 驗證結果與剩餘微調 |
| :--- | :--- | :---: | :--- |
| **Part 1 (`Distribution.py`)** | 依植物種類分別繪製圓餅圖與長條圖 | ✅ 已完成 | 依 `fruitdict` 分植物輸出獨立圖表（含 `suptitle` 與 `tight_layout`）；可選微調：`sorted()` 固定排序、支援多層巢狀輸入。 |
| **Part 2 (`Augmentation.py`)** | 檔名 `Augmentation.py`、$\ge 6$ 種增強、`augmented_directory` | ✅ 已完成 | 實作 9 種增強、預設輸出 `augmented_directory`、單次計算 `out = func(img)`、多輪洗牌支援極端不平衡（`n > 9`）。 |
| **Part 3 (`Transformation.py`)** | 單圖顯示 $\ge 6$ 種轉換 + 直方圖；批次 `-src/-dst` + `-h` | ✅ 已完成 | 7 種轉換 + 9 通道直方圖 + 多核心平行輸出；已修復 `-disease` 鍵名與損毀檔案 `RuntimeError` 防護（僅餘 `-h` 敘述字詞與空遮罩 `max(n, 1)` 可選微調）。 |
| **Part 4 (`train.py`)** | `./train.py <dir>` 訓練並打包 `.zip`；驗證準確率 $> 90\%$（$\ge 100$ 張） | ✅ 已完成 | 實測驗證集準確率 **96.12%（1,442 張未見影像，每類 $\ge 94\%$）**；支援一鍵切分/平衡/訓練/打包 `.zip` 與 `find_classes()` 任意深度類別偵測。 |
| **Part 4 (`predict.py`)** | `./predict.py <image>` 顯示「原圖 + 轉換圖」與預測類別 | ✅ 已完成 | 支援單一必填參數 `<image>`（可選 `-model`），並排顯示 Original 與 PlantCV Mask 轉換圖及預測類別。 |
| **Turn-in (`signature.txt` & Repo)** | 根目錄 `signature.txt`、純淨倉庫、`flake8` 0 錯誤 | ✅ 已完成 | `flake8 .` **0 錯誤**、已補齊 `chmod +x`、`tqdm` 鎖定、`RuntimeError` 防護與單圖 `-dst` 輸出，並整理 `docs/` 技術文件。 |

<br/>

## III. Part 1 & Part 2：資料集分析與資料增強

### 1. 資料集分布分析 ([`scripts/Distribution.py`](../scripts/Distribution.py))
- **現有實作**：
  - 使用 `pathlib.Path.iterdir()` 掃描目標目錄下的子目錄，以副檔名集合 `EXTS = {".jpg", ".jpeg", ".png"}`（不分大小寫）過濾圖片。
  - 利用 `directory.name.partition('_')` 拆出植物種類（如 `Apple`、`Grape`），建立 `fruitdict[fruit][directory.name] = len(images)`。
  - 遍歷 `fruitdict.items()`，**為每種植物獨立繪製一組 `Bar + Pie` 圖表**（含 `fig2.suptitle(f"{fruit} class distribution")`、旋轉標籤防重疊、`autopct="%1.1f%%"` 百分比標註與 `tight_layout()`）。
- **可選微調建議**：
  - 使用 `sorted()` 固定子目錄排序以維持顏色與長條順序一致；若希望支援傳入兩層巢狀根目錄（如 `leaves/` 內含 `Apple/Apple_healthy/`），可改用遞迴尋找含圖片的葉節點目錄。

![原始資料集分布（平衡前）](./img/distribution_raw.png)

### 2. 幾何與光度資料增強 ([`scripts/Augmentation.py`](../scripts/Augmentation.py))
資料增強的核心目的是：**「把有限的照片變出各種真實世界可能遇到的拍攝變化」**，一方面補齊少數類別張數，另一方面強迫 CNN 學會辨識**病斑本質**，而不是死背「葉子尖端一定朝右上角」或「光線一定很亮」。

本專案以 Pillow + NumPy 自行實作了 **9 種**變換（超越規範最低 6 種要求），可分為**幾何形變（7 種）**與**光度／畫質（2 種）**：

| 類別 | 名稱 | 具體怎麼變換（差異） | 模擬現實情境與對模型的用處 |
| :---: | :--- | :--- | :--- |
| **幾何** | **1. Flip（水平翻轉）** | 左右鏡像對調（`ImageOps.mirror`）。 | 葉子朝左或朝右長都是一樣的病，教模型具備**左右對稱不變性**。 |
| **幾何** | **2. Rotate（旋轉）** | 隨機旋轉 $-45^\circ \sim +45^\circ$，白底補邊再縮放回原尺寸。 | 農民或相機拍葉子時角度歪斜，教模型**不管葉子轉幾度都認得出來**。 |
| **幾何** | **3. Crop（裁切放大）** | 取中心 $70\% \sim 90\%$ 區域再放大回原尺寸。 | 模擬鏡頭拉近（Zoom-in）或葉片邊緣被切掉，強迫模型專注看**局部病斑細節**而非整個輪廓。 |
| **幾何** | **4. Shear（錯切／傾斜）** | 仿射變換（$2 \times 3$ 矩陣），把矩形沿水平方向「推成平行四邊形」，平行線仍保持平行。 | 模擬葉片斜放或略微傾斜觀看時的線性形變。 |
| **幾何** | **5. Skew（透視梯形）** | 透視變換（$3 \times 3$ 矩陣，8 自由度），把上邊界往內縮變成**梯形**（近大遠小，平行線不再平行）。 | 模擬相機由下往上斜拍葉子時的**俯仰透視感**（比 Shear 更立體）。 |
| **幾何** | **6. Projective（任意透視）** | 同為 $3 \times 3$ 透視變換，但**四個角落全部各自隨機往內縮**，不只對稱縮上邊。 | 模擬任意 3D 歪斜角度拍攝，比 Skew 變化更自由、難度更高。 |
| **幾何** | **7. Distortion（波浪畸變）** | 非線性像素重映射，用二維正弦波 $\sin$ 讓畫面產生水波般的局部彎曲。 | 模擬葉片本身**捲曲、皺摺、不平整**或鏡頭畸變，避免模型只認平坦的葉面。 |
| **光度** | **8. Contrast（對比度）** | 強化亮暗差異（倍數 `1.5 ~ 3.0`）。 | 模擬強烈陽光直射、不同手機相機自動調色，讓模型不會因為**光線強弱**誤判健康或生病。 |
| **畫質** | **9. Blur（高斯模糊）** | 高斯模糊濾波（半徑 `1 ~ 4`）。 | 模擬拍照手震、沒對焦或低解析度鏡頭，避免模型過度依賴極細微的高頻雜訊。 |

> 💡 **一句話區分最容易搞混的三個幾何變換**：
> - **Shear**：推成「平行四邊形」（平行線維持平行）。
> - **Skew**：推成「對稱梯形」（像從下往上斜拍，有近大遠小）。
> - **Projective**：四個角「隨意不對稱亂拉」（任意 3D 視角投影）。

其中，**透視變換矩陣係數**（`perspective_coeffs`）透過求解 4 組對應點 $(x_i, y_i) \leftrightarrow (u_i, v_i)$ 構成的 $8 \times 8$ 線性方程組 $M\mathbf{c} = \mathbf{b}$ 獲得：
$$u = \frac{c_0 x + c_1 y + c_2}{c_6 x + c_7 y + 1}, \quad v = \frac{c_3 x + c_4 y + c_5}{c_6 x + c_7 y + 1}$$

而 **彈性畸變**（`distortion`）則對每個像素座標 $(x, y)$ 施加週期性正弦位移場：
$$x_{\text{src}} = \text{clip}\!\left(x + A_x \sin\!\left(\frac{2\pi y}{h/2}\right), 0, w-1\right), \quad y_{\text{src}} = \text{clip}\!\left(y + A_y \sin\!\left(\frac{2\pi x}{w/2}\right), 0, h-1\right)$$

> 💡 **單圖模式輸出說明**：執行 `./scripts/Augmentation.py <image>` 時，每種增強只計算一次 `out = func(img)`，同時用於視窗展示並儲存在該圖片旁的 `augmented_directory/` 資料夾中（不會汙染原始類別目錄）。

![單張 9 種資料增強效果](./img/augmentation.jpg)

### 3. 類別平衡演算法與資料洩漏防護 (Data Leakage)

![資料增強平衡後之類別分布](./img/distribution_balanced.png)
- **為什麼需要「把 `train/` 裡張數較少的病害用增強補齊」？**
  1. **避免多數類霸權（Majority Class Bias）**：當資料集極度不平衡（例如 `Apple_healthy` 有 1,640 張，而 `Apple_cedar_apple_rust` 僅 275 張）時，多數類在 `CrossEntropyLoss` 中主導梯度更新，模型即使偏向猜測多數類也能拿到不錯的總分，導致少數病害的召回率（Recall）嚴重下滑。補齊後能讓每個類別在每個 epoch 獲得均等的學習權重。
  2. **為什麼用「增強」而非直接複製原圖？**：單純把原圖複製數份只會讓模型死背特定照片的背景與雜訊（Overfitting）；透過幾何與光度變換生成「**病害語意相同、拍攝條件不同**」的新樣本，才能在補齊數量的同時強化泛化能力。
  3. **為什麼只補 `train/` 而不補 `validation/`？**：確保驗證集維持 100% 未見過的真實原圖，杜絕資料洩漏並真實反映泛化表現。
- **多輪均勻補齊與增強挑選策略 (`balance_class`)**：
  令最大類別張數為 $T$，當前類別原有 $N$ 張，需新增 $T - N$ 張。透過 `ratio, extra = divmod(T - N, N)` 計算每張原圖需生成的增強張數 $n_i = \text{ratio} + \mathbb{1}[i < \text{extra}]$；接著以 `turn, j = divmod(k, len(names))` 分輪洗牌（每進入新一輪呼叫 `random.shuffle(names)`），並於第 2 輪起加上輪次後綴（如 `_Flip1`、`_Crop2`）。這確保了：
  - 每張原圖貢獻平均且變化多元；
  - 即使遇到極端不平衡（需要 $n_i > 9$，如 1 張對 20 張），也不會觸發 `ValueError` 或覆寫舊檔。
  - *實務挑選提醒*：`Flip`、`Rotate`、`Crop`、`Contrast` 最安全有效；`Blur` 與透視類（`Skew`/`Projective`/`Distortion`）須控制強度，避免抹除細小病斑或引入過多白色補邊；應避免大幅度色相（Hue）偏移，以免破壞病害關鍵顏色訊號。
- **核心原則：先切分、再增強（Split BEFORE Augment）**：
  本專案在 [`scripts/train.py`](../scripts/train.py) 中正確實踐了防資料洩漏順序：
  1. 先執行 `split_dataset()` 將原始資料按類別分層切分為 `80% train` 與 `20% validation`（固定 `seed=40`）。
  2. **僅對 `train/` 目錄執行 `ag.balance_dataset()`**，完全不觸碰 `validation/`。
  - 若先增強再切分，同一片葉子的原圖與旋轉圖會分別落入訓練集與驗證集，造成驗證準確率虛高（即 Subject 第 10 頁警告的 *"results look suspicious"*）。

<br/>

## IV. Part 3：PlantCV 影像轉換與特徵提取

### 1. 為什麼使用 CIE-LAB 色彩空間而非純 RGB？
在葉片影像分析中，RGB 三通道高度耦合「亮度（光影）」與「色相」，陰影會導致綠色葉片與灰白背景在 RGB 難以切分。本專案 [`scripts/Transformation.py`](../scripts/Transformation.py) 採用 **CIE-LAB 色彩空間**實現高精度的去背與病斑提取：

- **`b` 通道（藍 ↔ 黃軸）用於葉片去背（`masker`）**：
  - 植物葉片富含葉綠素與類胡蘿蔔素，在 `b` 通道呈現高數值（偏黃）；灰白色背景則趨近中性值。
  - 流程：`rgb2gray_lab(img, "b")` → Otsu 自適應二值化（`pcv.threshold.otsu`）→ 移除面積 $< 200$ px 的雜訊（`pcv.fill`）→ 填補葉片內部孔洞（`pcv.fill_holes`）→ ROI 僅保留最大連通物件（`pcv.roi.filter(..., "largest")`）。

![PlantCV 遮罩提取流程](./img/mask_steps.png)

- **`a` 通道（綠 ↔ 紅/洋紅軸）用於病斑偵測（`draw_disease`）**：
  - 健康葉片在 `a` 通道數值偏低（綠色）；褐斑、鏽病、黑腐等病變區域數值偏高（偏紅/棕）。
  - 流程：對 `a` 通道做二值化（閾值 `125`），並將葉片遮罩向內侵蝕（`pcv.erode(leaf, 9, 1)`）以排除葉緣陰影干擾，取交集去噪後計算病斑佔總葉面積比例（`ratio %`）並以紅色輪廓標出。

### 2. 7 種影像轉換管線與 9 通道色彩直方圖
單圖模式（`./Transformation.py <image>`）會一次顯示 **Original + 7 種轉換（2×4 網格）** 與獨立視窗的 **9 通道色彩直方圖**：

| 編號 | 轉換名稱 | CLI 旗標 | 實作原理與用途 |
| :---: | :--- | :---: | :--- |
| 1 | `Gaussian_blur` | `-blur` | LAB `b` 通道 Otsu 二值化後施以 $5 \times 5$ 高斯模糊平滑邊緣 |
| 2 | `Mask` | `-mask` | 套用清理後之葉片遮罩，將背景替換為純白（`pcv.apply_mask(..., "white")`） |
| 3 | `Roi_objects` | `-roi` | 以全圖為 ROI 篩選最大物件（葉片），將葉片著色為綠色並繪製藍色 ROI 框 |
| 4 | `Analyze_object` | `-analyze` | `pcv.analyze.size(img, leaf)` 繪製凸包、主軸、中心點與葉片面積/周長幾何特徵 |
| 5 | `Pseudolandmarks` | `-landmarks` | `pcv.homology.x_axis_pseudolandmarks` 沿 X 軸提取頂部（藍）、底部（洋紅）與中心（橘）擬地標點 |
| 6 | `Disease` | `-disease` | LAB `a` 通道擷取紅/棕病斑輪廓並標註受感染面積百分比 |
| 7 | `Edges` | `-edges` | 對白底去背葉片執行 Canny 邊緣偵測（`pcv.canny_edge_detect`） |
| 8 | `Color histogram` | *(單圖自動顯示)* | 僅在葉片遮罩內計算 BGR (3) + HSV (3) + LAB (3) 共 9 通道像素強度佔比（%）分布曲線 |

![PlantCV 7 種影像特徵轉換](./img/transformation.jpg)

![9 通道葉片色彩直方圖](./img/color_histogram.png)

### 3. 多核心平行批次處理與邊界防護
- **效能與穩定性亮點**：
  - 批次模式（`-src <dir> -dst <dir>`）透過 `concurrent.futures.ProcessPoolExecutor` 搭配 `chunksize=64` 平行處理所有影像，並完整保留來源目錄的類別子資料夾結構（`dst / image.relative_to(src)`）。
  - 已修正 `-disease` 旗標鍵名為 `"Disease"`、移除 PlantCV 教學殘留 `WorkflowInputs`、`pcv.readimage(str(source))` 改傳字串並捕獲 `RuntimeError`，確保損毀圖檔或錯誤路徑不會吐出 raw traceback。
- **可選微調**：
  1. `arg_parser()` 的 `description` 仍殘留 `"or balance a dataset through image augmentation"` 字樣，可簡化為純轉換描述。
  2. `color_histogram()` 中 `hist = ... * 100 / n` 可改為 `max(n, 1)`，避免極端無葉片影像造成除以零或 `NaN`。

<br/>

## V. Part 4：深度學習分類模型與訓練推論

### 1. `LeafCNN` 網路架構與特徵維度推導 ([`scripts/model.py`](../scripts/model.py))
專案將 `LeafCNN` 網路定義、圖片縮放與正規化統一抽離至共享模組 `model.py`，讓 `train.py` 與 `predict.py` 共用同一份結構，確保「訓練怎麼看圖，預測就怎麼看圖」。

**`LeafCNN`（4 層卷積神經網路）如何看懂葉子？**
- 輸入是一張 $128 \times 128$ 的 RGB 彩色圖（形狀 `(3, 128, 128)`）。
- **特徵提取器 `self.features`**（4 個 `Conv2d(3×3, padding=1) → ReLU → MaxPool2d(2)` 區塊）：每經過一層，圖片長寬砍半（`128 → 64 → 32 → 16 → 8`），通道數變深（`3 → 32 → 64 → 128 → 128`），直覺上就像人眼由淺入深看圖：
  - 第 1 層抓「顏色、葉片邊緣」
  - 第 2 層抓「細小斑點、紋理」
  - 第 3 層抓「葉脈與病斑形狀」
  - 第 4 層濃縮成高階語意特徵（128 張 $8 \times 8$ 特徵圖）
- **分類頭 `self.classifier`**：把 $128 \times 8 \times 8 = 8192$ 個特徵攤平（`Flatten`）→ `Dropout(0.5)`（訓練時隨機遮住一半神經元，逼它不要死背單一特徵）→ `Linear(8192 → 256)` → `Linear(256 → num_classes)`，最後輸出每個病害類別的分數（Logits）：

| 網路層 | 輸出張量形狀 `(C, H, W)` | 設計目的 |
| :--- | :---: | :--- |
| **Input** | `(3, 128, 128)` | 經 `Resize(128, 128) → ToTensor → Normalize(mean, std)` |
| **Block 1**: `Conv(3→32, k=3, p=1) + ReLU + Pool(2)` | `(32, 64, 64)` | 萃取基礎色澤與葉緣輪廓 |
| **Block 2**: `Conv(32→64, k=3, p=1) + ReLU + Pool(2)` | `(64, 32, 32)` | 組合局部紋理與小斑點特徵 |
| **Block 3**: `Conv(64→128, k=3, p=1) + ReLU + Pool(2)` | `(128, 16, 16)` | 萃取中尺度葉脈與病斑分布 |
| **Block 4**: `Conv(128→128, k=3, p=1) + ReLU + Pool(2)` | `(128, 8, 8)` | 高階語意表徵，壓縮空間維度 |
| **Flatten + Dropout(0.5)** | `(8192,)` | 隨機丟棄 50% 神經元抑制過擬合 |
| **FC1**: `Linear(8192 → 256) + ReLU` | `(256,)` | 非線性特徵整合 |
| **FC2**: `Linear(256 → num_classes)` | `(num_classes,)` | 輸出各類別分數，搭配 `CrossEntropyLoss` |

### 2. 訓練集統計量正規化 (`channel_stats`)
在 [`scripts/train.py`](../scripts/train.py) 中，`channel_stats(root / "train")` 以單趟串流公式計算**訓練集**所有像素的 RGB 三通道均值 $\mu_c$ 與標準差 $\sigma_c$：
$$\mu_c = \frac{1}{N}\sum_{i=1}^{N} x_{i,c}, \qquad \sigma_c = \sqrt{\frac{1}{N}\sum_{i=1}^{N} x_{i,c}^2 - \mu_c^2}$$
- **防洩漏設計**：僅用 `train/` 計算統計量，再套用至 `validation/` 與 `predict.py`。
- **模型自包含封裝**：`model.pt` 同時儲存 `state_dict`、`classes`、`mean`、`std`，確保推論階段不依賴外部硬編碼參數。

### 3. 完整生命週期：訓練 → 儲存 → 預測

#### (1) 訓練（[`scripts/train.py`](../scripts/train.py)）
整個流程嚴格遵守**防資料洩漏（No Data Leakage）**原則：
1. **先切分考卷（`split_dataset`）**：先把原始資料依每個類別隨機切成 `80% train`（練習題）與 `20% validation`（模擬考，完全不動）。
2. **只增強練習題（`ag.balance_dataset`）**：只把 `train/` 裡張數較少的病害用增強補齊，兼顧各類別學習權重與防過擬合，同時避免同一片葉子的原圖和旋轉圖分別跑到訓練集與驗證集（詳見 [III.3 類別平衡理由](#3-類別平衡演算法與資料洩漏防護-data-leakage)）。
3. **算正規化尺規（`channel_stats`）**：只掃描 `train/` 算出 RGB 三通道的 `mean` 與 `std`，把像素壓成均值 0、標準差 1 的分布，讓網路收斂更快更穩。
4. **反覆刷題修正（`train`）**：每個 epoch 每次拿 64 張圖（`batch_size=64`），重複最核心的 5 步：
   - `model(data)`：**寫考卷**（正向傳播，預測每張圖屬於哪種病）。
   - `loss_func(...)`：**對答案算扣分**（`CrossEntropyLoss` 算出猜錯多嚴重）。
   - `optimizer.zero_grad()`：**清空上一題的草稿**（清除舊梯度）。
   - `loss.backward()`：**檢討哪裡觀念錯**（反向傳播算出每個權重的修正方向）。
   - `optimizer.step()`：**更新筆記**（`Adam` 優化器實際微調權重）。

#### (2) 儲存與打包（[`scripts/train.py`](../scripts/train.py#L136-L174)）
訓練結束後，透過 `torch.save({...}, root / "model.pt")` 將四樣關鍵資產打包進同一個自包含（Self-contained）的 `.pt` 檔案，並呼叫 `make_zip()` 連同 `train/`、`validation/` 與 `exemple/` 一起壓縮成 `<dir>_learnings.zip`：
- **`state_dict`**：網路裡所有學好的數字權重（大腦記憶）。
- **`classes`**：類別編號對照表（如 `0 → Apple_Black_rot`, `1 → Apple_healthy`），讓輸出從數字轉回病害名稱。
- **`mean` / `std`**：訓練時算出的正規化尺規，確保未來預測新照片時用完全一致的標準縮放數值。

#### (3) 預測（[`scripts/predict.py`](../scripts/predict.py)）
1. **載入大腦（`load_model`）**：讀取 `model.pt`（預設 `images_learnings/model.pt`，可用 `-model` 指定）→ 用 `len(classes)` 建立空殼 `LeafCNN` → 灌入 `state_dict` 權重 → 呼叫 `model.eval()`（**進入考試模式，關閉 Dropout**）→ 用存好的 `mean`/`std` 重建前處理管線。
2. **單張推論與視覺化（`predict` + `show_all`）**：
   - 把輸入圖片轉成 RGB → 套用 `transform` 變成 `[3, 128, 128]` → `.unsqueeze(0)` 加上 batch 維度變成 `[1, 3, 128, 128]`。
   - 在 `with torch.no_grad():` 內執行 `model(x)`（考試時不計算梯度，省記憶體且更快）。
   - 用 `scores.argmax(1).item()` 找出最高分編號，查 `classes` 表印出病害名稱，並呼叫 `Transformation.transform(args.image, ["Mask"])` 並排顯示 **Original 原圖**與 **Transformed 去背圖**。

### 4. 實測表現與進階強化建議
- **已驗證成果**：
  - 完整 8 類葉片資料集（每類平衡至 1,312 張訓練圖）上，**Validation 準確率達 `96.12%`（共 `1,442` 張未見原圖，且 8 個類別各自準確率皆 $\ge 94\%$）**，大幅超越 Subject 要求的 `> 90%`（$\ge 100$ 張）。
  - 已支援一鍵式 Subject CLI：`./scripts/train.py <dir>`（整合 `find_classes()` 任意深度類別掃描、切分、僅平衡 `train/`、每 epoch 輸出指標、`make_zip()` 打包）與 `./scripts/predict.py <image>`。

![eval_train.py 批次驗證與零洩漏檢查結果](./img/eval_result.png)
- **可選進階強化（不影響現有已驗證模型與 `signature.txt`）**：
  1. **極小測試集防呆**：`split_dataset()` 中 `cut = int(len(files) * val_ratio)` 若遇答辯小資料集（單類 $< 5$ 張圖）會切出 `0` 張驗證圖，建議改為 `max(1, int(len(files) * val_ratio))`（當 `len(files) >= 2`）。
  2. **安全載入強化**：`predict.py` 已補齊 `RuntimeError` 與 `KeyError` 異常攔截；若需消除 PyTorch 安全提示，可另於 `torch.load()` 加上 `weights_only=True`。
  3. **訓練輪數與隨機種子穩定化（Per-Class 穩定度）**：目前 `train.py` 的 `main()` 為了兼顧訓練速度預設跑 `5` 個 epoch（`train()` 函式預設為 `10`）且未固定 `torch.manual_seed()`，因此每次重訓整體驗證準確率約落在 `95%–96%`，個別大類（如未經增強的 `Apple_healthy`）偶爾可能略低於 90%。若想讓**所有單一類別**更穩定達 `93%+` 且結果可完全重現，可將 `train(dst, 5)` 調整為 `8–10` 個 epoch 並於訓練前加入 `torch.manual_seed(24)`（註：重訓後須同步更新 `signature.txt`）。
  4. **模型擴充方向（未來延伸）**：若需挑戰更複雜野外背景資料集，可為 `LeafCNN` 加入 `nn.BatchNorm2d`、`AdaptiveAvgPool2d`、Best Checkpoint 存檔，或微調預訓練 `ResNet18` / `MobileNetV3-Small`。

<br/>

## VI. 系統管線與模組架構

```
                    ┌──────────────────────────────┐
                    │   Raw Dataset (./Apple ...)  │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │  Part 1: Distribution.py     │
                    │  (類別統計、圓餅圖 + 長條圖)   │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │  Stratified Split (80 / 20)  │◄─── 防資料洩漏關鍵界線
                    └──────┬───────────────┬───────┘
                           │ Train (80%)   │ Validation (20%, >=100 張, 絕不增強)
                           ▼               │
             ┌─────────────────────────┐   │
             │ Part 2: Augmentation.py │   │
             │ (9種增強平衡各類至 max)   │   │
             └─────────────┬───────────┘   │
                           │               │
             ┌─────────────▼───────────┐   │
             │ Part 3: Transformation  │   │
             │ (PlantCV LAB去背/特徵)   │   │
             └─────────────┬───────────┘   │
                           │               ▼
             ┌─────────────▼───────────────────────┐
             │  Part 4: train.py + model.py        │
             │  (channel_stats → LeafCNN → val>90%)│
             └──────┬──────────────────────┬───────┘
                    │                      │
          ┌─────────▼──────────┐ ┌─────────▼──────────┐
          │ model.pt + 影像.zip │ │ Part 4: predict.py │
          │ → sha1sum 寫入     │ │ (原圖 + 轉換圖 +    │
          │   signature.txt    │ │  預測病害類別)      │
          └────────────────────┘ └────────────────────┘
```

### 各模組職責一覽
1. **[`scripts/Distribution.py`](../scripts/Distribution.py)**：掃描類別目錄並按植物種類分組，獨立輸出長條圖與圓餅圖以視覺化類別不平衡。
2. **[`scripts/Augmentation.py`](../scripts/Augmentation.py)**：提供 9 種幾何/光度影像增強函式、`augment_image()` 單圖展示存檔、以及支援多輪洗牌的 `balance_dataset()` 供資料集平衡與 `train.py` 呼叫。
3. **[`scripts/Transformation.py`](../scripts/Transformation.py)**：封裝 PlantCV LAB 去背、ROI 篩選、形態分析、擬地標、病斑比例標註、Canny 邊緣與 9 通道色彩直方圖，支援單圖檢視與多進程批次轉換。
4. **[`scripts/model.py`](../scripts/model.py)**：集中管理硬體加速裝置偵測（CUDA / MPS / CPU）、影像張量轉換與正規化工具 `make_transform()`，以及 4 層卷積網路 `LeafCNN`。
5. **[`scripts/train.py`](../scripts/train.py)**：協調任意深度類別偵測（`find_classes`）、分層切分、訓練集平衡、像素均值/標準差統計、逐 epoch 訓練評估、`model.pt` 儲存與 `.zip` 打包。
6. **[`scripts/predict.py`](../scripts/predict.py)**：載入 `model.pt` checkpoint，對指定單張葉片影像進行前處理、推論分類，並並排顯示原圖與 PlantCV 去背轉換圖。

<br/>

## VII. 繳交清單與答辯前收尾檢查

### 已完成項目 ✅
- [x] **產生 `signature.txt`**：根目錄已建立 `signature.txt`（對應 `images_learnings.zip` 的 SHA-1 雜湊），且資料集與 `.zip` 均被 `.gitignore` 排除。
- [x] **`flake8 scripts/` 零違規**：6 處 PEP 8 違規全數修復，實測 `flake8 scripts/` 通過。
- [x] **修復核心執行期 Bug**：統一 `Transformation.py` 的 `-disease` 鍵名並補上 `RuntimeError` 防護；修正 `train.py` 的 `create_masked_dataset(Path(args.trans))`；修正 `Augmentation.py` 單圖重複呼叫隨機增強與 `n > 9` 多輪平衡問題。
- [x] **完整對齊 Subject 規範**：更名為 `Augmentation.py`（預設 `augmented_directory`）；`Distribution.py` 依植物種類獨立繪圖；`train.py <dir>` 一鍵訓練並打包 `.zip`；`predict.py <image>` 並排顯示原圖＋去背圖與預測類別。
- [x] **驗證準確率突破 90%**：實測於 **1,442 張未見驗證圖達 `96.12%`（每類 $\ge 94\%$）**。
- [x] **倉庫清理與依賴匯出**：已移除 `MEMO_*.md`、`tutorial.md`、`CLAUDE.md`、`scripts/test.py`、`src/` 雜檔，並補齊 `requirements.txt` 與 `README.md`。

### 後續穩定性加固 ✅
- [x] **腳本可執行權限與倉庫清理**：所有可執行腳本均已設定 `755` 權限，過時審查檔已清除。
- [x] **補齊 `tqdm` 依賴鎖定**：加入 `pyproject.toml`、`uv.lock` 並於 `requirements.txt` 鎖定版本，`uv sync` 可直接執行 `train.py`。
- [x] **補齊 `RuntimeError` 防護**：`predict.py` 與 `train.py` 皆已攔截 PlantCV `RuntimeError`（與損毀 checkpoint `KeyError`）。
- [x] **修正單圖增強輸出路徑**：`Augmentation.py` 單張模式改存至 `-dst`（預設 `./augmented_directory/`），不再寫入類別資料夾造成巢狀報錯。

<br/>

## VIII. 答辯防守與評分應對 (Peer Evaluation Q&A)

### Q1：「為什麼要將資料集切分（Train/Validation）放在資料增強（Augmentation）之前？」
**回答**：
「如果先增強再切分，同一張原始葉片照片的鏡像或旋轉版本會同時出現在訓練集與驗證集中，造成嚴重的 **Data Leakage（資料洩漏）**。這會讓驗證準確率虛高，無法反映模型對真正未見影像的泛化能力。因此我們在 `train.py` 中強制先執行 `split_dataset()` 切出獨立的 `validation/`（20%），再僅對 `train/` 執行 `balance_dataset()` 平衡類別，且像素正規化統計量 `mean`/`std` 也只從 `train/` 計算。」

### Q2：「PlantCV 去背為什麼選擇 CIE-LAB 的 `b` 通道，而病斑偵測卻用 `a` 通道？」
**回答**：
「RGB 三通道會同時受到光照強度與陰影影響，難以用單一閾值切開葉片與背景。CIE-LAB 將亮度獨立在 `L` 通道，色彩資訊分離在 `a`（綠 ↔ 紅）與 `b`（藍 ↔ 黃）：
- 健康與枯黃葉片在 `b` 通道都明顯偏向高值，與灰白背景對比最強，搭配 Otsu 自適應二值化與形態學填洞（`fill` / `fill_holes`）即可乾淨去背。
- 葉片病害（如黑腐、鏽病、斑點）多呈紅褐色，在 `a` 通道數值顯著高於健康綠色組織，將葉片遮罩內縮（`erode`）排除葉緣陰影後，即可精準框出病斑並計算感染面積百分比。」

### Q3：「你的模型如何防止過擬合？如何現場證明驗證準確率超過 90%？」
**回答**：
「我們透過四層機制防範過擬合：（1）對訓練集進行 9 種幾何與光度資料增強並平衡各類至 1,312 張；（2）使用訓練集統計量做 Per-Channel 正規化；（3）在 `LeafCNN` 分類頭加入 `Dropout(0.5)`；（4）完全隔離驗證集（**1,442 張未增強原圖**）。實測模型在驗證集上達到 **96.12% 準確率（8 個類別各自皆 $\ge 94\%$）**；答辯現場可直接載入凍結的 `model.pt`（`model.eval()` + `torch.no_grad()`）對驗證集逐張評估重現成績。」

### Q4：「如何驗證 `signature.txt` 與資料集壓縮檔的完整性？」
**回答**：
「倉庫內不含任何資料集圖片，僅保留程式碼與根目錄的 `signature.txt`。答辯時只需對我們提交的 `.zip`（內含增強/轉換資料集與訓練模型）執行 `sha1sum directory.zip`，即可現場比對其 SHA-1 雜湊值與 `signature.txt` 中的紀錄完全一致。」

---

<br/>
<br/>
<br/>

<p align="right">
  <a href="#leaffliction-專案導讀">
    <img src="https://img.shields.io/badge/-TOP-sienna?style=for-the-badge" />
  </a>
</p>

# Leaffliction Walkthrough

This document provides a comprehensive technical walkthrough of the **Leaffliction** computer vision leaf-disease classification project: official specifications and compliance audit, dataset analysis and augmentation mathematics, PlantCV image transformation pipeline, `LeafCNN` deep learning architecture, end-to-end system design, pre-defense fix roadmap, and peer-evaluation Q&A.

## 📖 Table of Contents
- [I. Language Choice & Project Architecture](#i-language-choice--project-architecture)
- [II. Subject Rules, Restrictions & Compliance Audit](#ii-subject-rules-restrictions--compliance-audit)
  - [1. Mandatory Modules & Acceptance Criteria](#1-mandatory-modules--acceptance-criteria)
  - [2. Forbidden Actions & Zero-Score Traps](#2-forbidden-actions--zero-score-traps)
  - [3. Current Progress vs. Subject Compliance Matrix](#3-current-progress-vs-subject-compliance-matrix)
- [III. Part 1 & Part 2: Dataset Analysis & Data Augmentation](#iii-part-1--part-2-dataset-analysis--data-augmentation)
  - [1. Dataset Distribution Analysis (`Distribution.py`)](#1-dataset-distribution-analysis-distributionpy)
  - [2. Geometric & Photometric Augmentation (`Augmentation.py`)](#2-geometric--photometric-augmentation-augmentationpy)
  - [3. Class Balancing Algorithm & Data Leakage Prevention](#3-class-balancing-algorithm--data-leakage-prevention)
- [IV. Part 3: PlantCV Image Transformations & Feature Extraction](#iv-part-3-plantcv-image-transformations--feature-extraction)
  - [1. Why CIE-LAB Instead of Raw RGB?](#1-why-cie-lab-instead-of-raw-rgb)
  - [2. Seven Transformation Pipelines & 9-Channel Color Histogram](#2-seven-transformation-pipelines--9-channel-color-histogram)
  - [3. Multi-Core Batch Processing & Edge-Case Guards](#3-multi-core-batch-processing--edge-case-guards)
- [V. Part 4: Deep Learning Classification & Inference](#v-part-4-deep-learning-classification--inference)
  - [1. `LeafCNN` Architecture & Tensor Dimensionality](#1-leafcnn-architecture--tensor-dimensionality)
  - [2. Training-Only Channel Normalization (`channel_stats`)](#2-training-only-channel-normalization-channel_stats)
  - [3. End-to-End Lifecycle: Train → Save → Predict](#3-end-to-end-lifecycle-train--save--predict)
  - [4. Verified Benchmarks & Optional Improvements](#4-verified-benchmarks--optional-improvements)
- [VI. System Pipeline & Modular Architecture](#vi-system-pipeline--modular-architecture)
- [VII. Turn-in Checklist & Pre-Push Final Checks](#vii-turn-in-checklist--pre-push-final-checks)
- [VIII. Peer Evaluation Defense Preparation (Q&A)](#viii-peer-evaluation-defense-preparation-qa)

<br/>

## I. Language Choice & Project Architecture

This project is implemented in **Python 3.12 + PyTorch + PlantCV + OpenCV + Pillow + Matplotlib**, managed via `uv` and `pyproject.toml`.

| Criteria | Python 3 + PyTorch + PlantCV | C++ / OpenCV + LibTorch | Verdict |
| :--- | :--- | :--- | :--- |
| **Plant Phenotyping** | ⭐⭐⭐ Subject explicitly recommends `plantCV` (pseudolandmarks, ROI filtering, object analysis) | ⭐ Must re-implement plant morphology algorithms from scratch | Python + PlantCV is the natural fit |
| **Deep Learning** | ⭐⭐⭐ PyTorch dynamic graphs with automatic CUDA / MPS / CPU dispatch | ⭐⭐ Heavy boilerplate and slower iteration cycles | Python accelerates model tuning and checkpointing |
| **Batch Throughput** | ⭐⭐⭐ `ProcessPoolExecutor` bypasses the GIL across CPU cores | ⭐⭐⭐ Native multithreaded C++ speed | C-backed OpenCV/NumPy + multiprocessing scales cleanly |
| **Norm Compliance** | ⭐⭐⭐ Verified with `flake8 scripts/` (0 errors) | ⭐⭐⭐ 42 Norminette | Clean PEP 8 passing `flake8` |

> **💡 Defense Answer**: "The Subject recommends Python and `plantCV` for leaf image processing. We isolated device selection, normalization transforms, and `LeafCNN` into a shared `model.py` module so training (`train.py`) and inference (`predict.py`) share identical preprocessing statistics (`mean`/`std`) and architecture. For directory-wide transformations, `ProcessPoolExecutor` parallelizes PlantCV workloads across all CPU cores."

### Project Structure

```
Leaffliction/
├── signature.txt                 # SHA-1 hash of the final learnings .zip archive (defense check)
├── README.md                     # Bilingual overview, uv/venv setup, and quick-start CLI guide
├── requirements.txt              # Pinned pip dependencies (torch, plantcv, opencv, pillow, tqdm, flake8)
├── pyproject.toml                # Python >=3.12 and dependency definitions
├── uv.lock                       # Exact uv lockfile
├── .python-version               # Pins Python 3.12
├── .gitignore                    # Ignores images/, *.zip, *.pt, augmented_directory/
├── docs/
│   ├── walkthrough.md            # Technical walkthrough & defense guide (ZH / EN)
│   ├── tutorial.md                  # Step-by-step build roadmap (ZH / EN)
│   ├── evaluation.md             # Peer-evaluation & defense checklist
│   └── en.subject.pdf            # Official subject specification (Version 1.00)
└── scripts/
    ├── Distribution.py           # Part 1: Per-plant bar charts and pie charts
    ├── Augmentation.py           # Part 2: 9 augmentations & multi-turn dataset balancing
    ├── Transformation.py         # Part 3: 7 PlantCV transforms, 9-channel histogram, parallel batch export
    ├── model.py                  # Part 4 shared module: DEVICE, BASE/Normalize transforms, LeafCNN
    ├── train.py                  # Part 4: Auto class discovery, split, balance, train/eval, .zip export
    ├── eval_train.py             # Part 4 verifier: batch validation accuracy, leakage check, confusion matrix
    └── predict.py                # Part 4: Loads model.pt and displays Original + Masked prediction
```

<br/>

## II. Subject Rules, Restrictions & Compliance Audit

### 1. Mandatory Modules & Acceptance Criteria
Per [`en.subject.pdf`](./en.subject.pdf) (Version 1.00), four mandatory parts are required:
a. **Part 1 — Dataset Analysis (`Distribution.[ext]`)**: Accepts a directory argument, scans subdirectories for images, and displays pie charts and bar charts **for each plant type**, labeling columns/slices with subdirectory names across all directories in the dataset.
b. **Part 2 — Data Augmentation (`Augmentation.[ext]`)**:
   - Single-image mode: Displays and saves **6 augmentation types** named `<original_stem>_<AugmentationType><ext>` (e.g. `image (1)_Flip.JPG`).
   - Balancing mode: Balances image counts across varieties and diseases and delivers the balanced dataset in `augmented_directory`.
c. **Part 3 — Image Transformation (`Transformation.[ext]`)**:
   - Single-image mode: Displays at least **6 image transformations** (example shows Original, Gaussian blur, Mask, ROI objects, Analyze object, Pseudolandmarks, Color histogram).
   - Directory mode: Supports `-src <dir> -dst <dst_dir>` plus transformation selection flags (e.g. `-mask`) and a `-h` usage guide.
d. **Part 4 — Classification (`train.[ext]` & `predict.[ext]`)**:
   - `train.[ext] <dir>`: Fetches images from subdirectories, augments/modifies them, learns disease characteristics, and saves **both the learned model and augmented/modified images in a `.zip` archive**.
   - `predict.[ext] <image>`: Loads the learned model, takes an image path, displays **the original image and the transformed image**, and prints/displays the predicted disease class.
   - **Validation Accuracy Threshold**: Dataset must be split into Training and Validation sets; **Validation accuracy must exceed 90% ($> 90\%$) on at least 100 validation images**.

### 2. Forbidden Actions & Zero-Score Traps
a. **Dataset in Git Repository (Score = 0)**:
   > *"It is of course FORBIDDEN to turn in your data set in your Git repository."*
   - Only programs and root-level `signature.txt` should be turned in.
b. **`signature.txt` SHA-1 Mismatch (Score = 0)**:
   > *"During the defense, the signature of the signature.txt file will be compared with the one of your data set. If the two of them are not identical, your grade will be 0."*
   - Root `signature.txt` must contain the SHA-1 hash of the `.zip` archive containing the dataset and trained model (`sha1sum directory.zip` on Linux / `shasum directory.zip` on macOS).
c. **Unexpected Crashes (Score = 0)**:
   - Invalid paths, empty directories, unsupported extensions, and permission errors must fail gracefully without unhandled exceptions.
d. **Python Norm (`flake8`)**:
   - Must pass `flake8` (`alias norminette_python=flake8`) with zero warnings/errors.
e. **No Validation Leakage / Suspicious Overfitting**:
   > *"Make sure you don't have any knowledge about the validation set or on overfitting prior to the assessment, so your results don't look suspicious."*

### 3. Current Progress vs. Subject Compliance Matrix

| Component | Subject Requirement | Status | Verified Results & Optional Polish |
| :--- | :--- | :---: | :--- |
| **Part 1 (`Distribution.py`)** | Pie + bar charts per plant type | ✅ Done | Separate figures per plant via `fruitdict` with `suptitle` and `tight_layout`; optional: `sorted()` order and nested-dir support. |
| **Part 2 (`Augmentation.py`)** | Named `Augmentation.py`, $\ge 6$ augmentations, `augmented_directory` | ✅ Done | 9 augmentations, defaults to `augmented_directory`, single `out = func(img)` call, multi-turn shuffled balancing (`n > 9` safe). |
| **Part 3 (`Transformation.py`)** | $\ge 6$ transforms + histogram; `-src/-dst` + `-h` | ✅ Done | 7 transforms + 9-channel histogram + parallel batch mode; `-disease` key and `RuntimeError` guards fixed (optional: `-h` wording & `max(n, 1)`). |
| **Part 4 (`train.py`)** | `./train.py <dir>` producing `.zip`; val acc $> 90\%$ ($\ge 100$ imgs) | ✅ Done | Verified **96.12% validation accuracy on 1,442 images (every class $\ge 94\%$)**; all-in-one CLI, `find_classes()`, per-epoch metrics, `make_zip()`. |
| **Part 4 (`predict.py`)** | `./predict.py <image>` showing Original + Transformed + class | ✅ Done | Single positional `<image>` (optional `-model`), displays Original + PlantCV Mask side-by-side with predicted class. |
| **Turn-in (`signature.txt` & Repo)** | Root `signature.txt`, clean repo, `flake8` clean | ✅ Done | `flake8 .` passes (0 errors), executable bits restored, `tqdm` locked in `uv.lock`, `RuntimeError` guards & single-image `-dst` fixed, and `docs/` organized. |

<br/>

## III. Part 1 & Part 2: Dataset Analysis & Data Augmentation

### 1. Dataset Distribution Analysis ([`scripts/Distribution.py`](../scripts/Distribution.py))
- **Current Implementation**:
  - Scans subdirectories using `Path.iterdir()` and filters valid images case-insensitively (`EXTS = {".jpg", ".jpeg", ".png"}`).
  - Groups class folders by plant prefix (`directory.name.partition('_')`) into `fruitdict[fruit][directory.name] = len(images)`.
  - Renders a dedicated `Bar + Pie` figure per plant type with `fig2.suptitle(f"{fruit} class distribution")`, rotated x-labels, `autopct="%1.1f%%"`, and `tight_layout()`.
- **Optional Polish**:
  - Wrap `p.iterdir()` with `sorted()` for deterministic bar ordering, or walk recursively if passing a two-level nested root folder.

![Raw dataset distribution before balancing](./img/distribution_raw.png)

### 2. Geometric & Photometric Augmentation ([`scripts/Augmentation.py`](../scripts/Augmentation.py))
Data augmentation expands limited photos into realistic real-world capture variations—balancing minority classes while forcing the CNN to learn **true disease symptoms** rather than memorizing leaf orientation or lighting.

The project implements **9 custom augmentations** (exceeding the required 6) using Pillow and NumPy, split into **7 geometric** and **2 photometric/quality** transforms:

| Category | Transform | Mechanism (How It Differs) | Real-World Scenario & Benefit |
| :---: | :--- | :--- | :--- |
| **Geometric** | **1. Flip** | Horizontal mirror (`ImageOps.mirror`). | Teaches left–right symmetry invariance. |
| **Geometric** | **2. Rotate** | Random rotation in $[-45^\circ, +45^\circ]$ with white fill, resized back. | Simulates tilted camera angles so orientation never confuses the model. |
| **Geometric** | **3. Crop** | Center crop ($70\% \sim 90\%$) upscaled back to original size. | Simulates zoom-in or clipped leaf edges, focusing attention on local lesions. |
| **Geometric** | **4. Shear** | Affine $2 \times 3$ warp pushing the rectangle into a parallelogram (parallel lines stay parallel). | Simulates slanted leaf placement. |
| **Geometric** | **5. Skew** | Perspective $3 \times 3$ warp (8-DOF) narrowing the top edge into a symmetric trapezoid. | Simulates upward/downward camera tilt with depth foreshortening. |
| **Geometric** | **6. Projective** | Perspective $3 \times 3$ warp perturbing all 4 corners independently inward. | Simulates arbitrary 3D off-axis viewpoints (more general than Skew). |
| **Geometric** | **7. Distortion** | Non-linear 2D sinusoidal pixel coordinate remapping. | Simulates curled, wrinkled, non-flat leaves or lens distortion. |
| **Photometric** | **8. Contrast** | Scales light/dark separation (`1.5 ~ 3.0×`). | Simulates harsh sunlight or different camera auto-exposure profiles. |
| **Quality** | **9. Blur** | Gaussian blur filter (radius `1 ~ 4`). | Simulates hand shake, misfocus, or low-resolution sensors. |

> 💡 **Quick Distinction for the 3 Similar Geometric Warps**:
> - **Shear**: Parallelogram (parallel lines remain parallel).
> - **Skew**: Symmetric trapezoid (depth tilt along one axis).
> - **Projective**: Arbitrary asymmetric 4-corner 3D projection.

The **perspective transform (`perspective_coeffs`)** solves the $8 \times 8$ linear system $M\mathbf{c} = \mathbf{b}$ defined by 4 corner correspondences $(x_i, y_i) \leftrightarrow (u_i, v_i)$:
$$u = \frac{c_0 x + c_1 y + c_2}{c_6 x + c_7 y + 1}, \quad v = \frac{c_3 x + c_4 y + c_5}{c_6 x + c_7 y + 1}$$

The **elastic distortion (`distortion`)** remaps pixel coordinates with periodic sinusoidal displacements:
$$x_{\text{src}} = \text{clip}\!\left(x + A_x \sin\!\left(\frac{2\pi y}{h/2}\right), 0, w-1\right), \quad y_{\text{src}} = \text{clip}\!\left(y + A_y \sin\!\left(\frac{2\pi x}{w/2}\right), 0, h-1\right)$$

> 💡 **Single-Image Output Behavior**: Running `./scripts/Augmentation.py <image>` computes `out = func(img)` once per transform, displaying the exact same variants saved into `<image_dir>/augmented_directory/` without polluting the original class directory.

![Nine custom data augmentations on a single leaf](./img/augmentation.jpg)

### 3. Class Balancing Algorithm & Data Leakage Prevention

![Balanced class distribution after augmentation](./img/distribution_balanced.png)
- **Why Augment Minority Classes Strictly Inside `train/`?**
  1. **Prevent Majority Class Bias**: Under severe class imbalance (e.g., 1,640 `Apple_healthy` vs. 275 `Apple_cedar_apple_rust`), majority classes dominate `CrossEntropyLoss` gradients, hurting minority-disease recall. Balancing gives every disease class equal learning weight per epoch.
  2. **Why Augment Instead of Duplicating Raw Images?**: Copying identical images encourages memorization of specific backgrounds (overfitting); geometric and photometric augmentations create semantically equivalent yet visually varied samples that improve generalization.
  3. **Why `train/` Only?**: Keeping `validation/` untouched ensures 100% unseen real originals with zero data leakage.
- **Multi-Turn Even Balancing (`balance_class`)**:
  Given majority class count $T$ and current class count $N$, `ratio, extra = divmod(T - N, N)` allocates $n_i = \text{ratio} + \mathbb{1}[i < \text{extra}]$ augmentations per original image. Using `turn, j = divmod(k, len(names))` with a fresh `random.shuffle(names)` each turn and indexed suffixes (`_Flip1`, `_Crop2`) from turn 1 onward guarantees even variety and handles extreme imbalance ($n_i > 9$) without collisions or `ValueError`.
  - *Practical selection note*: `Flip`, `Rotate`, `Crop`, and `Contrast` preserve lesion coloration cleanly; `Blur` and warps (`Skew`/`Projective`/`Distortion`) should stay moderate to avoid erasing fine lesions or introducing large white borders; strong hue shifts should be avoided since color is a primary disease cue.
- **Split BEFORE Augment (Zero Data Leakage)**:
  [`scripts/train.py`](../scripts/train.py) enforces the correct pipeline order:
  1. `split_dataset()` performs a stratified 80/20 split into `train/` and `validation/` (`seed=40`).
  2. `ag.balance_dataset()` runs **exclusively on `train/`**, leaving `validation/` completely untouched.
  - Augmenting prior to splitting leaks near-duplicate variants of the same leaf into both splits, artificially inflating validation accuracy.

<br/>

## IV. Part 3: PlantCV Image Transformations & Feature Extraction

### 1. Why CIE-LAB Instead of Raw RGB?
In raw RGB, lighting/shadows are entangled with color channels, making thresholding brittle. [`scripts/Transformation.py`](../scripts/Transformation.py) leverages **CIE-LAB**, which separates lightness (`L`) from chromaticity (`a`: green–red, `b`: blue–yellow):

- **LAB `b` channel for leaf segmentation (`masker`)**:
  - Leaves contain chlorophyll/carotenoids with strong yellow-axis response, cleanly separating from neutral gray backgrounds.
  - Pipeline: `rgb2gray_lab(img, "b")` → `pcv.threshold.otsu` → `pcv.fill(..., 200)` (noise removal) → `pcv.fill_holes` → `pcv.roi.filter(..., "largest")`.

![PlantCV Masking Pipeline](./img/mask_steps.png)

- **LAB `a` channel for lesion detection (`draw_disease`)**:
  - Healthy green tissue has low `a` values; brown/red necrotic spots have high `a` values.
  - Pipeline: Binary threshold on `a` (`125`), erode the leaf mask (`pcv.erode(leaf, 9, 1)`) to strip edge shadows, intersect and denoise, then overlay red contours and the infected area percentage (`ratio %`).

### 2. Seven Transformation Pipelines & 9-Channel Color Histogram
Single-image mode (`./Transformation.py <image>`) displays **Original + 7 transforms (2×4 grid)** alongside a **9-channel color histogram**:

| # | Transform | CLI Flag | Mechanism & Purpose |
| :---: | :--- | :---: | :--- |
| 1 | `Gaussian_blur` | `-blur` | Otsu threshold on LAB `b` channel followed by $5 \times 5$ Gaussian blur |
| 2 | `Mask` | `-mask` | Applies cleaned leaf mask onto a pure white background (`pcv.apply_mask`) |
| 3 | `Roi_objects` | `-roi` | Filters largest ROI object, highlights leaf in green with blue bounding box |
| 4 | `Analyze_object` | `-analyze` | `pcv.analyze.size(img, leaf)` overlays convex hull, axes, centroid, and morphology |
| 5 | `Pseudolandmarks` | `-landmarks` | `pcv.homology.x_axis_pseudolandmarks` plots top (blue), bottom (magenta), center (orange) points |
| 6 | `Disease` | `-disease` | Extracts brown/red lesions on LAB `a` channel and annotates affected area % |
| 7 | `Edges` | `-edges` | Canny edge detection (`pcv.canny_edge_detect`) on the white-masked leaf |
| 8 | `Color histogram` | *(auto on single image)* | Masked leaf pixel intensity distribution (%) across BGR (3) + HSV (3) + LAB (3) channels |

![PlantCV 7-transform feature extraction grid](./img/transformation.jpg)

![9-channel leaf color histogram](./img/color_histogram.png)

### 3. Multi-Core Batch Processing & Edge-Case Guards
- **Strengths**:
  - Directory mode (`-src <dir> -dst <dir>`) parallelizes PlantCV workloads via `ProcessPoolExecutor` (`chunksize=64`) while preserving class subdirectory structure.
  - Aligned `-disease` to `"Disease"`, removed dead `WorkflowInputs`, passed `str(source)` to `pcv.readimage()`, and caught `RuntimeError` so corrupt files fail gracefully.
- **Optional Polish**:
  1. Update the `-h` `arg_parser()` description to remove the leftover augmentation phrasing.
  2. Guard `n = np.count_nonzero(leaf)` with `max(n, 1)` in `color_histogram()` against empty masks.

<br/>

## V. Part 4: Deep Learning Classification & Inference

### 1. `LeafCNN` Architecture & Tensor Dimensionality ([`scripts/model.py`](../scripts/model.py))
`LeafCNN` is a custom 4-block convolutional neural network operating on $128 \times 128 \times 3$ RGB tensors:

| Layer | Output Shape `(C, H, W)` | Role |
| :--- | :---: | :--- |
| **Input** | `(3, 128, 128)` | `Resize(128, 128) → ToTensor → Normalize(mean, std)` |
| **Block 1**: `Conv(3→32, k=3, p=1) + ReLU + Pool(2)` | `(32, 64, 64)` | Low-level color and edge filters |
| **Block 2**: `Conv(32→64, k=3, p=1) + ReLU + Pool(2)` | `(64, 32, 32)` | Local texture and spot patterns |
| **Block 3**: `Conv(64→128, k=3, p=1) + ReLU + Pool(2)` | `(128, 16, 16)` | Mid-level venation and lesion clusters |
| **Block 4**: `Conv(128→128, k=3, p=1) + ReLU + Pool(2)` | `(128, 8, 8)` | High-level semantic representations |
| **Flatten + Dropout(0.5)** | `(8192,)` | Regularization against overfitting |
| **FC1**: `Linear(8192 → 256) + ReLU` | `(256,)` | Dense feature combination |
| **FC2**: `Linear(256 → num_classes)` | `(num_classes,)` | Class logits optimized with `CrossEntropyLoss` |

### 2. Training-Only Channel Normalization (`channel_stats`)
[`scripts/train.py`](../scripts/train.py) computes exact per-channel mean $\mu_c$ and standard deviation $\sigma_c$ strictly over `train/`:
$$\mu_c = \frac{1}{N}\sum_{i=1}^{N} x_{i,c}, \qquad \sigma_c = \sqrt{\frac{1}{N}\sum_{i=1}^{N} x_{i,c}^2 - \mu_c^2}$$
These statistics are saved inside `model.pt` alongside `state_dict` and `classes`, guaranteeing identical preprocessing during validation and inference with zero validation leakage.

### 3. End-to-End Lifecycle: Train → Save → Predict

#### (1) Training ([`scripts/train.py`](../scripts/train.py))
Strictly follows the **No Data Leakage** order:
1. **Stratified Split (`split_dataset`)**: Randomly splits each class into `80% train` and `20% validation` (untouched).
2. **Train-Only Balancing (`ag.balance_dataset`)**: Augments only minority classes inside `train/`.
3. **Normalization Stats (`channel_stats`)**: Computes RGB `mean` and `std` strictly over `train/`.
4. **Optimization Loop (`train`)**: Iterates over mini-batches (`batch_size=64`) running the core 5-step PyTorch cycle: `model(data)` (forward pass) → `loss_func(...)` (`CrossEntropyLoss`) → `optimizer.zero_grad()` → `loss.backward()` (backprop) → `optimizer.step()` (`Adam`).

#### (2) Saving & Bundling ([`scripts/train.py`](../scripts/train.py#L136-L174))
Saves a self-contained `model.pt` via `torch.save(...)` bundling `state_dict`, `classes`, and `mean`/`std`, then zips `model.pt` together with `train/`, `validation/`, and `exemple/` into `<dir>_learnings.zip` via `make_zip()`.

#### (3) Prediction ([`scripts/predict.py`](../scripts/predict.py))
1. **`load_model()`**: Loads `model.pt` (default `images_learnings/model.pt`, overridable via `-model`), instantiates `LeafCNN(len(classes))`, loads `state_dict`, switches to `model.eval()`, and rebuilds `make_transform(mean, std)`.
2. **`predict()` + `show_all()`**: Converts input to RGB, transforms to `[1, 3, 128, 128]`, runs `model(x)` under `torch.no_grad()`, prints `classes[scores.argmax(1).item()]`, and renders **Original** alongside **Transformed** (`Transformation.transform(args.image, ["Mask"])`).

### 4. Verified Benchmarks & Optional Improvements
- **Verified Results**:
  - On the full 8-class leaf dataset (balanced to 1,312 training images per class), the trained model achieves **96.12% validation accuracy across 1,442 unseen originals (every class $\ge 94\%$)**—well above the Subject's $> 90\%$ ($\ge 100$ images) threshold.
  - All-in-one Subject CLIs (`./scripts/train.py <dir>` with `find_classes()` + per-epoch metrics + `make_zip()`, and `./scripts/predict.py <image>`) are implemented and verified.

![eval_train.py batch validation and leakage report](./img/eval_result.png)
- **Optional Future Polish (without altering the signed `.zip`)**:
  1. **Tiny-Dataset Split Guard**: In `split_dataset()`, use `max(1, int(len(files) * val_ratio))` (for `len(files) >= 2`) so classes with `< 5` images during a mini-dataset defense test still appear in `validation/`.
  2. **Safe Checkpoint Loading**: `predict.py` already catches `RuntimeError` and `KeyError`; optionally pass `weights_only=True` to `torch.load()` to silence PyTorch's pickle warning.
  3. **Epoch Count & Reproducible Seeding (Per-Class Stability)**: `train.py`'s `main()` currently runs `5` epochs for fast turnaround (while `train()` defaults to `10`) and omits `torch.manual_seed()`, so fresh runs typically reach `95%–96%` overall with occasional per-class variance (e.g., the unaugmented majority class `Apple_healthy` dipping slightly below 90%). To stabilize **every individual class** at `93%+` and ensure deterministic runs, bump `train(dst, 5)` to `8–10` epochs and set `torch.manual_seed(24)` before training *(note: retraining changes `model.pt`/`.zip`, so regenerate `signature.txt` afterward)*.
  4. **Model Scaling**: For harder in-the-wild backgrounds, add `nn.BatchNorm2d`, `AdaptiveAvgPool2d`, best-val checkpointing, or fine-tune a pretrained `ResNet18` / `MobileNetV3-Small`.

<br/>

## VI. System Pipeline & Modular Architecture

```
                    ┌──────────────────────────────┐
                    │   Raw Dataset (./Apple ...)  │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │  Part 1: Distribution.py     │
                    │  (Class stats, Pie + Bar)    │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │  Stratified Split (80 / 20)  │◄─── Anti-Leakage Boundary
                    └──────┬───────────────┬───────┘
                           │ Train (80%)   │ Validation (20%, >=100 imgs, untouched)
                           ▼               │
             ┌─────────────────────────┐   │
             │ Part 2: Augmentation.py │   │
             │ (9 transforms to max N) │   │
             └─────────────┬───────────┘   │
                           │               │
             ┌─────────────▼───────────┐   │
             │ Part 3: Transformation  │   │
             │ (PlantCV LAB mask/feat) │   │
             └─────────────┬───────────┘   │
                           │               ▼
             ┌─────────────▼───────────────────────┐
             │  Part 4: train.py + model.py        │
             │  (channel_stats → LeafCNN → val>90%)│
             └──────┬──────────────────────┬───────┘
                    │                      │
          ┌─────────▼──────────┐ ┌─────────▼──────────┐
          │ model.pt + imgs.zip│ │ Part 4: predict.py │
          │ → sha1sum into     │ │ (Original + Mask + │
          │   signature.txt    │ │  Predicted Class)  │
          └────────────────────┘ └────────────────────┘
```

### Module Summary
1. **[`scripts/Distribution.py`](../scripts/Distribution.py)**: Scans class directories, groups by plant prefix, and renders per-plant bar and pie charts.
2. **[`scripts/Augmentation.py`](../scripts/Augmentation.py)**: Implements 9 custom geometric/photometric augmentations, single-image preview/export, and multi-turn `balance_dataset()`.
3. **[`scripts/Transformation.py`](../scripts/Transformation.py)**: Implements the PlantCV LAB segmentation, ROI, morphology, pseudolandmarks, lesion ratio, Canny edge, and 9-channel color histogram pipeline with multiprocessing batch export.
4. **[`scripts/model.py`](../scripts/model.py)**: Shared `DEVICE` selection, `BASE`/`make_transform()` preprocessing, and `LeafCNN` network definition.
5. **[`scripts/train.py`](../scripts/train.py)**: Coordinates arbitrary-depth class discovery (`find_classes`), stratified splitting, train-only balancing, channel normalization statistics, per-epoch training/evaluation, `model.pt` serialization, and `.zip` archiving.
6. **[`scripts/predict.py`](../scripts/predict.py)**: Loads `model.pt`, predicts the disease of a single leaf image, and displays Original + PlantCV Mask side by side.

<br/>

## VII. Turn-in Checklist & Pre-Push Final Checks

### Completed ✅
- [x] **`signature.txt` Created**: Root `signature.txt` generated for `images_learnings.zip`; datasets and `.zip` files remain ignored in `.gitignore`.
- [x] **`flake8 scripts/` Clean**: All 6 PEP 8 violations resolved (0 errors).
- [x] **Runtime Bugs Fixed**: Aligned `-disease` key and added `RuntimeError` handling in `Transformation.py`, wrapped `Path(args.trans)` in `train.py`, fixed single-call `out = func(img)` and multi-turn `n > 9` balancing in `Augmentation.py`.
- [x] **Full Subject Alignment**: Renamed to `Augmentation.py` (default `augmented_directory`), per-plant figures in `Distribution.py`, one-command `./train.py <dir>` with `.zip` export, and `./predict.py <image>` showing Original + Transformed mask.
- [x] **$> 90\%$ Validation Proven**: Achieved **96.12% accuracy on 1,442 unseen validation images (every class $\ge 94\%$)**.
- [x] **Repo Cleaned & Dependencies Exported**: Removed `MEMO_*.md`, `tutorial.md`, `CLAUDE.md`, `scripts/test.py`, and `src/`; populated `requirements.txt` and `README.md`.

### Post-Submission Hardening ✅
- [x] **Executable Bits & Repo Cleanup**: All CLI scripts are `755` executable and obsolete review notes are removed.
- [x] **`tqdm` Dependency Locked**: Added `tqdm` to `pyproject.toml`, `uv.lock`, and pinned it in `requirements.txt` so `uv sync` works out of the box.
- [x] **`RuntimeError` Crash Guards**: Added PlantCV `RuntimeError` (and checkpoint `KeyError`) handling in `predict.py` and `train.py`.
- [x] **Clean Single-Image Augmentation Output**: Single-image `Augmentation.py` now writes to `-dst` (default `./augmented_directory/`) instead of nesting inside the source class folder.

<br/>

## VIII. Peer Evaluation Defense Preparation (Q&A)

### Q1: "Why split into Train/Validation BEFORE running Data Augmentation?"
**Answer**:
"Augmenting before splitting causes **Data Leakage**: flipped or rotated variants of the exact same leaf end up in both training and validation sets, inflating validation accuracy artificially. In `train.py`, `split_dataset()` isolates the 20% `validation/` set first, `balance_dataset()` augments only `train/`, and `channel_stats()` computes normalization `mean`/`std` strictly from `train/`."

### Q2: "Why use CIE-LAB `b` channel for masking and `a` channel for disease detection instead of RGB?"
**Answer**:
"RGB couples illumination with color, making shadows break simple thresholds. CIE-LAB isolates lightness (`L`) from green–red (`a`) and blue–yellow (`b`). Leaves separate cleanly from neutral backgrounds on the `b` channel (Otsu + `fill` + `fill_holes`), whereas brown/red lesions stand out sharply against healthy green tissue on the `a` channel once the mask is eroded to remove edge shadows."

### Q3: "How do you prevent overfitting and prove $> 90\%$ accuracy on $\ge 100$ validation images?"
**Answer**:
"We combine 9-way training-only augmentation (balancing every class to 1,312 images), train-only channel normalization, `Dropout(0.5)` in `LeafCNN`, and a strictly held-out validation set (**1,442 untouched originals**). The delivered checkpoint reaches **96.12% validation accuracy with every class $\ge 94\%$**, reproducible live during defense in `model.eval()` / `torch.no_grad()` mode."

### Q4: "How do we verify `signature.txt` during peer evaluation?"
**Answer**:
"No dataset files are committed to Git—only code and root `signature.txt`. During defense, running `sha1sum directory.zip` (Linux) or `shasum directory.zip` (macOS) on our `.zip` archive reproduces the exact SHA-1 hash stored in `signature.txt`."

<p align="right">
  <a href="#leaffliction-專案導讀">
    <img src="https://img.shields.io/badge/-TOP-sienna?style=for-the-badge" />
  </a>
</p>
