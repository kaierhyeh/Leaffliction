<p align="right">
  <a href="#leaffliction-walkthrough">
    <img src="https://img.shields.io/badge/English-sienna?style=for-the-badge" />
  </a>
</p>

# Leaffliction 專案導讀

本文件為 **Leaffliction** 電腦視覺葉片病害分類專案之完整架構導讀：包含專案規範與禁止事項、現有實作進度健檢、資料分析與資料增強數學原理、PlantCV 影像特徵提取管線、`LeafCNN` 深度學習模型架構、系統管線設計、答辯前修復路線圖以及同儕評分答辯（Peer Evaluation Q&A）。

## 📖 目錄
- [I. 語言選擇與架構評估](#i-語言選擇與架構評估)
- [II. 專案規範、禁止事項與現況健檢](#ii-專案規範禁止事項與現況健檢)
  - [1. 四大強制模組與驗收標準](#1-四大強制模組與驗收標準)
  - [2. 禁止事項與扣分紅線](#2-禁止事項與扣分紅線)
  - [3. 現有專案進度與規範落差總覽](#3-現有專案進度與規範落差總覽)
- [III. Part 1 & Part 2：資料集分析與資料增強](#iii-part-1--part-2資料集分析與資料增強)
  - [1. 資料集分布分析 (`Distribution.py`)](#1-資料集分布分析-distributionpy)
  - [2. 幾何與光度資料增強 (`Augment.py` → 建議改名 `Augmentation.py`)](#2-幾何與光度資料增強-augmentpy--建議改名-augmentationpy)
  - [3. 類別平衡演算法與資料洩漏防護 (Data Leakage)](#3-類別平衡演算法與資料洩漏防護-data-leakage)
- [IV. Part 3：PlantCV 影像轉換與特徵提取](#iv-part-3plantcv-影像轉換與特徵提取)
  - [1. 為什麼使用 CIE-LAB 色彩空間而非純 RGB？](#1-為什麼使用-cie-lab-色彩空間而非純-rgb)
  - [2. 7 種影像轉換管線與 9 通道色彩直方圖](#2-7-種影像轉換管線與-9-通道色彩直方圖)
  - [3. 多核心平行批次處理與現存 CLI 缺陷](#3-多核心平行批次處理與現存-cli-缺陷)
- [V. Part 4：深度學習分類模型與訓練推論](#v-part-4深度學習分類模型與訓練推論)
  - [1. `LeafCNN` 網路架構與特徵維度推導](#1-leafcnn-網路架構與特徵維度推導)
  - [2. 訓練集統計量正規化 (`channel_stats`)](#2-訓練集統計量正規化-channel_stats)
  - [3. 訓練與推論腳本現況與架構優化建議](#3-訓練與推論腳本現況與架構優化建議)
- [VI. 系統管線與模組架構](#vi-系統管線與模組架構)
- [VII. 繳交清單與答辯前修復路線圖](#vii-繳交清單與答辯前修復路線圖)
- [VIII. 答辯防守與評分應對 (Peer Evaluation Q&A)](#viii-答辯防守與評分應對-peer-evaluation-qa)

<br/>

## I. 語言選擇與架構評估

本專案採用 **Python 3.12 + PyTorch + PlantCV + OpenCV + Pillow + Matplotlib** 實現，並以 `uv` / `pyproject.toml` 管理依賴套件。

| 評估維度 | Python 3 + PyTorch + PlantCV | C++ / OpenCV + LibTorch | 綜合評估 |
| :--- | :--- | :--- | :--- |
| **植物影像處理** | ⭐⭐⭐ Subject 官方推薦 PlantCV，原生提供擬地標、ROI 過濾與病斑分析 | ⭐ 需從零實作植物表型特徵提取演算法 | Python + PlantCV 具備絕對生態優勢 |
| **深度學習訓練** | ⭐⭐⭐ PyTorch 動態計算圖、自動支援 CUDA / MPS / CPU | ⭐⭐ 編譯與除錯週期長、資料載入樣板多 | Python 在模型迭代、正規化與推論部署最快 |
| **批次轉換效能** | ⭐⭐⭐ 透過 `ProcessPoolExecutor` 跨核心平行處理，避開 GIL 瓶頸 | ⭐⭐⭐ 原生多執行緒 C++ 速度 | OpenCV/NumPy 底層為 C/C++，結合多進程效能優異 |
| **代碼規範** | ⭐⭐⭐ 透過 `flake8` (`norminette_python`) 遵循 PEP 8 | ⭐⭐⭐ 42 Norminette | 需在繳交前清除現存 6 項 flake8 警告 |

> **💡 Defense 對答**：「Subject 明確建議使用 Python 並推薦 `plantCV` 處理葉片影像管線。本專案將模型定義與前處理抽離至共享模組 `model.py`，確保訓練（`train.py`）與推論（`predict.py`）使用完全一致的輸入正規化統計量（`mean`/`std`）與網路結構；在批次轉換大量影像時，使用 `ProcessPoolExecutor` 進行多核心平行運算，兼顧開發效率與執行效能。」

### 專案模組目錄（現況與繳交對照）

```
leaf-gau/
├── pyproject.toml                # Python >=3.12 與核心依賴定義（torch, plantcv, opencv, pillow, flake8）
├── uv.lock                       # uv 鎖定檔
├── requirements.txt              # ⚠️ 目前為空檔（0 bytes），建議同步匯出依賴供評審環境安裝
├── .gitignore                    # 已忽略 images/, *.zip, *.pt, augmented_directory/ 等資料集產物
├── docs/
│   ├── en.subject.pdf            # 官方題目規範手冊（Version 1.00）
│   ├── img/mask_steps.png        # PlantCV LAB-b 通道去背遮罩步驟視覺化
│   └── walkthrough.md            # 本技術導讀與答辯手冊
├── scripts/                      # ⚠️ 建議評估是否將最終繳交腳本置於根目錄或確保路徑與 Subject 範例一致
│   ├── Distribution.py           # Part 1：資料集類別統計、長條圖與圓餅圖繪製
│   ├── Augment.py                # Part 2：9 種影像增強與資料集平衡（⚠️ 題目要求檔名為 Augmentation.py）
│   ├── Transformation.py         # Part 3：PlantCV 7 種特徵轉換、9 通道直方圖與平行批次輸出
│   ├── model.py                  # Part 4 共享模組：DEVICE 偵測、BASE/Normalize 轉換、LeafCNN 網路
│   ├── train.py                  # Part 4：資料切分、訓練集平衡、模型訓練與權重存檔
│   ├── predict.py                # Part 4：載入 model.pt 進行單張推論與結果視覺化
│   └── test.py                   # 開發期暫存測試腳本（繳交前應清理）
└── MEMO_*.md / GUIDE.md          # ⚠️ 個人學習筆記（繳交前應移除或加入 .gitignore，避免違反純淨倉庫規範）
```

<br/>

## II. 專案規範、禁止事項與現況健檢

### 1. 四大強制模組與驗收標準
依據 [`en.subject.pdf`](./en.subject.pdf)（Version 1.00），本專案分為四個強制階段：
a. **Part 1 — 資料集分析（`Distribution.[ext]`）**：接收目錄路徑，讀取其子目錄影像，依**每個植物種類（plant type）**輸出圓餅圖（Pie Chart）與長條圖（Bar Chart），並以子目錄名稱作為圖表標籤；必須相容資料集中所有目錄。
b. **Part 2 — 資料增強（`Augmentation.[ext]`）**：
   - 單圖模式：顯示並儲存 **6 種**資料增強結果，檔名格式為 `<原檔名>_<增強類型>.<副檔名>`（如 `image (1)_Flip.JPG`）。
   - 資料集平衡模式：平衡各品種與病害的影像數量，並輸出至 `augmented_directory` 供評分使用。
c. **Part 3 — 影像轉換（`Transformation.[ext]`）**：
   - 單圖模式：直接輸入圖片路徑時，顯示至少 **6 種**影像特徵轉換（範例含 Original, Gaussian blur, Mask, ROI objects, Analyze object, Pseudolandmarks, Color histogram）。
   - 目錄批次模式：支援 `-src <目錄> -dst <目標目錄>` 及轉換選項旗標（如 `-mask`），並提供 `-h` 使用說明。
d. **Part 4 — 影像分類（`train.[ext]` & `predict.[ext]`）**：
   - `train.[ext] <目錄>`：讀取子目錄影像、進行增強/轉換與訓練，並將**訓練結果（模型）與增強/修改後的影像**打包成 `.zip` 檔案。
   - `predict.[ext] <圖片>`：讀取已學習模型與單張圖片，同時顯示**原始圖片與轉換後圖片**，並輸出預測病害類別。
   - **驗證準確率門檻**：必須將資料集劃分為 Training 與 Validation 兩部分；**Validation 集準確率須大於 90%（$> 90\%$），且驗證集至少包含 100 張影像**。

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

| 項目 | 規範要求 | 目前狀態 | 落差與待修復細節 |
| :--- | :--- | :---: | :--- |
| **Part 1 (`Distribution.py`)** | 依植物種類分別繪製圓餅圖與長條圖 | 🟡 部分完成 | 已解析 `fruitdict`，但繪圖只合併畫了全資料集 1 組圖，未按植物種類分圖；缺少圖表標題。 |
| **Part 2 (`Augment.py`)** | 檔名 `Augmentation.py`、6 種增強、輸出 `augmented_directory` | 🟡 部分完成 | 檔名為 `Augment.py`；預設 `-dst` 為 `augmented_dataset_directory`；`augment_image()` 對同一增強呼叫 3 次導致存檔與顯示不一致。 |
| **Part 3 (`Transformation.py`)** | 單圖顯示 $\ge 6$ 種轉換 + 直方圖；批次 `-src/-dst` + `-h` | 🟡 接近完成 | 7 種轉換與 9 通道直方圖皆已實作且支援多核心平行；但 `-disease` 旗標對應 `"Draw_disease"` 與 `steps["Disease"]` 不符會觸發 `KeyError`。 |
| **Part 4 (`train.py`)** | `./train.py ./Apple/` 訓練並輸出含模型與影像的 `.zip` | 🟡 核心完成 | 已實作 `LeafCNN`、防洩漏切分與正規化；但 CLI 需用多旗標手動分步執行、尚未打包 `.zip`、預設僅 5 epochs、`create_masked_dataset` 傳入 `str` 會崩潰。 |
| **Part 4 (`predict.py`)** | `./predict.py <image>` 顯示「原圖 + 轉換圖」與預測類別 | 🟡 核心完成 | 目前強制 2 參數 `<model.pt> <image>`，且畫面顯示的是 `exemple/` 範例圖與原圖，而非原圖與轉換圖。 |
| **Turn-in (`signature.txt` & Repo)** | 根目錄 `signature.txt`、無多餘雜檔、`flake8` 0 錯誤 | 🔴 尚未完成 | 尚無 `signature.txt`、`flake8` 有 6 處違規（`predict.py` 5 處、`train.py` 1 處）、根目錄有 `MEMO_*.md`/`GUIDE.md`。 |

<br/>

## III. Part 1 & Part 2：資料集分析與資料增強

### 1. 資料集分布分析 ([`scripts/Distribution.py`](../scripts/Distribution.py))
- **現有實作**：
  - 使用 `pathlib.Path.iterdir()` 掃描目標目錄下的子目錄，以副檔名集合 `EXTS = {".jpg", ".jpeg", ".png"}`（不分大小寫）過濾圖片。
  - 利用 `directory.name.partition('_')` 拆出植物名稱（如 `Apple`、`Grape`）與病害名稱，存入 `fruitdict[fruit][disease]`，並將各目錄數量存入 `countImagesByDirectory`。
  - 使用 `matplotlib.pyplot.subplots(1, 2)` 並排繪製長條圖（含旋轉標籤防重疊）與圓餅圖（含 `autopct="%1.1f%%"` 百分比標註）。
- **建議改進（What I would have done）**：
  - **依植物種類獨立繪圖**：目前 `fruitdict` 建立後未使用。當輸入頂層資料集目錄（同時包含 `Apple_*` 與 `Grape_*`）時，應遍歷 `fruitdict.items()`，為每種植物各繪製一組 `Pie + Bar` 圖表並加上標題（例如 `f"{fruit} class distribution"`）；若輸入單一植物目錄（如 `./Apple`），則自然輸出該植物圖表。
  - **健壯性強化**：使用 `sorted()` 固定子目錄排序以維持顏色與標籤一致，並支援遞迴尋找含圖片的葉節點目錄（相容 `./images` 與 `./images/Apple` 兩種層級）。

### 2. 幾何與光度資料增強 ([`scripts/Augment.py`](../scripts/Augment.py))
專案實作了 **9 種**影像增強演算法（超越規範最低 6 種要求），且皆以 Pillow + NumPy 自行推導幾何轉換，而非黑盒呼叫框架：

| 增強類型 | 實作方式與數學原理 | 預設/隨機參數範圍 |
| :--- | :--- | :--- |
| **Flip** | 水平鏡像翻轉（`ImageOps.mirror`） | 確定性翻轉 |
| **Rotate** | 雙三次插值旋轉（`expand=True` 白底補邊）後縮放回原尺寸 | $\theta \in [-45^\circ, +45^\circ]$ |
| **Skew** | 透視梯形變換：上邊界向內收縮 $d = w \cdot \text{factor}$，解 8 自由度線性方程組 | $\text{factor} \in [0.1, 0.3]$ |
| **Shear** | 仿射錯切矩陣 $(1, s, -s \cdot h/2, 0, 1, 0)$，以影像垂直中心為基準傾斜 | $s \in [-0.3, 0.3]$ |
| **Crop** | 中心裁切後雙三次放大回原尺寸（模擬鏡頭縮放） | $\text{ratio} \in [0.7, 0.9]$ |
| **Distortion** | 二維正弦波像素重映射（Sinusoidal Elastic Remap） | $\text{amp} \in [0.02, 0.06]$ |
| **Contrast** | 對比度強化（`ImageEnhance.Contrast`） | $\text{factor} \in [1.5, 3.0]$ |
| **Blur** | 高斯模糊濾波（`ImageFilter.GaussianBlur`） | $\text{radius} \in [1, 4]$ |
| **Projective** | 四角點隨機向內擾動之任意透視投影變換 | $\text{factor} \in [0.1, 0.3]$ |

其中，**透視變換矩陣係數（`perspective_coeffs`）**透過求解 4 組對應點 $(x_i, y_i) \leftrightarrow (u_i, v_i)$ 構成的 $8 \times 8$ 線性方程組 $M\mathbf{c} = \mathbf{b}$ 獲得：
$$u = \frac{c_0 x + c_1 y + c_2}{c_6 x + c_7 y + 1}, \quad v = \frac{c_3 x + c_4 y + c_5}{c_6 x + c_7 y + 1}$$

而 **彈性畸變（`distortion`）**則對每個像素座標 $(x, y)$ 施加週期性正弦位移場：
$$x_{\text{src}} = \text{clip}\!\left(x + A_x \sin\!\left(\frac{2\pi y}{h/2}\right), 0, w-1\right), \quad y_{\text{src}} = \text{clip}\!\left(y + A_y \sin\!\left(\frac{2\pi x}{w/2}\right), 0, h-1\right)$$

> ⚠️ **現有實作 Bug 提醒**：
> 1. 在 `augment_image()`（第 184–186 行）中，對同一個增強鍵值連續呼叫了三次 `func(img)`（存原目錄一次、存 `augmented_directory` 一次、放入 `res` 顯示一次）。因 `func` 內含 `random.uniform(...)`，會導致**存檔與視窗顯示其實是三張不同的隨機圖**！應改為 `aug = func(img)` 計算一次後重複使用。
> 2. 檔名建議依 Subject 改為 `Augmentation.py`，並將預設 `-dst` 從 `"augmented_dataset_directory"` 改為 `"augmented_directory"`。

### 3. 類別平衡演算法與資料洩漏防護 (Data Leakage)
- **均勻補齊演算法 (`balance_class`)**：
  令最大類別張數為 $T$，當前類別原有 $N$ 張，需新增 $T - N$ 張。透過 `ratio, extra = divmod(T - N, N)` 計算每張原圖需生成的增強張數 $n_i = \text{ratio} + \mathbb{1}[i < \text{extra}]$，再以 `random.sample(augmentations, n_i)` 不重複抽取增強方式，確保每個原圖貢獻均勻、不會過度重複單一原圖。
  - *潛在邊界保護*：若某極端少數類別需要 $n_i > 9$（超過增強種類數），`random.sample` 會拋出 `ValueError`；建議改為超過種類數時允許重複抽樣並加上序號後綴（如 `_Rotate_2`）。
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

### 3. 多核心平行批次處理與現存 CLI 缺陷
- **效能亮點**：批次模式（`-src <dir> -dst <dir>`）透過 `concurrent.futures.ProcessPoolExecutor` 搭配 `chunksize=64` 平行處理所有影像，並完整保留來源目錄的類別子資料夾結構（`dst / image.relative_to(src)`）。
- **待修復缺陷**：
  1. **Flag 鍵名不一致（會導致 Crash）**：`TRANSFORMATIONS["disease"]` 定義為 `"Draw_disease"`，但 `transform()` 內的 `steps` 鍵名為 `"Disease"`，執行 `-disease` 時會觸發 `KeyError`！需統一為 `"Disease"`。
  2. **單圖模式無法套用篩選旗標**：`main()` 呼叫 `transform(args.image)` 時未傳入 `chosen`，若使用者對單圖指定 `-mask` 仍會顯示全部。
  3. **空遮罩除以零風險**：`color_histogram()` 中 `hist = ... * 100 / n` 若遇到極端影像導致 `n = np.count_nonzero(leaf) == 0` 會產生 `ZeroDivisionError`，應改為 `max(n, 1)`。
  4. **殘留程式碼**：`arg_parser()` 的 `description` 誤貼了 `Augment.py` 的描述；`main()` 內 `WorkflowInputs(images=["img/multiplant.jpg"], ...)` 為 PlantCV 教學範例殘留，可移除以精簡代碼。

<br/>

## V. Part 4：深度學習分類模型與訓練推論

### 1. `LeafCNN` 網路架構與特徵維度推導 ([`scripts/model.py`](../scripts/model.py))
專案自建 4 層卷積神經網路 `LeafCNN`，將輸入影像統一縮放至 $128 \times 128 \times 3$，透過 4 個 `Conv2d(3×3, padding=1) → ReLU → MaxPool2d(2)` 區塊逐層萃取空間特徵（從邊緣/顏色紋理到病斑形狀），最後經 `Dropout(0.5)` 與兩層全連接層輸出各病害類別的 Logits：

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

### 3. 訓練與推論腳本現況與架構優化建議
為了確保穩定突破 Subject 要求的 **Validation 準確率 $> 90\%$（$\ge 100$ 張驗證圖）** 並完全符合 CLI 規範，建議以下升級方向：

1. **對齊 Subject CLI 與 `.zip` 自動打包**：
   - `train.py` 應支援直接執行 `./train.py ./Apple/`（單一位置參數），自動串聯：**切分（train/val）→ 僅平衡 train →（選擇性去背/轉換）→ 訓練並驗證（輸出 val accuracy 與樣本數）→ 將 `model.pt` 與增強/修改後的影像打包輸出為 `.zip`**。
   - `predict.py` 應支援直接執行 `./predict.py <image>`（預設自動載入預設模型路徑，亦可透過選用旗標 `-m model.pt` 指定），畫面並排顯示 **Original 原始圖** 與 **Transformed 轉換圖（例如 PlantCV Mask 去背圖）**，並在下方標註 `Class predicted : <class>`（對齊 Subject 第 9 頁範例圖）。
2. **提升模型收斂速度與驗證準確率（$> 90\%$ 保障）**：
   - **架構增強**：在每個 `Conv2d` 後加入 `nn.BatchNorm2d`，或使用 `AdaptiveAvgPool2d((4, 4))` 取代巨大 `8192 → 256` 全連接層（參數可減少 4 倍並顯著降低過擬合）；若希望極速達到 $95\% \sim 99\%$ 驗證準確率，亦可考慮遷移學習（微調預訓練 `ResNet18` / `MobileNetV3-Small`）。
   - **訓練監控與最佳權重保存**：目前 `train.py` 僅在最後一個 epoch 印出一次指標且預設只跑 `5 epochs`；應在每個 epoch 印出 `train_loss / train_acc / val_acc`，加入學習率排程（`CosineAnnealingLR` 或 `ReduceLROnPlateau`），並僅保存 `best_val_acc` 對應的最佳權重（Best Checkpoint）。
   - **小資料集防呆**：Subject 第 8 頁提醒評分時可能會用小型資料集現場測試，需確保 `val_ratio` 切分後每類至少有 1 張驗證圖、且小資料集訓練不崩潰。
3. **修復已知程式碼錯誤**：
   - `train.py` 第 146 行：`create_masked_dataset(args.trans)` 傳入 `str`，應轉為 `Path(args.trans)`，否則存取 `src.parent` 會拋出 `AttributeError`。
   - `predict.py` 第 47 行：`torch.load(path, map_location=DEVICE, weights_only=True)` 可消除 PyTorch 安全性警告；第 13–18 行已定義 `arg_parser()` 卻在 `main()` 手動用 `sys.argv` 解析，建議統一使用 `arg_parser()`。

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
1. **[`scripts/Distribution.py`](../scripts/Distribution.py)**：遍歷目錄統計圖片張數，輸出長條圖與圓餅圖以視覺化類別不平衡。
2. **[`scripts/Augment.py`](../scripts/Augment.py)**：提供 9 種幾何/光度影像增強函式、`augment_image()` 單圖展示存檔、以及 `balance_dataset()` 供資料集平衡與 `train.py` 呼叫。
3. **[`scripts/Transformation.py`](../scripts/Transformation.py)**：封裝 PlantCV LAB 去背、ROI 篩選、形態分析、擬地標、病斑比例標註、Canny 邊緣與 9 通道色彩直方圖，支援單圖檢視與多進程批次轉換。
4. **[`scripts/model.py`](../scripts/model.py)**：集中管理硬體加速裝置偵測（CUDA / MPS / CPU）、影像張量轉換與正規化工具 `make_transform()`，以及 4 層卷積網路 `LeafCNN`。
5. **[`scripts/train.py`](../scripts/train.py)**：協調資料切分、訓練集平衡、像素均值/標準差統計、模型訓練、準確率評估與 `model.pt` 儲存。
6. **[`scripts/predict.py`](../scripts/predict.py)**：載入 `model.pt` checkpoint，對指定單張葉片影像進行前處理、推論分類並以 Matplotlib 呈現預測結果。

<br/>

## VII. 繳交清單與答辯前修復路線圖

### P0 — 阻斷性紅線（不修復將直接導致 0 分或執行崩潰）
- [ ] **產生 `signature.txt`**：將包含資料集（與增強/轉換圖）及訓練模型 `model.pt` 的壓縮檔執行 `sha1sum directory.zip > signature.txt`，放置於 Git 倉庫根目錄，且**絕對不可將資料集或 `.zip` 提交至 Git**。
- [ ] **清除所有 `flake8` 違規（目前共 6 處）**：
  - `scripts/predict.py:32:1` (`E302` 函式前應為 2 個空行)
  - `scripts/predict.py:38:80` (`E501` 單行超過 79 字元)
  - `scripts/predict.py:75:1` (`W293` 空行含多餘空白)
  - `scripts/predict.py:80:13` (`E128` 續行縮排不足)
  - `scripts/predict.py:84:5` (`E303` 多餘空行)
  - `scripts/train.py:12:1` (`F401` 未使用的 `from tqdm import tqdm`)
- [ ] **修復執行期 Bug**：
  - `scripts/Transformation.py`：統一 `-disease` 對應鍵名（`"Draw_disease"` → `"Disease"`）與 `color_histogram` 零像素保護。
  - `scripts/train.py`：`create_masked_dataset(Path(args.trans))` 修正型別錯誤。
  - `scripts/Augment.py`：`augment_image()` 避免對同一隨機增強重複呼叫 3 次。

### P1 — 規範完全對齊（確保評分項目全數滿分）
- [ ] **檔名與預設路徑**：將 `Augment.py` 更名為 `Augmentation.py`（並同步更新 `train.py` 的 import）；預設輸出目錄改為 `augmented_directory`。
- [ ] **Part 1 分植物繪圖**：在 `Distribution.py` 善用 `fruitdict`，對多植物資料集依每個植物類型各出一組圖並加上標題。
- [ ] **Part 4 CLI 與 `.zip` 打包**：讓 `train.py <dir>` 支援單一目錄參數並自動產出含模型與增強/轉換影像的 `.zip`；讓 `predict.py <image>` 支援單張圖片參數並同時顯示「原圖 + 轉換後圖片」與預測類別。
- [ ] **驗證準確率實測證明**：在完整驗證集（$\ge 100$ 張未見影像）上跑出並記錄 $> 90\%$ 準確率（附帶批次驗證腳本供答辯現場重現）。

### P2 — 倉庫整潔與模型強化
- [ ] **清理非提交檔案**：在正式 turn-in 前移除或忽略 `MEMO_*.md`、`GUIDE.md`、`scripts/test.py` 與未使用的 `src/leaffliction/` 模板；將相依套件匯出至 `requirements.txt`。
- [ ] **模型收斂優化**：為 `LeafCNN` 加入 `BatchNorm2d`、每 epoch 驗證與 Best Checkpoint 存檔，並調高訓練輪數至 15–25 epochs（或切換遷移學習骨幹網路）。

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
「我們透過四層機制防範過擬合：（1）對訓練集進行 9 種幾何與光度資料增強並平衡各類張數；（2）使用訓練集統計量做 Per-Channel 正規化；（3）在 `LeafCNN` 分類頭加入 `Dropout(0.5)`；（4）完全隔離驗證集（$\ge 100$ 張未增強原圖）。答辯現場可直接執行批次驗證流程，載入凍結的 `model.pt`（`model.eval()` + `torch.no_grad()`）逐張推論驗證集並印出總準確率與各類別正確率。」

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
  - [3. Current Progress vs. Subject Gap Matrix](#3-current-progress-vs-subject-gap-matrix)
- [III. Part 1 & Part 2: Dataset Analysis & Data Augmentation](#iii-part-1--part-2-dataset-analysis--data-augmentation)
  - [1. Dataset Distribution Analysis (`Distribution.py`)](#1-dataset-distribution-analysis-distributionpy)
  - [2. Geometric & Photometric Augmentation (`Augment.py` → Recommend `Augmentation.py`)](#2-geometric--photometric-augmentation-augmentpy--recommend-augmentationpy)
  - [3. Class Balancing Algorithm & Data Leakage Prevention](#3-class-balancing-algorithm--data-leakage-prevention)
- [IV. Part 3: PlantCV Image Transformations & Feature Extraction](#iv-part-3-plantcv-image-transformations--feature-extraction)
  - [1. Why CIE-LAB Instead of Raw RGB?](#1-why-cie-lab-instead-of-raw-rgb)
  - [2. Seven Transformation Pipelines & 9-Channel Color Histogram](#2-seven-transformation-pipelines--9-channel-color-histogram)
  - [3. Multi-Core Batch Processing & Existing CLI Bugs](#3-multi-core-batch-processing--existing-cli-bugs)
- [V. Part 4: Deep Learning Classification & Inference](#v-part-4-deep-learning-classification--inference)
  - [1. `LeafCNN` Architecture & Tensor Dimensionality](#1-leafcnn-architecture--tensor-dimensionality)
  - [2. Training-Only Channel Normalization (`channel_stats`)](#2-training-only-channel-normalization-channel_stats)
  - [3. Training/Inference Gaps & Recommended Improvements](#3-traininginference-gaps--recommended-improvements)
- [VI. System Pipeline & Modular Architecture](#vi-system-pipeline--modular-architecture)
- [VII. Turn-in Checklist & Pre-Defense Roadmap](#vii-turn-in-checklist--pre-defense-roadmap)
- [VIII. Peer Evaluation Defense Preparation (Q&A)](#viii-peer-evaluation-defense-preparation-qa)

<br/>

## I. Language Choice & Project Architecture

This project is implemented in **Python 3.12 + PyTorch + PlantCV + OpenCV + Pillow + Matplotlib**, managed via `uv` and `pyproject.toml`.

| Criteria | Python 3 + PyTorch + PlantCV | C++ / OpenCV + LibTorch | Verdict |
| :--- | :--- | :--- | :--- |
| **Plant Phenotyping** | ⭐⭐⭐ Subject explicitly recommends `plantCV` (pseudolandmarks, ROI filtering, object analysis) | ⭐ Must re-implement plant morphology algorithms from scratch | Python + PlantCV is the natural fit |
| **Deep Learning** | ⭐⭐⭐ PyTorch dynamic graphs with automatic CUDA / MPS / CPU dispatch | ⭐⭐ Heavy boilerplate and slower iteration cycles | Python accelerates model tuning and checkpointing |
| **Batch Throughput** | ⭐⭐⭐ `ProcessPoolExecutor` bypasses the GIL across CPU cores | ⭐⭐⭐ Native multithreaded C++ speed | C-backed OpenCV/NumPy + multiprocessing scales cleanly |
| **Norm Compliance** | ⭐⭐⭐ Checked with `flake8` (`norminette_python`) | ⭐⭐⭐ 42 Norminette | Clean PEP 8 once the 6 current lint errors are resolved |

> **💡 Defense Answer**: "The Subject recommends Python and `plantCV` for leaf image processing. We isolated device selection, normalization transforms, and `LeafCNN` into a shared `model.py` module so training (`train.py`) and inference (`predict.py`) share identical preprocessing statistics (`mean`/`std`) and architecture. For directory-wide transformations, `ProcessPoolExecutor` parallelizes PlantCV workloads across all CPU cores."

### Project Structure (Current vs. Turn-in Notes)

```
leaf-gau/
├── pyproject.toml                # Python >=3.12 and core dependencies (torch, plantcv, opencv, pillow, flake8)
├── uv.lock                       # uv lockfile
├── requirements.txt              # ⚠️ Currently empty (0 bytes); export dependencies for evaluator reproducibility
├── .gitignore                    # Ignores images/, *.zip, *.pt, augmented_directory/
├── docs/
│   ├── en.subject.pdf            # Official subject specification (Version 1.00)
│   ├── img/mask_steps.png        # Step-by-step visualization of LAB-b masking
│   └── walkthrough.md            # Technical walkthrough & defense guide
├── scripts/                      # ⚠️ Confirm whether turn-in scripts should live at repo root to match Subject examples
│   ├── Distribution.py           # Part 1: Class counting, bar chart, and pie chart
│   ├── Augment.py                # Part 2: 9 augmentations & dataset balancing (⚠️ Subject expects Augmentation.py)
│   ├── Transformation.py         # Part 3: 7 PlantCV transforms, 9-channel histogram, parallel batch export
│   ├── model.py                  # Part 4 shared module: DEVICE, BASE/Normalize transforms, LeafCNN
│   ├── train.py                  # Part 4: Stratified split, train-only balancing, training loop, checkpoint export
│   ├── predict.py                # Part 4: Loads model.pt and displays single-image classification
│   └── test.py                   # Scratch test script (remove before turn-in)
└── MEMO_*.md / GUIDE.md          # ⚠️ Personal study notes (remove or gitignore before final submission)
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

### 3. Current Progress vs. Subject Gap Matrix

| Component | Subject Requirement | Status | Remaining Gaps to Fix |
| :--- | :--- | :---: | :--- |
| **Part 1 (`Distribution.py`)** | Pie + bar charts per plant type | 🟡 Partial | Parses `fruitdict`, but plots all classes in one combined figure without separating by plant type or adding titles. |
| **Part 2 (`Augment.py`)** | Named `Augmentation.py`, 6 augmentations, `augmented_directory` | 🟡 Partial | Named `Augment.py`; default `-dst` is `augmented_dataset_directory`; `augment_image()` invokes `func(img)` 3 separate times so saved and displayed outputs differ. |
| **Part 3 (`Transformation.py`)** | $\ge 6$ transforms + histogram; `-src/-dst` + `-h` | 🟡 Nearly Done | 7 transforms + 9-channel histogram + parallel batch mode implemented; `-disease` maps to `"Draw_disease"` instead of `"Disease"` (`KeyError`). |
| **Part 4 (`train.py`)** | `./train.py ./Apple/` producing a `.zip` with model + images | 🟡 Core Done | Clean `LeafCNN`, leak-free split & normalization; requires manual multi-flag orchestration, does not create `.zip`, defaults to 5 epochs, `create_masked_dataset` crashes on `str`. |
| **Part 4 (`predict.py`)** | `./predict.py <image>` showing Original + Transformed + class | 🟡 Core Done | Requires 2 args (`<model.pt> <image>`) and shows a sample from `exemple/` + query instead of Original + Transformed image. |
| **Turn-in (`signature.txt` & Repo)** | Root `signature.txt`, clean repo, `flake8` clean | 🔴 Pending | Missing `signature.txt`, 6 `flake8` violations (`predict.py` ×5, `train.py` ×1), study notes (`MEMO_*.md`, `GUIDE.md`) still tracked. |

<br/>

## III. Part 1 & Part 2: Dataset Analysis & Data Augmentation

### 1. Dataset Distribution Analysis ([`scripts/Distribution.py`](../scripts/Distribution.py))
- **Current Implementation**:
  - Scans subdirectories using `Path.iterdir()` and filters valid images case-insensitively (`EXTS = {".jpg", ".jpeg", ".png"}`).
  - Splits folder names via `directory.name.partition('_')` into `fruit` and `disease`, and renders a side-by-side `plt.subplots(1, 2)` bar chart (with rotated x-labels) and pie chart (`autopct="%1.1f%%"`).
- **Recommended Improvements**:
  - **Per-Plant Charting**: Iterate over `fruitdict.items()` so passing a multi-plant root directory (containing both `Apple_*` and `Grape_*`) produces a dedicated `Pie + Bar` figure per plant type with descriptive titles (e.g. `f"{fruit} class distribution"`).
  - **Deterministic Ordering**: Sort subdirectory lists before plotting for consistent label ordering and color assignment.

### 2. Geometric & Photometric Augmentation ([`scripts/Augment.py`](../scripts/Augment.py))
The project implements **9 custom augmentation techniques** (exceeding the required 6) using Pillow and NumPy:

| Augmentation | Implementation & Mathematical Mechanism | Parameter Range |
| :--- | :--- | :--- |
| **Flip** | Horizontal mirror (`ImageOps.mirror`) | Deterministic |
| **Rotate** | Bicubic rotation (`expand=True`, white fill) resized back to original dimensions | $\theta \in [-45^\circ, +45^\circ]$ |
| **Skew** | Trapezoidal perspective warp solving an 8-DOF linear system (`perspective_coeffs`) | $\text{factor} \in [0.1, 0.3]$ |
| **Shear** | Affine matrix $(1, s, -s \cdot h/2, 0, 1, 0)$ centered along vertical axis | $s \in [-0.3, 0.3]$ |
| **Crop** | Center crop followed by bicubic upscale back to original size | $\text{ratio} \in [0.7, 0.9]$ |
| **Distortion** | 2D sinusoidal elastic pixel coordinate remapping | $\text{amp} \in [0.02, 0.06]$ |
| **Contrast** | Contrast scaling (`ImageEnhance.Contrast`) | $\text{factor} \in [1.5, 3.0]$ |
| **Blur** | Gaussian blur filter (`ImageFilter.GaussianBlur`) | $\text{radius} \in [1, 4]$ |
| **Projective** | Random inward perturbation of all 4 corners via perspective transform | $\text{factor} \in [0.1, 0.3]$ |

The **perspective transform (`perspective_coeffs`)** solves the $8 \times 8$ linear system $M\mathbf{c} = \mathbf{b}$ defined by 4 corner correspondences $(x_i, y_i) \leftrightarrow (u_i, v_i)$:
$$u = \frac{c_0 x + c_1 y + c_2}{c_6 x + c_7 y + 1}, \quad v = \frac{c_3 x + c_4 y + c_5}{c_6 x + c_7 y + 1}$$

The **elastic distortion (`distortion`)** remaps pixel coordinates with periodic sinusoidal displacements:
$$x_{\text{src}} = \text{clip}\!\left(x + A_x \sin\!\left(\frac{2\pi y}{h/2}\right), 0, w-1\right), \quad y_{\text{src}} = \text{clip}\!\left(y + A_y \sin\!\left(\frac{2\pi x}{w/2}\right), 0, h-1\right)$$

> ⚠️ **Existing Bugs to Fix**:
> 1. In `augment_image()` (lines 184–186), `func(img)` is called three separate times (saving locally, saving into `augmented_directory`, and storing in `res` for display). Because `func` draws random parameters, the saved files and displayed plot do not match! Compute `aug = func(img)` once and reuse it.
> 2. Rename `Augment.py` → `Augmentation.py` and change default `-dst` from `"augmented_dataset_directory"` to `"augmented_directory"`.

### 3. Class Balancing Algorithm & Data Leakage Prevention
- **Even Distribution (`balance_class`)**:
  Given majority class count $T$ and current class count $N$, `ratio, extra = divmod(T - N, N)` allocates $n_i = \text{ratio} + \mathbb{1}[i < \text{extra}]$ augmentations per original image, sampling distinct transforms via `random.sample(augmentations, n_i)`.
  - *Edge-case guard*: If a heavily underrepresented class requires $n_i > 9$, `random.sample` raises `ValueError`; allow sampling with replacement and indexed suffixes (e.g. `_Rotate_2`) when `n > len(augmentations)`.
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

### 3. Multi-Core Batch Processing & Existing CLI Bugs
- **Strength**: Directory mode (`-src <dir> -dst <dir>`) parallelizes image processing via `ProcessPoolExecutor` (`chunksize=64`) while preserving class subdirectory structure.
- **Bugs to Fix**:
  1. **Flag Key Mismatch (`KeyError`)**: `TRANSFORMATIONS["disease"]` is `"Draw_disease"`, while `steps` uses `"Disease"`. Passing `-disease` currently crashes—align both to `"Disease"`.
  2. **Single-Image Flag Support**: `main()` calls `transform(args.image)` without passing `chosen`.
  3. **Empty Mask Guard**: In `color_histogram()`, guard `n = np.count_nonzero(leaf)` with `max(n, 1)` to prevent `ZeroDivisionError`.
  4. **Dead Code Cleanup**: Fix the copy-pasted `arg_parser()` description (currently mentions augmentation) and remove unused PlantCV tutorial `WorkflowInputs`.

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

### 3. Training/Inference Gaps & Recommended Improvements
To reliably exceed the Subject's **$> 90\%$ validation accuracy ($\ge 100$ images)** and match all CLI contracts:

1. **Subject CLI & `.zip` Bundling**:
   - Update `train.py` to accept a single positional directory (`./train.py ./Apple/`), orchestrating **split → train-only balance → train/validate → bundle `model.pt` + augmented/modified images into a `.zip`**.
   - Update `predict.py` to accept a single image path (`./predict.py <image>`, with an optional `-m` model flag) and render **Original + Transformed (e.g. PlantCV Mask)** side-by-side with `Class predicted : <class>` as shown on Subject page 9.
2. **Model Convergence & Accuracy Hardening**:
   - Add `nn.BatchNorm2d` after each convolution (or replace the `8192 → 256` head with `AdaptiveAvgPool2d((4, 4))`), or fine-tune a lightweight pretrained backbone (`ResNet18` / `MobileNetV3-Small`) for consistent $95\%+$ validation accuracy.
   - Log per-epoch `train_loss`, `train_acc`, and `val_acc`, increase default epochs from `5` to `15–25` with an LR scheduler, and checkpoint the best `val_acc` weights.
   - Ensure small-dataset robustness (Subject page 8 warns evaluators may test on small subsets).
3. **Bug Fixes**:
   - `train.py` line 146: wrap `Path(args.trans)` before calling `create_masked_dataset()` (currently passes `str`, crashing on `src.parent`).
   - `predict.py`: use the already-defined `arg_parser()` instead of raw `sys.argv`, and pass `weights_only=True` to `torch.load()`.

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
1. **[`scripts/Distribution.py`](../scripts/Distribution.py)**: Scans class directories and visualizes dataset imbalance with bar and pie charts.
2. **[`scripts/Augment.py`](../scripts/Augment.py)**: Implements 9 custom geometric/photometric augmentations, single-image preview/export, and `balance_dataset()`.
3. **[`scripts/Transformation.py`](../scripts/Transformation.py)**: Implements the PlantCV LAB segmentation, ROI, morphology, pseudolandmarks, lesion ratio, Canny edge, and 9-channel color histogram pipeline with multiprocessing batch export.
4. **[`scripts/model.py`](../scripts/model.py)**: Shared `DEVICE` selection, `BASE`/`make_transform()` preprocessing, and `LeafCNN` network definition.
5. **[`scripts/train.py`](../scripts/train.py)**: Coordinates stratified splitting, train-only balancing, channel normalization statistics, training/evaluation loops, and `model.pt` serialization.
6. **[`scripts/predict.py`](../scripts/predict.py)**: Loads `model.pt` and runs single-image inference with Matplotlib result display.

<br/>

## VII. Turn-in Checklist & Pre-Defense Roadmap

### P0 — Critical Blockers (Zero-Score / Crash Risks)
- [ ] **Generate `signature.txt`**: Run `sha1sum directory.zip > signature.txt` at repo root for the final `.zip` containing dataset + trained model; **never commit the dataset or `.zip` to Git**.
- [ ] **Resolve all 6 `flake8` violations**:
  - `scripts/predict.py:32:1` (`E302` expected 2 blank lines)
  - `scripts/predict.py:38:80` (`E501` line > 79 chars)
  - `scripts/predict.py:75:1` (`W293` whitespace on blank line)
  - `scripts/predict.py:80:13` (`E128` continuation line under-indented)
  - `scripts/predict.py:84:5` (`E303` too many blank lines)
  - `scripts/train.py:12:1` (`F401` unused import `tqdm.tqdm`)
- [ ] **Fix Runtime Bugs**:
  - `scripts/Transformation.py`: align `-disease` key (`"Draw_disease"` → `"Disease"`) and guard `max(n, 1)` in `color_histogram()`.
  - `scripts/train.py`: pass `Path(args.trans)` into `create_masked_dataset()`.
  - `scripts/Augment.py`: compute `aug = func(img)` once per transform in `augment_image()`.

### P1 — Full Subject Alignment
- [ ] **Filenames & Defaults**: Rename `Augment.py` → `Augmentation.py` (update imports) and default `-dst` to `augmented_directory`.
- [ ] **Per-Plant Charts**: Update `Distribution.py` to plot separate figures per plant type with titles.
- [ ] **Part 4 CLI & `.zip`**: Support `./train.py <dir>` producing the required `.zip`, and `./predict.py <image>` showing Original + Transformed image + predicted class.
- [ ] **Prove $> 90\%$ Validation Accuracy**: Verify on $\ge 100$ unseen validation images and keep a quick verification command ready for defense.

### P2 — Repository Hygiene & Model Polish
- [ ] **Clean Turn-in Repo**: Remove or gitignore `MEMO_*.md`, `GUIDE.md`, `scripts/test.py`, and unused `src/leaffliction/` boilerplate; populate `requirements.txt`.
- [ ] **Training Polish**: Add `BatchNorm2d`, per-epoch validation logging, LR scheduling, and best-checkpoint saving over 15–25 epochs.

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
"We combine 9-way training-only augmentation, class balancing, train-only channel normalization, `Dropout(0.5)` in `LeafCNN`, and a strictly held-out validation set ($\ge 100$ untouched originals). During defense, we evaluate the saved `model.pt` in `model.eval()` / `torch.no_grad()` mode over the entire validation directory to report exact accuracy and sample count."

### Q4: "How do we verify `signature.txt` during peer evaluation?"
**Answer**:
"No dataset files are committed to Git—only code and root `signature.txt`. During defense, running `sha1sum directory.zip` (Linux) or `shasum directory.zip` (macOS) on our `.zip` archive reproduces the exact SHA-1 hash stored in `signature.txt`."

<p align="right">
  <a href="#leaffliction-專案導讀">
    <img src="https://img.shields.io/badge/-TOP-sienna?style=for-the-badge" />
  </a>
</p>
