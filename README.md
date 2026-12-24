# AI-Defect-Dataset-Generation

# AI 影像分割與瑕疵訓練資料生成系統

本專案以 **AI 物件分割技術（Object Segmentation）** 為核心，延伸應用於 **深度學習物件偵測（YOLO）的訓練資料建置**。透過像素級影像分割，精確擷取產品與瑕疵的輪廓，並整合遮罩運算、影像合成及自動標註技術，建立一套涵蓋瑕疵素材擷取、資料增強與訓練資料生成的工程流程，以解決工業瑕疵樣本不足及人工標註耗時等問題。

這套流程可依檢測任務更換**瑕疵素材、正常影像與有效區域遮罩**。以下展示兩種應用情境，操作畫面以 MVTec AD 的榛果（Hazelnut）影像為例。

- **瑕疵合成與資料增強**  
  擷取真實瑕疵的輪廓與外觀，透過有效區域遮罩限制貼附範圍，搭配隨機變形、旋轉與位置變化，批次生成多樣化的瑕疵訓練樣本，並同步產生對應的標註資料。

- **AI 輔助半自動標註**  
  透過互動式影像分割選取原始圖片中的瑕疵區域，自動計算外接矩形（Bounding Box），使用者確認目標範圍與類別後，即可匯出符合 YOLO 訓練格式的影像及標註檔案，減少人工逐一繪製標註框的作業時間。

---

## 1. 瑕疵合成與資料增強（Defect Synthesis & Data Augmentation）

在瑕疵影像合成過程中，除了增加樣本的多樣性，也需要考量瑕疵生成位置的合理性，及標註資料的準確性。

因此，本系統分別從瑕疵圖片（NG Image）與正常圖片（OK Image）中擷取瑕疵素材及產品有效區域遮罩。透過隨機幾何變換、輪廓變形及遮罩運算，將瑕疵合成至正常產品的有效區域內，並依據最終可見的瑕疵範圍自動計算標註座標。

### 1.1 技術應用與合成流程（Technical Overview & Synthesis Pipeline）
#### 技術應用（Technical Overview）

| 技術線 | 對應專案內容 |
|---|---|
| Computer Vision | SAM 影像分割、瑕疵輪廓擷取 |
| Image Processing | OpenCV、幾何變換、遮罩與影像合成 |
| Deep Learning | AI 分割模型推論 |
| Dataset Engineering | 瑕疵生成、資料增強、YOLO 標註 |

<br/>

#### 合成流程（Synthesis Pipeline)
```mermaid
flowchart TD

    A["瑕疵圖片<br/>NG Image"]
    B["正常圖片<br/>OK Image"]

    A --> C["AI 影像分割<br/>Image Segmentation"]
    B --> D["AI 影像分割<br/>Image Segmentation"]

    C --> E["透明背景瑕疵素材擷取<br/>Defect Extraction"]
    D --> F["有效區域遮罩<br/>Binary Mask"]

    E --> G["瑕疵變形與資料增強<br/>Defect Augmentation"]
    F --> H["影像與遮罩同步旋轉<br/>Synchronized Rotation"]

    G --> I["瑕疵合成與自動標註<br/>Defect Synthesis & Auto-Annotation"]
    H --> I

    I --> K["合成瑕疵圖片<br/>Synthetic Image"]
    I --> L["框選結果預覽<br/>Bounding Box Preview"]
    I --> M["YOLO 訓練標註<br/>YOLO Annotation"]

    classDef input fill:#D6EAF8,stroke:#2980B9,color:#154360
    classDef process fill:#E8DAEF,stroke:#8E44AD,color:#512E5F
    classDef material fill:#FCF3CF,stroke:#D4AC0D,color:#7D6608
    classDef synthesis fill:#D5F5E3,stroke:#27AE60,color:#145A32,stroke-width:2px
    classDef output fill:#FDEBD0,stroke:#E67E22,color:#784212

    class A,B input
    class C,D,G,H process
    class E,F material
    class I synthesis
    class K,L,M output
```




### 1.2 AI 影像分割

**載入原圖**

載入影像後，可在不同參數下進行影像分割推論。

![載入影像並執行分割](./src/效果展示_001.png)

<br/>

**彩色遮罩預覽**

可啟用功能以不同顏色標示候選區域，方便使用者辨識產品輪廓與局部瑕疵。

![彩色疊圖顯示候選區域](./src/效果展示_002.png)

<br/>

### 1.3 瑕疵素材擷取

**選取與預覽**

點選瑕疵後，可在左側預覽去背效果，並匯出保留原始紋理與不規則輪廓的透明素材。

![選取原圖上的瑕疵](./src/效果展示_003.png)

<br/>

**素材輸出**

![彩色與灰階素材、遮罩及輪廓圖](./src/效果展示_004.png)

<br/>

### 1.4 有效區域擷取

**選取產品表面**

在正常影像中選取產品本體或指定表面。輸出遮罩的白色區域代表允許貼附瑕疵的範圍。

![綠色輪廓標示選取範圍](./src/效果展示_005.png)

<br/>

**有效區域遮罩與輸出**

![二值遮罩及產品素材](./src/效果展示_006.png)

<br/>

### 1.5 瑕疵變形與資料增強

同一份瑕疵素材可產生細長、彎曲、收窄或橢圓等外觀變化。左上角為原始素材。

![原始瑕疵與多種變形效果對照](./src/defect_shapes.png)

<br/>

### 1.6 合成結果展示

將瑕疵貼附到正常影像的有效區域後，系統會自動標出合成瑕疵的位置。

**正常影像**

![正常產品](./src/flow/ok.png)

<br/>

**有效區域**

![白色可貼附區域](./src/flow/mask.png)

<br/>

**合成影像**

![合成瑕疵](./src/flow/result.jpeg)

<br/>

**標註預覽**

![紅框標示瑕疵位置](./src/flow/result.jpg)

<br/>

下圖展示六組不同產品方向與瑕疵位置的合成結果，每組由左至右為訓練影像、框選預覽及 YOLO 標註檔。

![六組批次生成的合成樣本](./src/效果展示_008.png)

<br/>

---

## 2. AI 輔助半自動標註（AI-Assisted Annotation）

### 2.1 目標選取與標註

在實拍影像上點選瑕疵，系統會自動產生外接矩形。使用者確認範圍與類別後，即可匯出標註。

![選取瑕疵並匯出 YOLO 標註](./src/效果展示_009.png)

<br/>

### 2.2 YOLO 標註輸出成果

每組輸出包含無框原圖（.jpeg）、框選預覽（.jpg）及標註檔（.txt）。下圖的兩個綠框分別對應標註檔中的兩行資料。

![原圖、雙框預覽與對應的 YOLO 標註](./src/效果展示_007.png)

<br/>

---

## 3. 資料來源與聲明

示範影像取自 [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) 的 Hazelnut 類別，透過 [Voxel51 資料集鏡像](https://huggingface.co/datasets/Voxel51/mvtec-ad) 取得。原始資料由 MVTec Software GmbH 提供。原圖及本頁所示的擷取、旋轉、合成與標註衍生影像依 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 授權，限非商業用途。

本作品集僅展示應用流程、操作畫面與輸出成果，恕不提供專案原始代碼。
