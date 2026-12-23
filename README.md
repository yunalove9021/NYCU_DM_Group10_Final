# NYCU_DM_Group10_Final

NYCU 資料探勘期末專案（第 10 組）。使用 iSarcasmEval（SemEval-2022 Task 6）英文資料的 Task A，判斷一則 tweet 是否為諷刺。

方法是結合 BERTweet 與 Gemini：BERTweet 先為每則 tweet 計算諷刺機率，機率落在 0.05–0.95 之間的 tweet 改由 Gemini 判斷，其餘由 BERTweet 決定。目標是減少 LLM 的時間與 token 成本。

- 完整報告：[results/report.md](results/report.md)、[results/report.pdf](results/report.pdf)
- 從頭重現的所有指令：[results/README.md](results/README.md)

## 主要結果（測試集，1,400 則）

| 系統 | 送給 LLM 的比例 | Precision | Recall | F1 | 錯誤率 |
| --- | --- | --- | --- | --- | --- |
| Gemini 單獨 | 100% | 0.388 | 0.910 | 0.544 | 21.8% |
| BERTweet 單獨 | 0% | 0.336 | 0.580 | 0.426 | 22.4% |
| BERTweet + Gemini（0.05–0.95） | 38% | 0.401 | 0.685 | 0.506 | 19.1% |

結合後省下 62% 的 LLM 時間與 token，但 F1 顯著低於 Gemini 單獨判斷。

## 專案結構

```text
NYCU_DM_Group10_Final/
├── preprocessing/
│   ├── preprocess.py        # 清理原始 tweet → data/
│   └── prepare_inputs.py    # 整理報告所需的欄位 → results/inputs/
├── model/
│   ├── roberta_baseline.py  # 訓練並執行 BERT 類模型
│   ├── llm_cascade.py       # 用 Gemini 標記 tweet
│   └── jev_labels.py        # 用 Jev 標記 tweet
├── evaluation/              # 報告第 1–4、6–10 部分
├── ablation/                # 報告第 5a–5c 部分
├── utils/common.py          # 共用設定、指標與圖表樣式
├── results/                 # 報告、輸入，以及各部分的表格和圖
├── test playground/         # 模型的原始輸出
└── data/
    ├── iSarcasmEval-main/   # 原始資料集
    ├── train.En_after_preprocess.csv
    └── task_A_En_test_after_preprocess.csv
```

## 資料集

| 資料 | 原始檔案（在 `data/iSarcasmEval-main/`） | 則數 | 諷刺 |
| --- | --- | --- | --- |
| 訓練集 | `train/train.En.csv` | 3,467 | 867（25%） |
| Task A 測試集 | `test/task_A_En_test.csv` | 1,400 | 200（14%） |

則數為移除缺少文字的列之後的數量。資料說明與使用條款請參閱 [資料集說明](data/iSarcasmEval-main/README.md) 與 [LICENSE](data/iSarcasmEval-main/LICENSE)。

`preprocess.py` 會移除缺少文字的列、重新編列 `Id`，並加上斷詞等欄位。報告中的 BERT、Gemini 與 Jev 都直接讀取原始 `tweet` 欄位，沒有使用斷詞後的文字。

## 執行環境

```powershell
python -m pip install pandas numpy scikit-learn scipy statsmodels matplotlib torch transformers google-genai requests
python -m pip install spacy tqdm joblib sentence-transformers
python -m spacy download en_core_web_sm
```

第二、三行只有 `preprocess.py` 需要。它啟動時會下載並載入 `dmis-lab/UltraBERT-Embed-150M`，而且不會自動建立輸出資料夾，請先執行：

```powershell
New-Item -ItemType Directory -Force -Path data/tfidf, data/features/tfidf
```

- 訓練 BERT 需要 GPU。
- Gemini 與 Jev 的金鑰放在環境變數 `GEMINI_API_KEY` 與 `TYPESAFE_API_KEY`；金鑰不要 commit。

## 執行方式

所有指令都在專案根目錄以 `python -m` 執行，例如：

```powershell
python -m evaluation.bands
```

順序為：前處理 → 執行模型 → 整理輸入 → 產生各部分的表格和圖。`results/inputs/` 已有整理好的輸入，只想重做表格和圖時，可以直接執行 `evaluation/` 與 `ablation/` 的程式，不需要 GPU 或金鑰。

## 實驗設定

- **切分：** `StratifiedKFold(5, shuffle=True, random_state=42)`，所有方法共用。
- **BERT 訓練：** 4 epochs、learning rate 2e-5、batch size 32、類別加權的 loss、單一 seed；門檻 0.5。
- **LLM：** `gemini-3.5-flash-lite`，每次呼叫只送一則 tweet，不給範例。
- **測試集：** 區間只用訓練資料決定，測試集只計分一次。請勿依測試結果調整區間或模型。
