# NYCU_DM_Group10_Final

NYCU 資料探勘期末專案，使用 iSarcasmEval 英文資料進行文字前處理、特徵擷取、依存句法分析與非監督式分群探索。

目前包含三支 Python 程式，尚未實作 Task A／B／C 的分類器訓練與預測評估流程。本文件依照現有程式行為說明。

## 專案結構

```text
NYCU_DM_Group10_Final/
├── README.md
├── preprocessing/
│   ├── preprocess.py                 # 文字前處理與 TF-IDF；另提供 Embedding 函式
│   └── prepare_inputs.py             # 整理報告所需的欄位 → results/inputs/
├── model/                            # 會訓練模型或呼叫 API 的程式：BERT、Gemini、Jev
├── evaluation/                       # 報告第 1–4、6–10 部分的分析
├── ablation/                         # 報告第 5a–5c 部分的 ablation
├── utils/common.py                   # 共用設定、指標與圖表樣式
├── archive/                          # 已從報告移除的分析與其輸出
├── results/                          # 報告、輸入與各部分的表格和圖；重現步驟見 results/README.md
├── dependency_parser.py              # Stanza 依存句法分析，輸出 JSON
├── kmeans_2_20.py                     # UMAP 降維、K-Means 分群與視覺化
└── data/
    ├── iSarcasmEval-main/
    │   ├── README.md                 # 原始資料集與任務說明
    │   ├── LICENSE
    │   ├── train/                    # 原始訓練資料（英文與阿拉伯文）
    │   ├── test/                     # 原始測試資料
    │   └── third-party annotations/
    ├── train.En_after_preprocess.csv
    ├── task_A_En_test_after_preprocess.csv
    ├── task_B_En_test_after_preprocess.csv
    ├── task_C_En_test_after_preprocess.csv
    ├── tfidf/
    │   ├── tfidf_vectorizer.joblib
    │   └── feature_names.joblib
    ├── features/
    │   ├── tfidf/                    # 各資料集的 TF-IDF DataFrame（pickle）
    │   ├── embedding/                # 現有句向量 DataFrame（pickle）
    │   └── dependency_tree/          # 各資料集的依存圖（JSON）
    ├── kmeans_cluster/               # WSS／Silhouette 評估圖與分群圖
    ├── train.En_after_preprocess_with_cluster.csv
    └── train.En_after_preprocess_with_cluster.xlsx
```

## 資料集

原始資料與任務定義請參閱 [iSarcasmEval 資料集說明](data/iSarcasmEval-main/README.md)，使用條款請參閱其 [LICENSE](data/iSarcasmEval-main/LICENSE)。

| 英文資料 | 原始檔案 | 任務 |
| --- | --- | --- |
| 訓練集 | `train/train.En.csv` | 包含貼文、諷刺標籤、改寫與諷刺類型等欄位 |
| Task A 測試集 | `test/task_A_En_test.csv` | 判斷文字是否具有諷刺意味 |
| Task B 測試集 | `test/task_B_En_test.csv` | 諷刺類型的多標籤分類 |
| Task C 測試集 | `test/task_C_En_test.csv` | 從一組意思相同的文字中辨識諷刺句 |

表中路徑皆相對於 `data/iSarcasmEval-main/`。目前前處理只選取檔名包含 `En` 的資料；Task C 僅將 `text_0` 更名為 `tweet` 後擷取特徵，`text_1` 保留在 CSV 中，並未一併產生特徵。

## 執行環境與準備

專案未附套件版本鎖定檔。以下為三支程式所需的主要套件安裝指令；`openpyxl` 用於輸出 Excel。

```powershell
python -m pip install pandas numpy spacy tqdm joblib scikit-learn sentence-transformers stanza kneed matplotlib umap-learn openpyxl
python -m spacy download en_core_web_sm
```

`preprocessing/preprocess.py` 啟動時會載入 `dmis-lab/UltraBERT-Embed-150M`，並指定 `model_kwargs={"dtype": "float16"}`，即使未執行 Embedding 輸出也會載入模型。`dependency_parser.py` 啟動時會呼叫 `stanza.download('en')`，再建立英文分析管線。首次執行須能下載相關模型，並具備可寫入模型快取的環境。

請從專案根目錄執行所有指令，因為程式使用相對路徑。程式不會自動建立輸出資料夾；若資料夾缺少，請先準備：

```powershell
New-Item -ItemType Directory -Force -Path data/tfidf, data/features/tfidf, data/features/embedding, data/features/dependency_tree, data/kmeans_cluster
```

## 1. 文字前處理與 TF-IDF：`preprocessing/preprocess.py`

```powershell
python -m preprocessing.preprocess
```

### 處理流程

1. 讀取 `data/iSarcasmEval-main/train/` 與 `test/` 中檔名包含 `En` 的資料。
2. 訓練集以第一欄作為索引讀入；測試集將 `text` 或 `text_0` 更名為 `tweet`。
3. 移除缺少 `tweet` 的列，為每份資料重新建立從 0 開始的 `Id`。
4. 使用 spaCy 的 `en_core_web_sm`，透過 `nlp.pipe` 以批次大小 128 進行斷詞、詞形還原、停用詞過濾與詞性擷取。
5. 以訓練集的 `filtered_sentence` 建立 TF-IDF；測試集載入已儲存的向量器進行轉換。

### 新增欄位

| 欄位 | 內容 |
| --- | --- |
| `Id` | 每份資料各自重新編列的識別碼 |
| `tokens` | 排除空白 token 的斷詞結果，保留標點等非字母 token |
| `word_count` | `is_alpha` 為真的 token 數量 |
| `lemmas` | 字母 token 的小寫詞形還原結果 |
| `filtered_tokens` | 排除停用詞後的字母 token，以小寫詞形表示 |
| `filtered_pos` | 與 `filtered_tokens` 對應的詞性標記 |
| `filtered_sentence` | 將 `filtered_tokens` 以空白串接的字串 |
| `filtered_word_count` | 過濾後的字數 |
| `removed_stopword_count` | `word_count - filtered_word_count` |

### 特徵與輸出

- TF-IDF 使用 unigram、`max_features=1000`、小寫轉換與 `dtype="float32"`，實際特徵數可能少於 1,000。
- 前處理資料寫入 `data/<原始檔名去除.csv>_after_preprocess.csv`。
- TF-IDF DataFrame 包含 `Id` 與各詞彙特徵欄位，寫入 `data/features/tfidf/<原始檔名去除.csv>_tfidf_df.pickle`。
- 向量器與詞彙名稱分別儲存為 `data/tfidf/tfidf_vectorizer.joblib`、`data/tfidf/feature_names.joblib`。
- `embedding_trans()` 使用原始 `tweet` 產生句向量，回傳含 `Id`、`Embedding` 的 DataFrame；但訓練與測試流程中的呼叫及 pickle 寫入目前皆被註解。因此，直接執行此程式不會重新產生 `data/features/embedding/` 下的檔案。

若新增多份英文訓練檔，每份都會重新 fit TF-IDF 並覆寫同一組向量器檔案；測試集會使用最後處理的訓練檔所建立的向量器。

## 2. 依存句法分析：`dependency_parser.py`
關係參考:https://universaldependencies.org/u/dep/index.html

```powershell
python dependency_parser.py
```

程式掃描 `data/` 第一層中檔名含 `after_preprocess.csv` 的檔案，讀取 `Id` 與原始 `tweet`，使用 Stanza 的 `tokenize,pos,lemma,depparse` 分析每則貼文。它不使用 `filtered_sentence` 作為分析輸入。

每份輸出位於 `data/features/dependency_tree/<輸入檔名去除.csv>_dep.json`，例如 `task_A_En_test_after_preprocess_dep.json`。

### JSON 結構

最外層以字串形式的 `Id` 作為 key；每則貼文包含 `sentence_count` 與 `dependency_graph`。下例為單句貼文的結構示意，保留目前程式實際的計數行為：

```json
{
  "0": {
    "sentence_count": 2,
    "dependency_graph": {
      "sentence_1": {
        "root": 2,
        "nodes": {"1": "I", "2": "agree"},
        "edges": [[2, "nsubj", 1]]
      }
    }
  }
}
```

- `root`：該句根節點的 word ID。
- `nodes`：word ID 與原始文字的對應；寫入 JSON 後 key 為字串。
- `edges`：每條邊為 `[head_id, dependency_relation, word_id]`；根節點不建立指向 0 的邊。
- word ID 在各句內獨立編號。
- **目前 `sentence_count` 比實際句數多 1**：計數器從 1 開始，在每句處理後遞增，再直接寫入。需要實際句數時，可使用 `dependency_graph` 的項目數。

## 3. 分群與視覺化：`kmeans_2_20.py`

```powershell
python kmeans_2_20.py
```

### 輸入與流程

1. 讀取 `data/train.En_after_preprocess.csv`，其中須包含 `Id`、`sarcastic`。
2. 讀取現有的 `data/features/embedding/train.En_embedding.pickle`，其中須包含 `Id`、`Embedding`，且每筆向量維度一致。
3. 使用 UMAP 將句向量降至 128 維，設定 `n_neighbors=15`、`min_dist=0.1`、`metric="euclidean"`、`random_state=42`。
4. 在降維後的向量上，對 K = 2～20 執行 K-Means，設定 `random_state=42`、`n_init="auto"`。
5. 計算各 K 的 WSS（inertia）與歐氏距離 Silhouette Score，分別以 `KneeLocator` 的肘點及最高 Silhouette Score 選取 K。
6. 將兩組選定的分群標籤與樣本到最近群中心的距離，依 `Id` 合併回訓練資料。
7. 從原始 Embedding 另做二維 UMAP 視覺化，以顏色區分群集、圓形與三角形分別表示 `sarcastic=0` 與 `sarcastic=1`；同時儲存並顯示圖表。

### 輸出

| 檔案 | 內容 |
| --- | --- |
| `data/kmeans_cluster/wss_sil_best_k.png` | WSS、Silhouette Score 與兩種選 K 結果 |
| `data/kmeans_cluster/cluster_<K>.png` | 選定 K 的二維 UMAP 分群圖 |
| `data/train.En_after_preprocess_with_cluster.csv` | 原訓練資料與分群欄位 |
| `data/train.En_after_preprocess_with_cluster.xlsx` | 同上，以 Excel 格式儲存 |

新增欄位為 `wss_<K>_labels`、`wss_<K>_point_distances`、`sli_<K>_labels`、`sli_<K>_point_distances`；`sli` 為程式現有命名。若兩種方法選到相同 K，分群圖會寫入同一路徑。

## 執行順序與目前限制

- 先執行 `preprocessing/preprocess.py`，再依需求執行 `dependency_parser.py` 或 `kmeans_2_20.py`；後兩者互不依賴。分群另須有可用的 Embedding pickle，目前程式不會自動產生此輸入。
- 每份資料的 `Id` 各自從 0 編列；重新前處理後，須確認既有 Embedding 與資料的 `Id`、列順序及筆數一致。分群圖使用位置對齊標籤，不能只確認識別碼集合相同。
- `KneeLocator` 若找不到肘點，現有程式會在查找對應分群結果時發生錯誤，沒有備用選 K 策略。資料筆數也須足以支援 K = 2～20 與 Silhouette Score 計算。
- `dependency_parser.py` 依 CSV 的索引以 `df['Id'][i]`、`df['tweet'][i]` 取值，預期讀入後的索引可從 0 連續存取；若有缺號，可能發生 `KeyError`。
- 三支程式皆使用固定路徑與參數，未提供命令列參數介面；重跑時會覆寫同名輸出。

## 4. 模型與評估（Task A）

重現 `results/report.md` 的完整步驟見 [results/README.md](results/README.md)。以下指令都在專案根目錄執行；放在資料夾裡的程式用 `python -m 資料夾.程式名稱`。

```powershell
python -m pip install vaderSentiment torch transformers scipy
python experiment.py         # baselines + Set A/B/C ablation (logistic regression), 5-fold CV
python gcn.py                # BiLSTM + dependency-tree GCN, same folds
python gcn.py --rho 0.5      # 同上，改用 attention pooling，LR 先驗混合率 rho（0、0.25、0.5、0.75、1）
python -m model.roberta_baseline   # strong baseline: fine-tuned cardiffnlp/twitter-roberta-base (GPU)
python -m model.roberta_baseline --model vinai/bertweet-base   # 其他 encoder 比較（bert-base-uncased、microsoft/deberta-v3-base、xlnet/xlnet-base-cased）
python -m model.roberta_baseline --model cardiffnlp/twitter-roberta-base-irony            # 先學過 irony 的 RoBERTa
python -m model.roberta_baseline --model cardiffnlp/twitter-roberta-base-sentiment-latest # 先學過情緒的 RoBERTa
python -m model.llm_cascade --dry-run  # LLM + RoBERTa cascade：不呼叫 API，只看錯誤分布與要送出的數量
python -m model.llm_cascade --rpm 10   # 需要環境變數 GEMINI_API_KEY（Google AI Studio）；金鑰不要 commit
python -m model.llm_cascade --label-test  # 只用 Gemini 標記 1,400 則測試 tweet，不讀標準答案、不算分數；免費額度約 3 天，重跑會接續
python band_boundaries.py    # Gemini 單獨 vs cascade 的選擇界線（不呼叫 API；需先跑完 model/llm_cascade.py）→ test playground/band_boundaries.txt
python plot_probabilities.py  # BERT 類模型的機率分布與門檻、BERTweet 與 Gemini 的錯誤分布（不呼叫 API）→ test playground/prob_distribution.png、error_distribution.png、error_rate_0.5.png
python -m model.roberta_baseline --time cardiffnlp/twitter-roberta-base vinai/bertweet-base  # 只量推論速度 → test playground/inference_time.csv
python embedding_lr.py       # 凍結的 SimCSE 句向量 + LR（sup-simcse-roberta-base）
python rephrase_pairs.py      # 諷刺原文 vs 作者改寫（minimal pairs）在 SimCSE 空間的相似度與成對判別 → test playground/rephrase_summary.txt
python ratio_experiment.py   # 訓練資料諷刺比例（0.05–0.50）對 Set C LR 的影響
python experiment.py         # 最後再跑一次：合併所有 test playground/cv_folds_*.csv、做 stacking 與顯著性檢定
```

加上 `--test` 才會在全部訓練資料上重訓並評估 Task A 測試集；**所有設計決定完成後只跑一次**。結果寫入 `test playground/`。

- 輸入：`data/*_after_preprocess.csv`（`tweet`、`filtered_pos`）與 `data/features/dependency_tree/*_dep.json`。
- Folds：`StratifiedKFold(5, shuffle=True, random_state=42)`，所有方法共用。
- 指標：諷刺類別 F1（官方指標）與 PR-AUC；模型選擇用 PR-AUC。
- Baselines：trivial（全判非諷刺／全判諷刺）、simple（含 `?` 或 emoji 即判諷刺）、strong（fine-tuned RoBERTa）。
- Ablation（同一 logistic regression、同 folds）：
  - Set A：原始 tweet 的 TF-IDF（1–2 gram）
  - Set B：Set C 特徵池中 chi² 前 k 名（每個訓練 fold 內選，k 以 CV 調整）
  - Set C：Set A + 工程特徵（`experiment.py` 的 `load()`：標點／emoji、VADER 情緒對比、POS 比例、依存邊情緒對比）
- 新特徵群加在 `load()` 裡，Set B／C 會自動納入。
- Stacking（ours）：RoBERTa 的 out-of-fold 機率當作 LR 的一個特徵
  - Stack A：只用 RoBERTa 機率
  - Stack B：RoBERTa 機率 + 工程特徵中 chi² 前 k 名
  - Stack C：RoBERTa 機率 + 全部工程特徵
  - 測試集需要先跑 `python -m model.roberta_baseline --test`，它會寫出 `test playground/test_probs_roberta.csv`。
- Encoder 比較：所有 encoder 用相同超參數（lr 2e-5、4 epochs、batch 32、單一 seed）。
- 結果檔：
  - `cv_summary.csv`：所有方法 F1／PR-AUC 的平均與標準差
  - `significance.csv`：fold 上的 paired t-test
  - `stack_coefficients.csv`：Stack C 的 LR 權重
- 門檻調整：`f1` 用 0.5 門檻；`f1_tuned` 在每個 fold 用其他 4 個 fold 的 out-of-fold 機率找讓 F1 最大的門檻，所有模型同一規則。測試集門檻用全部訓練資料的 out-of-fold 機率決定。
- Feature effects：Set C 工程特徵的 LR 係數，200 次 bootstrap 的 95% CI
  - 數值：`feature_effects.csv`
  - 圖：`forest_plot.png`
- 訓練資料諷刺比例（`ratio_experiment.py`）：
  - 每個 fold 把訓練部分降採樣到目標比例；有／無 class_weight 都跑
  - 在驗證 fold 用原本比例（25%）與仿測試集比例（14%）各評估一次
  - 門檻在降採樣後的訓練部分內做 3-fold 調整
  - 輸出 `ratio_curve.csv`、`ratio_curve.png`、`ratio_folds.csv`
- `threshold_curve.csv`：每個模型在固定門檻 0.05–0.95 下的 F1（out-of-fold 機率）。
- LR-guided attention（`gcn.py --rho`）：
  - attention 權重 = (1−rho)·學到的權重 + rho·LR 先驗
  - LR 先驗 = 每個詞在 Set C LR 的 unigram 係數，每個訓練 fold 內重新擬合，不會洩漏
  - `?` 與 emoji 節點用 cue_question／cue_emoji 的係數
  - 每則 tweet 注意力最高的 3 個詞寫在 `oof_gcn_rho*.csv` 的 `top_attention`
- Intermediate-task transfer：先在 irony（SemEval-2018）或情緒資料上 fine-tune 過的 RoBERTa，再 fine-tune 於本任務。
- LLM cascade（`model/llm_cascade.py`）：
  - RoBERTa 有把握的 tweet 由它決定，RoBERTa 機率落在區間 [lo, hi] 內的改由 Gemini 判斷；基底模型可用 `--base` 換成 BERTweet、irony、sentiment RoBERTa（預設四個都跑）
  - Gemini（預設 `gemini-3.5-flash-lite`，`--model` 可換；免費額度 3.5-flash 每天只有 20 次）用 chain-of-contradiction 提示：表面情緒 → 真正意圖 → 是否矛盾
  - 每筆快取都記錄要求的模型與 Google 回報實際回應的 `model_version`（別名可能導向較新的模型，例如 3.5 → 3.6）；2026-12-09 起也記錄每次呼叫的 token 數（prompt / output / thinking）與回應秒數，用來估算付費方案的成本
  - 速率限制：每分鐘最多 `--rpm` 次；遇到 429 依伺服器的 retryDelay 等待後重試，每日額度用完就停止，重跑會接續
  - `cascade_bins_<base>.csv`：基底模型在各信心區間的錯誤率
  - 全部訓練 tweet 都標記後才選區間；區間邊界的格點涵蓋 0–1（[0, 1] 即 LLM 單獨判斷），免費額度一天約 500 次，需分幾天標記
  - `cascade_bands_<base>_<model>.csv`：每個區間在全部訓練資料上的 F1 與送給 LLM 的比例（準確率 vs 成本曲線，`pareto` 標出比所有更便宜區間都好的）；每個區間也與 [0, 1]（全部交給 LLM）做 5-fold paired t-test，`p_holm` 為 Holm 校正後的 p 值；另做逐則 tweet 的 paired bootstrap（2,000 次重抽樣）：F1 差的 95% 信賴區間 `boot_lo95`/`boot_hi95`、`p_boot`、`p_boot_holm`（p = 0 代表 < 1/2000）
  - 區間只用訓練資料選：每個 fold 用其他 4 個 fold 選出讓 F1 最大的區間 → `cascade_cv_<base>_<model>.csv`
  - 單獨 LLM 基準：Gemini 標記全部訓練 tweet（先標各區間，再標其餘），同 5 fold 算 F1 → `llm_alone_cv_<model>.csv`，與各基底做 paired t-test；`--test` 也會標全部測試 tweet → `test_scores_llm_<model>.csv`
  - 選擇界線（`band_boundaries.py`）：總成本 = w × 漏判 + 誤報，w 是漏掉一則諷刺等於幾則誤報；換算成每 1,000 則，最多送 80% 或 50% 給 Gemini
    - 同時報告兩種諷刺比例（`prevalence` 欄）：25%（訓練集，設計決定用這個）與 14%（測試集，只當情境參考，不用來選區間）；`PREVALENCES` 可加其他比例
    - 每個 w 用 4 個 fold 選區間、在第 5 個 fold 計分，再與 Gemini 單獨做 paired bootstrap（每個 w 各自的 95% 信賴區間，未做多重比較校正）
    - 時間成本：每次 Gemini 呼叫另計成本，以誤報為單位（假設人工審查一則誤報 30 秒）：不計、只算 API 費用（0.003，審查員時薪 US$15）、有人在等回應（0.04，每次 1.19 秒）
    - 速度上限：tweet 進來的速度是 Gemini 處理量的 R 倍時，最多只能送 1/R → `band_speed.csv`（R = 2、4、10；w = 1、5、10；與基底單獨做 paired bootstrap，基底沿用調 F1 的門檻）
    - `band_boundaries.txt`：哪些 w 由 cascade 或 Gemini 單獨勝出；`band_boundaries.csv`：每個基底、上限、呼叫成本、w 的成本差與選出的區間
  - LLM 標記只跟 tweet 有關，所有基底共用快取 `llm_labels_{train,test}_<model>.jsonl`，重跑不會重複付費
