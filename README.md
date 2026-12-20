# NYCU_DM_Group10_Final

NYCU 資料探勘期末專案，使用 iSarcasmEval 英文資料進行文字前處理、特徵擷取、依存句法分析與非監督式分群探索。

目前包含三支 Python 程式，尚未實作 Task A／B／C 的分類器訓練與預測評估流程。本文件依照現有程式行為說明。

## 專案結構

```text
NYCU_DM_Group10_Final/
├── README.md
├── preprocess.py                     # 文字正規化、前處理、TF-IDF 與句向量
├── dependency_parser.py              # Stanza 依存句法分析，輸出 JSON
├── kmeans_2_20.py                    # UMAP 降維、K-Means 分群與視覺化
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
    │   ├── embedding/                # 各資料集的句向量 DataFrame（pickle）
    │   └── dependency_tree/          # 各資料集的依存圖（JSON）
    ├── kmeans_cluster/               # 選 K 評估圖與兩張分群圖
    ├── train.En_after_preprocess_with_cluster.csv
    └── train.En_after_preprocess_with_cluster.xlsx
```

## 資料集

原始資料與任務定義請參閱 [iSarcasmEval 資料集說明](data/iSarcasmEval-main/README.md)，使用條款請參閱其 [LICENSE](data/iSarcasmEval-main/LICENSE)。

| 英文資料 | 原始檔案 | 筆數（前處理後） | 任務 |
| --- | --- | --- | --- |
| 訓練集 | `train/train.En.csv` | 3,468 → 3,451（非諷刺 2,589／諷刺 862） | 包含貼文、諷刺標籤、改寫與諷刺類型等欄位 |
| Task A 測試集 | `test/task_A_En_test.csv` | 1,400（諷刺 200） | 判斷文字是否具有諷刺意味（二元分類） |
| Task B 測試集 | `test/task_B_En_test.csv` | 1,400（文字與 A 相同，200 則有類型標籤） | 諷刺類型的多標籤分類（6 類） |
| Task C 測試集 | `test/task_C_En_test.csv` | 200 組（`sarcastic_id` 0／1 = 107／93） | 從一組意思相同的文字中辨識諷刺句 |

表中路徑皆相對於 `data/iSarcasmEval-main/`。

- 前處理只選取檔名包含 `En` 的資料。
- Task C 僅將 `text_0` 更名為 `tweet` 後擷取特徵，`text_1` 保留在 CSV 中，並未一併產生特徵。
- Task B 的文字與 Task A 完全相同，只是順序不同；Task C 有 91 組的兩句皆出現在 Task A 測試集中。三份測試集應視為同一個 hold-out，只在最後評估一次。
- 訓練集的 `rephrase` 與六個類型欄位只出現在諷刺句，不可作為 Task A 的輸入特徵。

## 執行環境與準備

專案未附套件版本鎖定檔。以下為三支程式所需的主要套件安裝指令；`openpyxl` 用於輸出 Excel。

```powershell
python -m pip install pandas numpy spacy tqdm joblib scikit-learn sentence-transformers stanza kneed matplotlib umap-learn openpyxl
python -m spacy download en_core_web_sm
```

`preprocess.py` 啟動時會載入 `dmis-lab/UltraBERT-Embed-150M`，並指定 `model_kwargs={"dtype": "float16"}`。`dependency_parser.py` 啟動時會呼叫 `stanza.download('en')`，再建立英文分析管線。首次執行須能下載相關模型，並具備可寫入模型快取的環境。

請從專案根目錄執行所有指令，因為程式使用相對路徑。程式不會自動建立輸出資料夾；若資料夾缺少，請先準備：

```powershell
New-Item -ItemType Directory -Force -Path data/tfidf, data/features/tfidf, data/features/embedding, data/features/dependency_tree, data/kmeans_cluster
```

## 1. 文字前處理、TF-IDF 與句向量：`preprocess.py`

```powershell
python preprocess.py
```

### 處理流程

1. 讀取 `data/iSarcasmEval-main/train/` 與 `test/` 中檔名包含 `En` 的資料。
2. 訓練集以第一欄作為索引讀入；測試集將 `text` 或 `text_0` 更名為 `tweet`。
3. 移除缺少 `tweet` 的列（訓練集 1 筆）。
4. **僅訓練集**：移除標籤互相矛盾的重複推文（5 組、12 列），其餘完全重複的推文只保留一筆。理由：重複列會讓同一句同時出現在交叉驗證的訓練與驗證折，矛盾標籤則無法判定正確答案。測試集維持官方筆數。
5. 為每份資料重新建立從 0 開始的 `Id`。
6. 送入 spaCy 前先以 `normalize()` 正規化文字：解碼 HTML 實體（如 `&amp;`）、移除 URL 與 @mention、`#tag` 只保留字、統一彎引號、合併空白。`tweet` 欄位仍保存原文。理由：訓練集含 URL 269 則、@mention 554 則、hashtag 380 則，Task A 測試集幾乎沒有，保留會讓模型學到無法遷移的線索。
7. 使用 spaCy 的 `en_core_web_sm`，透過 `nlp.pipe` 以批次大小 128 進行斷詞、詞形還原、停用詞過濾與詞性擷取。停用詞過濾保留 `KEEP` 中的否定詞、強調詞與轉折詞，`n't`／`n’t` 統一還原為 `not`。理由：這些詞是諷刺的重要線索，spaCy 預設停用詞表與 `is_alpha` 判斷會將其刪除。
8. 以訓練集的 `filtered_sentence` 建立 TF-IDF；測試集載入已儲存的向量器進行轉換。
9. 以原始 `tweet` 產生句向量並儲存。

`KEEP` 目前包含：

```text
not, no, never, nor, nothing, nobody, none,
so, very, really, too, just, totally, absolutely, such, quite,
but, yet, always, well, sure, oh
```

### 新增欄位

| 欄位 | 內容 |
| --- | --- |
| `Id` | 每份資料各自重新編列的識別碼 |
| `tokens` | 排除空白 token 的斷詞結果（以正規化後文字為輸入），保留標點與 emoji 等非字母 token |
| `word_count` | `is_alpha` 為真或為 `n't`／`n’t` 的 token 數量 |
| `lemmas` | 上述 token 的小寫詞形還原結果，`n't` 還原為 `not` |
| `filtered_tokens` | 排除停用詞後的詞形，但保留 `KEEP` 中的詞 |
| `filtered_pos` | 與 `filtered_tokens` 對應的詞性標記 |
| `filtered_sentence` | 將 `filtered_tokens` 以空白串接的字串 |
| `filtered_word_count` | 過濾後的字數 |
| `removed_stopword_count` | `word_count - filtered_word_count` |

CSV 由 `to_csv` 寫出，第一欄為未命名的索引，讀取時請使用 `index_col=0`。`tokens`、`lemmas` 等 list 欄位讀回後為字串，需以 `ast.literal_eval` 還原；空的 `filtered_sentence` 讀回後為 NaN，使用前請 `fillna("")`。

### 特徵與輸出

- TF-IDF 使用 unigram、`max_features=1000`、小寫轉換與 `dtype="float32"`，實際特徵數可能少於 1,000。
- 前處理資料寫入 `data/<原始檔名去除.csv>_after_preprocess.csv`。
- TF-IDF DataFrame 包含 `Id` 與各詞彙特徵欄位，寫入 `data/features/tfidf/<原始檔名去除.csv>_tfidf_df.pickle`。
- 向量器與詞彙名稱分別儲存為 `data/tfidf/tfidf_vectorizer.joblib`、`data/tfidf/feature_names.joblib`。
- 句向量由 `embedding_trans()` 以原始 `tweet` 產生（768 維，float16 計算，未做 L2 正規化），寫入 `data/features/embedding/<原始檔名去除.csv>_embedding.pickle`，含 `Id` 與 `Embedding`。句向量僅以 `Id` 對齊，前處理改變列數後必須重新產生。

若新增多份英文訓練檔，每份都會重新 fit TF-IDF 並覆寫同一組向量器檔案；測試集會使用最後處理的訓練檔所建立的向量器。

TF-IDF 向量器是在整個訓練集上 fit。進行交叉驗證時，請在每個訓練折內重新 fit（例如以 `Pipeline` 包裝），避免驗證折的詞彙資訊滲入。

## 2. 依存句法分析：`dependency_parser.py`

關係參考：https://universaldependencies.org/u/dep/index.html

```powershell
python dependency_parser.py
```

程式掃描 `data/` 第一層中檔名含 `after_preprocess.csv` 的檔案，讀取 `Id` 與原始 `tweet`，使用 Stanza 的 `tokenize,pos,lemma,depparse` 分析每則貼文。它不使用 `filtered_sentence` 作為分析輸入，原始 `tweet` 也未經 URL、@mention 移除。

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
- `nodes`：word ID 與原始文字的對應；寫入 JSON 後 key 為字串。目前只存原文，未存 lemma 與詞性。
- `edges`：每條邊為 `[head_id, dependency_relation, word_id]`；根節點不建立指向 0 的邊。
- word ID 在各句內獨立編號。
- **目前 `sentence_count` 比實際句數多 1**：計數器從 1 開始，在每句處理後遞增，再直接寫入。需要實際句數時，請使用 `dependency_graph` 的項目數。

## 3. 分群與視覺化：`kmeans_2_20.py`

```powershell
python kmeans_2_20.py
```

### 輸入與流程

1. 讀取 `data/train.En_after_preprocess.csv`，其中須包含 `Id`、`sarcastic`。
2. 讀取 `data/features/embedding/train.En_embedding.pickle`，其中須包含 `Id`、`Embedding`，且每筆向量維度一致。
3. 使用 UMAP 將句向量降至 128 維，設定 `n_neighbors=15`、`min_dist=0.1`、`metric="euclidean"`、`random_state=42`。
4. 在降維後的向量上，對 K = 2～20 執行 K-Means，設定 `random_state=42`、`n_init="auto"`。
5. 計算各 K 的 WSS（inertia）與歐氏距離 Silhouette Score，分別以 `KneeLocator` 的肘點及最高 Silhouette Score 選取 K。
6. 將兩組選定的分群標籤與樣本到最近群中心的距離，依 `Id` 合併回訓練資料。
7. 從原始 Embedding 另做二維 UMAP 視覺化，以顏色區分群集、圓形與三角形分別表示 `sarcastic=0` 與 `sarcastic=1`；同時儲存並顯示圖表。

### 輸出

| 檔案 | 內容 |
| --- | --- |
| `data/kmeans_cluster/wss_sil_best_k.png` | K = 2～20 的 WSS 與 Silhouette Score，標出兩種方法選定的 K |
| `data/kmeans_cluster/cluster_<wss_k>.png` | 以 WSS 肘點選定之 K 的二維 UMAP 分群圖 |
| `data/kmeans_cluster/cluster_<sil_k>.png` | 以最高 Silhouette Score 選定之 K 的二維 UMAP 分群圖 |
| `data/train.En_after_preprocess_with_cluster.csv` | 原訓練資料與分群欄位 |
| `data/train.En_after_preprocess_with_cluster.xlsx` | 同上，以 Excel 格式儲存 |

新增欄位為 `wss_<K>_labels`、`wss_<K>_point_distances`、`sli_<K>_labels`、`sli_<K>_point_distances`；`sli` 為程式現有命名。

檔名只標示 K 值，不標示選 K 方法，請對照 CSV 的 `wss_<K>_labels`／`sli_<K>_labels` 欄位判斷。兩種方法選到相同 K 時只會產生一張分群圖。程式不會清除舊圖，重跑前請先清空此資料夾。

目前結果（前處理修正後重跑）：WSS 肘點選定 K = 8，Silhouette Score 最高者為 K = 2（約 0.36），對應輸出為 `cluster_8.png` 與 `cluster_2.png`。兩張分群圖中，諷刺句分散於各群，沒有特定群集中出現。

## 執行順序與目前限制

- 依序執行 `preprocess.py`（含句向量）→ `dependency_parser.py` → `kmeans_2_20.py`。修改前處理後必須全部重跑，否則訓練集 `Id` 會與舊的句向量、依存圖、分群結果對不上。
- 每份資料的 `Id` 各自從 0 編列；不同版本（branch）產生的檔案不可混用。分群圖使用位置對齊標籤，不能只確認識別碼集合相同。
- `KneeLocator` 若找不到肘點，現有程式會在查找對應分群結果時發生錯誤，沒有備用選 K 策略。資料筆數也須足以支援 K = 2～20 與 Silhouette Score 計算。
- `dependency_parser.py` 依 CSV 的索引以 `df['Id'][i]`、`df['tweet'][i]` 取值，預期讀入後的索引可從 0 連續存取；若有缺號，可能發生 `KeyError`。
- 三支程式皆使用固定路徑與參數，未提供命令列參數介面；重跑時會覆寫同名輸出。