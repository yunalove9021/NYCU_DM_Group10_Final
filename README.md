# NYCU_DM_Group10_Final

NYCU 資料探勘期末專案，使用 iSarcasmEval 英文資料進行文字前處理、特徵擷取、依存句法分析與非監督式分群探索。

目前包含四支 Python 程式，尚未實作 Task A／B／C 的分類器訓練與預測評估流程。本文件依照現有程式行為說明，並整理前處理的所有事項，對應作業 §3 Task Definition & Data。

## 目錄

- [專案結構](#專案結構)
- [資料集與任務](#資料集與任務)
- [執行環境與準備](#執行環境與準備)
- [1. 文字前處理、TF-IDF 與句向量：preprocess.py](#1-文字前處理tf-idf-與句向量preprocesspy)
- [2. 依存句法分析：dependency_parser.py](#2-依存句法分析dependency_parserpy)
- [3. 分群與視覺化：kmeans_2_20.py](#3-分群與視覺化kmeans_2_20py)
- [4. 摘要統計：summary_stats.py](#4-摘要統計summary_statspy)
- [前處理修正說明（main → preprocess-fix）](#前處理修正說明main--preprocess-fix)
- [作業要求對照（§3）](#作業要求對照3)
- [執行順序與目前限制](#執行順序與目前限制)
- [參考文獻](#參考文獻)

## 專案結構

```text
NYCU_DM_Group10_Final/
├── README.md
├── preprocess.py                     # 文字正規化、前處理、TF-IDF 與句向量
├── dependency_parser.py              # Stanza 依存句法分析，輸出 JSON
├── kmeans_2_20.py                    # UMAP 降維、K-Means 分群與視覺化
├── summary_stats.py                  # 報告 §3 用的摘要統計表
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
    ├── summary/                      # summary_stats.py 輸出的統計表
    ├── train.En_after_preprocess_with_cluster.csv
    └── train.En_after_preprocess_with_cluster.xlsx
```

## 資料集與任務

原始資料與任務定義請參閱 [iSarcasmEval 資料集說明](data/iSarcasmEval-main/README.md)，使用條款請參閱其 [LICENSE](data/iSarcasmEval-main/LICENSE)。

### 資料來源

資料來自 SemEval-2022 Task 6：iSarcasmEval（Abu Farha et al., 2022）。

- **訓練集**：研究者透過 Prolific 招募使用 Twitter 的英語母語者，請他們提供自己**已經發布過**的推文連結：1 則諷刺、3 則非諷刺。因此諷刺標籤是作者本人的意圖，不是第三方標註。每則諷刺推文附有作者寫的非諷刺改寫（`rephrase`）；之後由一位受過訓練的標註者標上 6 種反諷類型。
- **測試集**：收集方式不同。因為 Prolific 限制直接收集受試者本人的推文，英文測試集改由受試者在問卷當下**現寫**諷刺文字。
- **期間**：論文沒有提供英文資料的收集期間，只規定連結的推文必須在提交問卷前至少 48 小時發布。

收集方式的差異反映在資料上：訓練集有 URL、@mention、hashtag，測試集幾乎沒有（見[摘要統計](#4-摘要統計summary_statspy)）。

### 檔案與筆數

| 英文資料 | 原始檔案 | 筆數（前處理後） | 任務 |
| --- | --- | --- | --- |
| 訓練集 | `train/train.En.csv` | 3,468 → 3,451（非諷刺 2,589／諷刺 862） | 包含貼文、諷刺標籤、改寫與諷刺類型等欄位 |
| Task A 測試集 | `test/task_A_En_test.csv` | 1,400（諷刺 200） | 判斷文字是否具有諷刺意味 |
| Task B 測試集 | `test/task_B_En_test.csv` | 1,400（文字與 A 相同，200 則有類型標籤） | 諷刺類型的多標籤分類 |
| Task C 測試集 | `test/task_C_En_test.csv` | 200 組（`sarcastic_id` 0／1 = 107／93） | 從一組意思相同的文字中辨識諷刺句 |

表中路徑皆相對於 `data/iSarcasmEval-main/`。前處理只選取檔名包含 `En` 的資料；Task C 僅將 `text_0` 更名為 `tweet` 後擷取特徵，`text_1` 保留在 CSV 中，並未一併產生特徵。

### Task A／B／C 的差異

| | Task A | Task B | Task C |
| --- | --- | --- | --- |
| 問題 | 是不是諷刺 | 屬於哪幾種反諷類型 | 兩句中哪一句是諷刺 |
| 類型 | 二元分類 | 6 類多標籤分類 | 成對比較 |
| 一筆資料 | 1 則推文 | 1 則推文 | 1 組（諷刺原文 + 作者寫的改寫） |
| 訓練資料 | `tweet` + `sarcastic` | 只有諷刺句帶類型標籤 | 需以 `(tweet, rephrase)` 自行組成 |
| 官方指標 | F1（諷刺類） | Macro-F1 | Accuracy |

三份測試集互相重疊：Task B 的文字與 Task A 完全相同；Task C 有 91 組的兩句都在 Task A 測試集中，且標籤一致。因此官方測試資料視為**同一個 hold-out**，只在最後評估一次。

### Task card（Task A）

| 項目 | 定義 |
| --- | --- |
| Target | `sarcastic` ∈ {0, 1}，由推文作者本人標註；訓練集 25.0% 為正例，測試集 14.3% |
| 一列 | 一則英文推文 |
| 輸入 | 只有推文文字 |
| 預測時可用的資訊 | 推文發布當下的文字。`rephrase` 與 6 個反諷類型欄位只存在於訓練集的諷刺句，**不可作為輸入**（等於洩漏標籤） |
| 資料 | iSarcasmEval 英文資料：清理後訓練集 3,451 則；官方測試集 1,400 則 |

## 執行環境與準備

專案未附套件版本鎖定檔。以下為所需的主要套件安裝指令；`openpyxl` 用於輸出 Excel，`jinja2` 用於輸出 LaTeX 表格。

```powershell
python -m pip install pandas numpy spacy tqdm joblib scikit-learn sentence-transformers stanza kneed matplotlib umap-learn openpyxl jinja2
python -m spacy download en_core_web_sm
```

`preprocess.py` 啟動時會載入 `dmis-lab/UltraBERT-Embed-150M`，並指定 `model_kwargs={"dtype": "float16"}`。`dependency_parser.py` 啟動時會呼叫 `stanza.download('en')`，再建立英文分析管線。首次執行須能下載相關模型，並具備可寫入模型快取的環境。

請從專案根目錄執行所有指令，因為程式使用相對路徑。程式不會自動建立輸出資料夾（`summary_stats.py` 除外）；若資料夾缺少，請先準備：

```powershell
New-Item -ItemType Directory -Force -Path data/tfidf, data/features/tfidf, data/features/embedding, data/features/dependency_tree, data/kmeans_cluster
```

## 1. 文字前處理、TF-IDF 與句向量：`preprocess.py`

```powershell
python preprocess.py
```

### 處理流程

| # | 步驟 | 理由 | 影響筆數 |
| --- | --- | --- | --- |
| 1 | 只選取檔名含 `En` 的檔案 | 本專案只做英文 | — |
| 2 | 訓練集以第一欄作為索引讀入；測試集的 `text`／`text_0` 改名為 `tweet` | 統一欄位名稱 | — |
| 3 | 刪除空的 `tweet` | 沒有文字可以分類 | 訓練集 1 筆 |
| 4 | 刪除標籤矛盾的重複推文（**只在訓練集**） | 同一句同時標成諷刺與非諷刺，無法判斷正確答案 | 5 組、12 列 |
| 5 | 其餘完全重複的推文只保留一筆（**只在訓練集**） | 避免同一句同時出現在交叉驗證的訓練折與驗證折 | 4 列 |
| 6 | 重新編號 `Id`（每份資料從 0 開始） | 讓特徵檔可以用 `Id` 對齊 | 全部 |
| 7 | `normalize()`：解碼 HTML 實體、移除 URL 與 @mention、`#tag` 只保留字、統一彎引號、合併空白 | 雜訊只出現在訓練集，保留會讓模型學到測試集用不到的線索 | 訓練集 1,063 筆（30.8%） |
| 8 | spaCy `en_core_web_sm`（`nlp.pipe`，批次 128）：斷詞、詞形還原、小寫、只保留字母 token | 降低 TF-IDF 詞彙的稀疏程度 | 全部 |
| 9 | `n't`／`n’t` 保留並還原為 `not` | `n't` 含撇號，原本會被當成非字母 token 刪除 | — |
| 10 | 停用詞過濾，但保留 `KEEP` 中的否定詞、強調詞、轉折詞 | 這些詞是諷刺的重要線索 | 訓練集 27.9% 的推文含否定詞 |
| 11 | TF-IDF（unigram、前 1,000 個詞），只在訓練集 fit | 詞彙層級的基本特徵 | 全部 |
| 12 | 句向量（UltraBERT-Embed-150M，768 維），以原始 `tweet` 為輸入 | 語意層級的特徵 | 全部 |

`KEEP` 清單：

| 類別 | 字 |
| --- | --- |
| 否定 | not, no, never, nor, nothing, nobody, none |
| 強調 | so, very, really, too, just, totally, absolutely, such, quite |
| 轉折、語氣 | but, yet, always, well, sure, oh |

**沒有做的處理與原因**：

- **離群值**：文字資料沒有數值離群值。測試集最長一則有 128 字，屬於正常文字，保留。
- **類別不平衡**：前處理階段不做重抽樣，留到模型階段以 class weight 與適當的指標處理。
- **測試集不去重**：測試集內有 6 筆重複，但為了能和官方結果比較，保留官方原本的 1,400 筆。
- **`rephrase` 與類型欄位**：保留在 CSV 中，但不可當 Task A 的輸入特徵。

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

`tweet` 欄位保存原文，正規化後的文字只用於 spaCy。

CSV 由 `to_csv` 寫出，第一欄為未命名的索引，讀取時請使用 `index_col=0`。`tokens`、`lemmas` 等 list 欄位讀回後為字串，需以 `ast.literal_eval` 還原；空的 `filtered_sentence`（訓練集 9 筆、Task A／B 各 4 筆）讀回後為 NaN，使用前請 `fillna("")`。

### 特徵與輸出

- 前處理資料寫入 `data/<原始檔名去除.csv>_after_preprocess.csv`。
- TF-IDF 使用 unigram、`max_features=1000`、小寫轉換與 `dtype="float32"`，實際特徵數可能少於 1,000。DataFrame 包含 `Id` 與各詞彙特徵欄位，寫入 `data/features/tfidf/<原始檔名去除.csv>_tfidf_df.pickle`。
- 向量器與詞彙名稱分別儲存為 `data/tfidf/tfidf_vectorizer.joblib`、`data/tfidf/feature_names.joblib`。
- 句向量由 `embedding_trans()` 產生（768 維，float16 計算，未做 L2 正規化），寫入 `data/features/embedding/<原始檔名去除.csv>_embedding.pickle`，含 `Id` 與 `Embedding`。句向量僅以 `Id` 對齊，前處理改變列數後必須重新產生。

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

**目前結果**（前處理修正後重跑）：WSS 肘點選定 K = 8，Silhouette Score 最高者為 K = 2（約 0.36），對應輸出為 `cluster_8.png` 與 `cluster_2.png`。WSS 曲線平滑、肘點不明顯，K ≥ 3 時 Silhouette 只有約 0.23–0.29，代表句向量空間沒有清楚的群結構。兩張分群圖中，諷刺句分散於各群，單靠語意句向量分群無法區分是否諷刺。

## 4. 摘要統計：`summary_stats.py`

```powershell
python summary_stats.py
```

讀取 `*_after_preprocess.csv`，在 `data/summary/` 產生 `summary_stats.csv`／`.tex` 與 `type_counts.csv`／`.tex`。字數以原始 `tweet` 按空白切分計算；百分比為「至少出現一次」的推文比例；否定詞以 `lemmas` 欄位判斷。

### 整體統計

| 指標 | 訓練集 | 訓練 / 諷刺 | 訓練 / 非諷刺 | 測試 A | 測試 A / 諷刺 | 測試 A / 非諷刺 |
| --- | --- | --- | --- | --- | --- | --- |
| 筆數 | 3,451 | 862 | 2,589 | 1,400 | 200 | 1,200 |
| 諷刺比例 (%) | 25.0 | 100.0 | 0.0 | 14.3 | 100.0 | 0.0 |
| 平均字數 | 18.8 | 18.2 | 19.0 | 16.4 | 22.3 | 15.4 |
| 字數中位數 | 16 | 16 | 17 | 15 | 20 | 14 |
| 字數範圍 | 1–61 | 1–57 | 1–61 | 1–128 | 4–109 | 1–128 |
| 過濾後平均字數 | 9.2 | 9.1 | 9.3 | 8.1 | 11.1 | 7.6 |
| 空的 `filtered_sentence` | 9 | 0 | 9 | 4 | 0 | 4 |
| 含 URL (%) | 7.8 | 4.3 | 8.9 | 0.0 | 0.0 | 0.0 |
| 含 @mention (%) | 15.8 | 17.7 | 15.2 | 0.1 | 0.0 | 0.1 |
| 含 #hashtag (%) | 11.0 | 9.2 | 11.5 | 0.1 | 0.0 | 0.1 |
| 含 emoji (%) | 19.2 | 22.5 | 18.2 | 21.3 | 9.0 | 23.3 |
| 含問號 (%) | 10.9 | 14.4 | 9.7 | 9.1 | 11.0 | 8.8 |
| 含驚嘆號 (%) | 11.3 | 10.9 | 11.4 | 15.1 | 30.0 | 12.6 |
| 含全大寫字 (%) | 10.6 | 8.0 | 11.5 | 8.4 | 13.0 | 7.7 |
| 含否定詞 (%) | 27.9 | 28.1 | 27.9 | 27.7 | 39.0 | 25.8 |

### 反諷類型數量（Task B）

| 類型 | 訓練集（只有諷刺句） | 測試 B |
| --- | --- | --- |
| sarcasm | 709 | 180 |
| irony | 154 | 20 |
| satire | 25 | 49 |
| understatement | 10 | 1 |
| overstatement | 39 | 10 |
| rhetorical_question | 100 | 11 |
| 多標籤的推文數 | 173 | 70 |

### 觀察

1. **類別比例不同**：訓練集 25.0% 是諷刺句，測試集只有 14.3%。
2. **Twitter 雜訊只在訓練集**：URL、@mention、hashtag 在測試集幾乎為 0，對應兩者收集方式的差異。
3. **有些線索在兩邊方向相反**：
   - emoji：訓練集是諷刺句較多（22.5% vs 18.2%），測試集是非諷刺句較多（9.0% vs 23.3%）
   - 句長：訓練集兩類差不多（18.2 vs 19.0 字），測試集諷刺句明顯較長（22.3 vs 15.4 字）
   - 驚嘆號：訓練集兩類差不多，測試集諷刺句高很多（30.0% vs 12.6%）

   這類特徵在交叉驗證上看起來可能有用，但到測試集可能失效。
4. **否定詞在測試集的諷刺句較多**（39.0% vs 25.8%），支持保留否定詞的決定。
5. **Task B 類型極度不平衡**，且分布在訓練與測試之間不同（satire 在測試集反而比訓練集多）。

## 前處理修正說明（main → preprocess-fix）

### 版本定位

- **原本的程式**（`main`）：可以正常執行，輸出格式正確，下游程式讀得進去。但資料內容有缺陷：否定詞與強調詞被刪除（語意會被反轉）、只出現在訓練集的雜訊被保留、有重複與矛盾標籤。不適合當主要版本。
- **修改後的版本**（`preprocess-fix`）：主要版本，所有正式實驗都用它。
- **修改前的版本可當對照組**，用來做選擇性的「前處理 ablation」。比較時須使用同一個模型與超參數，並**在官方測試集上比較**（兩版測試集的筆數與 `Id` 完全相同）；交叉驗證分數不能直接比，因為兩版的訓練集筆數不同。**兩個 branch 的檔案不能混用。**

### 共同點（沒有變的部分）

- 程式流程與執行順序
- 所有輸出的檔名、欄位名稱、欄位順序
- spaCy 模型與批次大小、詞形還原與小寫轉換
- TF-IDF 設定（unigram、`max_features=1000`、只在訓練集 fit）
- 句向量模型與輸入（原始 `tweet`）
- 依存分析的輸入與 JSON 結構
- 分群設定（UMAP 128 維、K = 2～20、`random_state=42`）
- 測試集 A／B／C 的筆數與 `Id`（1,400／1,400／200）
- `tweet` 欄位保存原文

### 修改一：訓練集去重

**改動**：在 `train_process()` 呼叫 `process_doc()` 之前，先刪除文字相同（去頭尾空白後比對）但標籤不一致的整組推文，再讓其餘重複推文只保留第一筆。只套用在訓練集。

```python
df = df.dropna(subset=['tweet'])
key = df['tweet'].str.strip()
conflict = df.groupby(key)['sarcastic'].transform('nunique') > 1
df = df[~conflict]
df = df[~df['tweet'].str.strip().duplicated()]
```

**理由**：原始訓練集有 9 組重複推文（共 20 列），其中 5 組標籤矛盾。例如 `@AsdaServiceTeam imagine your delivery being 2 hours late…` 出現 4 次，1 次標成諷刺、3 次標成非諷刺，模型拿到的是互相衝突的訓練訊號。標籤一致的重複列則會讓同一句同時出現在交叉驗證的訓練折與驗證折，驗證分數虛高。

**結果**：3,468 → 刪除空 tweet → 3,467 → 刪除矛盾組 12 列 → 3,455 → 重複只留一筆、再刪 4 列 → **3,451 筆**（非諷刺 2,589、諷刺 862）。諷刺比例維持 25.0%。

**限制**：只處理完全相同的文字，近似重複（差一個標點或空白）不會被抓到。測試集的 6 筆重複保留，以維持官方筆數。

### 修改二：文字正規化

**改動**：新增 `normalize()`，第 27 行送進 spaCy 的文字改為正規化後的版本：

```python
texts = df["tweet"].astype(str).map(normalize).tolist()
```

| 步驟 | 例子 | 理由 |
| --- | --- | --- |
| 解碼 HTML 實體 | `&amp;` → `&` | 原本 `amp` 會成為 TF-IDF 的一個詞 |
| 移除 URL | `https://t.co/xxx` → 刪除 | 原本會留下 `co` 這類無意義的詞 |
| 移除 @mention | `@AsdaServiceTeam` → 刪除 | 帳號名稱與諷刺無關 |
| `#tag` 只保留字 | `#notafanofwinter` → `notafanofwinter` | hashtag 裡的字本身可能帶有意思 |
| 統一引號、合併空白 | `’` → `'` | 讓 spaCy 對撇號的斷詞一致 |

**理由**：這些雜訊只出現在訓練集（URL 7.8%、@mention 15.8%、hashtag 11.0%；測試集都只有 0–0.1%），而且會產生虛假線索：訓練集中含 URL 的推文只有 13.8% 是諷刺句（其餘推文為 25.9%），含 `&amp;` 的只有 11.8%。模型會學到「有 URL 就不是諷刺」，但測試集沒有 URL，這條規則無用，只會讓交叉驗證分數虛高。

**結果**：訓練集 1,063 筆（30.8%）文字被改動；TF-IDF 詞彙中的 `amp` 與 URL 殘留的 `co` 消失（修改後仍有的 `co` 來自 `co-teacher`、`co-workers` 等正常用字）。

**注意**：正規化後的文字只用於 spaCy，`tweet` 欄位仍是原文，所以從原文計算的風格特徵（emoji、驚嘆號、全大寫）不受影響。句向量與依存分析目前仍以原始 `tweet` 為輸入。

### 修改三：保留否定詞與強調詞

**改動**：新增 `KEEP`、`NEG`、`lem()`，並修改第 33–36 行：

```python
words = [token for token in doc if token.is_alpha or token.lower_ in NEG]
lemmas = [lem(token) for token in words]
filtered_lemmas = [lem(token) for token in words if not token.is_stop or lem(token) in KEEP]
filtered_pos = [token.pos_ for token in words if not token.is_stop or lem(token) in KEEP]
```

**理由**：原本否定詞在兩個地方被刪掉：

1. **`is_alpha` 判斷**：`n't` 含撇號，不算字母 token，在停用詞過濾前就被丟掉，所以 `doesn't` 只剩 `do`。
2. **spaCy 預設停用詞表**：包含 `not, no, never, n't, so, very, really, too, just, nothing, but` 等字，全部被刪除。

這些字正是諷刺常見的線索：否定詞改變整句語意；強調詞常出現在諷刺句型中（「so glad」「really love」）；轉折詞標示正面說法與負面情境的對比。`lem()` 把 `n't`／`n’t` 統一還原為 `not`，讓 `doesn't`、`don’t`、`not` 在 TF-IDF 中算成同一個詞。

**結果**：

| 指標 | 訓練集 修改前 | 訓練集 修改後 | 測試 A 修改前 | 測試 A 修改後 |
| --- | --- | --- | --- | --- |
| 過濾後平均字數 | 8.4 | 9.2 | 7.4 | 8.1 |
| 過濾後仍含否定詞的推文 | 0.9% | 27.9% | 0.6% | 27.7% |
| 過濾後仍含強調詞的推文 | 1.1% | 30.3% | 1.6% | 26.2% |
| TF-IDF 詞彙含 `so`／`really`／`never` | 否 | 是 | — | — |

| 原文 | 修改前 `filtered_sentence` | 修改後 `filtered_sentence` |
| --- | --- | --- |
| So the Scottish Government want people to get their booster shots so badly that the website doesn't even work | scottish government want people booster shot badly website **work** | **so** scottish government want people booster shot **so** badly website **not work** |
| Max Verstappen is such a clean driver, he never makes dirty moves when racing. | max verstappen clean driver **make dirty move** race | max verstappen **such** clean driver **never make dirty move** race |

修改前的版本把「網站不能用」變成「網站能用」、把「從不犯規」變成「犯規」，語意被反轉。統計上也支持這個修改：測試集的諷刺句有 39.0% 含否定詞，非諷刺句只有 25.8%。

**連帶影響**：`word_count` 稍微變大（`n't` 也被計入）；`filtered_pos` 使用相同條件，仍與 `filtered_tokens` 一一對應。

### 修改四：句向量改為每次重新產生

**改動**：`train_process()` 與 `test_process()` 中原本被註解的三行 Embedding 程式碼取消註解。

**理由**：原本產生句向量的程式被註解，`data/features/embedding/` 裡是先前某次執行留下的檔案，重跑 `preprocess.py` 也不會更新。句向量只靠 `Id` 對齊；訓練集去重後 `Id` 重新編號（0–3,466 變成 0–3,450），舊檔會對錯列，而且程式不會報錯。`kmeans_2_20.py` 直接讀這個檔案，分群結果也會跟著錯。

**結果**：輸出格式不變（`Id` + 768 維 `Embedding`）；已確認訓練集句向量 3,451 筆，`Id` 與新的 CSV 完全對齊。之後前處理有任何改動，句向量都會自動更新。

**代價與限制**：每次執行都要多花時間計算句向量（模型本來就會在啟動時載入）。句向量仍以原始 `tweet` 計算、float16 精度、未做 L2 正規化，模型組使用前建議先正規化或標準化。

## 作業要求對照（§3）

| 作業要求 | 狀態 | 本文件位置 |
| --- | --- | --- |
| §3.1 Target：類別與比例 | ✅ | [Task card](#task-cardtask-a) |
| §3.1 一列代表什麼 | ✅ | [Task card](#task-cardtask-a) |
| §3.1 預測時可用的輸入（不可用未來資訊） | ✅ | [Task card](#task-cardtask-a) |
| §3.2 資料來源、收集方式、期間、規模 | ✅ | [資料來源](#資料來源)、[檔案與筆數](#檔案與筆數) |
| §3.2 Summary statistics 表 | ✅ | [摘要統計](#4-摘要統計summary_statspy) |
| §3.2 每個前處理步驟與理由 | ✅ | [處理流程](#處理流程) |
| §4 統計只用訓練集 | ✅ | TF-IDF 向量器、UMAP 只在訓練集 fit；統計表中的測試集數字只用於描述資料 |

以下仍未完成，但不屬於 §3：固定的交叉驗證切分（`folds.csv`，§6）、推文風格特徵與依存特徵（§5、§7.2 的 Set C）、`dependency_parser.py` 的 `sentence_count` 多算 1。

## 執行順序與目前限制

- 依序執行 `preprocess.py`（含句向量）→ `dependency_parser.py` → `kmeans_2_20.py` → `summary_stats.py`。修改前處理後必須全部重跑，否則訓練集 `Id` 會與舊的句向量、依存圖、分群結果對不上。
- 每份資料的 `Id` 各自從 0 編列；不同版本（branch）產生的檔案不可混用。分群圖使用位置對齊標籤，不能只確認識別碼集合相同。
- `KneeLocator` 若找不到肘點，現有程式會在查找對應分群結果時發生錯誤，沒有備用選 K 策略。資料筆數也須足以支援 K = 2～20 與 Silhouette Score 計算。
- `dependency_parser.py` 依 CSV 的索引以 `df['Id'][i]`、`df['tweet'][i]` 取值，預期讀入後的索引可從 0 連續存取；若有缺號，可能發生 `KeyError`。
- 所有程式皆使用固定路徑與參數，未提供命令列參數介面；重跑時會覆寫同名輸出。

## 參考文獻

```bibtex
@inproceedings{abu-farha-etal-2022-semeval,
  title = "{S}em{E}val-2022 Task 6: i{S}arcasm{E}val, Intended Sarcasm Detection in {E}nglish and {A}rabic",
  author = "Abu Farha, Ibrahim and Oprea, Silviu Vlad and Wilson, Steven and Magdy, Walid",
  booktitle = "Proceedings of the 16th International Workshop on Semantic Evaluation (SemEval-2022)",
  month = jul,
  year = "2022",
  address = "Seattle, United States",
  publisher = "Association for Computational Linguistics",
  url = "https://aclanthology.org/2022.semeval-1.111",
  doi = "10.18653/v1/2022.semeval-1.111",
  pages = "802--814",
}
```

句向量模型：`dmis-lab/UltraBERT-Embed-150M`（Hugging Face）。對應論文 *UltraBERT: Beyond the Limit of BERT Pre-Training*（arXiv 2610.15028），引用前請到 arXiv 確認作者與 BibTeX。