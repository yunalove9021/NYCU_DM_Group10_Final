# Report package

`report.md` is the report. This folder holds only the report, its data (`inputs/`) and one `partN/` folder per part with its tables (`.csv`) and figures (`.png`). The code is in the project folder, grouped by what it does:

| Folder | What is in it |
| --- | --- |
| `preprocessing/` | `preprocess.py` cleans the raw tweets, `prepare_inputs.py` writes `results/inputs/` |
| `model/` | `roberta_baseline.py` trains and runs the BERT models, `llm_cascade.py` asks Gemini, `jev_labels.py` asks Jev |
| `evaluation/` | parts 1 to 4 and 6 to 10 of the report |
| `ablation/` | parts 5a to 5c: other BERT models, other tweets sent to the LLM, other rules inside the band |
| `utils/` | `common.py`: shared settings (main band, threshold rule, folds), metrics and figure style |

Run every command from the project folder, with `python -m folder.script` (no `.py`).

```powershell
cd "D:\Data Mining\NYCU_DM_Group10_Final"
python -m evaluation.bands        # any part can be rerun on its own
python -m evaluation.bands --inputs my_inputs --out my_results --base roberta
```

## From scratch

The files in `inputs/` are enough for step 5. Steps 1 to 4 make them again from the raw tweets.

**1. Clean the raw tweets** (writes to `data/`; see the main README for its packages):

```powershell
python -m preprocessing.preprocess
```

**2. BERT** (GPU; writes to `test playground/`). Repeat the first line for `cardiffnlp/twitter-roberta-base`, `cardiffnlp/twitter-roberta-base-irony`, `cardiffnlp/twitter-roberta-base-sentiment-latest`, `bert-base-uncased` and `microsoft/deberta-v3-base`.

```powershell
python -m model.roberta_baseline --model vinai/bertweet-base                        # 5-fold predictions on the training set
python -m model.roberta_baseline --model vinai/bertweet-base --test                 # train on all training tweets, predict the test set once
python -m model.roberta_baseline --model vinai/bertweet-base --test --strip-test    # part 10: test scores with and without cues
python -m model.roberta_baseline --model vinai/bertweet-base --strip                # part 10: retrained without cues
python -m model.roberta_baseline --time cardiffnlp/twitter-roberta-base vinai/bertweet-base cardiffnlp/twitter-roberta-base-irony cardiffnlp/twitter-roberta-base-sentiment-latest
```

**3. Gemini and Jev** (hosted models; set `GEMINI_API_KEY` and `TYPESAFE_API_KEY` as environment variables and never commit them):

```powershell
python -m model.llm_cascade                  # Gemini labels for the training set
python -m model.llm_cascade --label-test     # Gemini labels for the test set
python -m model.jev_labels --split train     # Jev's answers for the training set
```

The free Gemini tier allows about 500 calls a day, so labelling takes about 10 days. Jev takes a few minutes and about US$0.05. Saved answers are never requested again. For a jevmodel.org key add `--url https://jevmodel.org/v1/systemone --rpm 110`.

**4. Collect the inputs:**

```powershell
python -m preprocessing.prepare_inputs
```

**5. Make each part** (no model runs, no API calls; a few minutes in total):

```powershell
foreach ($s in "single_models","threshold","error_rates","time_cost","model_choice","bands","savings","test_set","error_cases") { python -m "evaluation.$s" }
foreach ($s in "bert_ablation","routing_ablation","decider_ablation") { python -m "ablation.$s" }
```

## Notes

- Parts 1 to 8 use held-out training predictions; parts 9 and 10 use the test set, which was scored once. Do not choose bands or models from parts 9 and 10.
- `vinai/bertweet-base` now needs an access request on Hugging Face. If the model is already on the computer, set `HF_HUB_OFFLINE=1` before running `model.roberta_baseline`.
- The tweets quoted in part 10 are listed by Id in `evaluation/error_cases.py`. Pick new ones from `part10/all_cases.csv` if you change the model or the band.
- Packages: pandas, numpy, scikit-learn, scipy, statsmodels, matplotlib. For steps 2 and 3 also torch, transformers, google-genai and requests.
