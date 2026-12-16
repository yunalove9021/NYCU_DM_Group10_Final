# Report package

`report.md` is the report. Everything it uses is in this folder: `inputs/` holds the data, and each `partN/` holds the tables (`.csv`) and figures (`.png`) of one part. The table at the end of `report.md` shows which script makes which folder.

```powershell
cd "D:\Data Mining\NYCU_DM_Group10_Final\results"
python prepare_inputs.py          # only after new BERT predictions or new LLM labels
python bands.py                   # any part can be rerun on its own
python bands.py --inputs my_inputs --out my_results --base roberta
```

- No script here calls the LLM or trains a model. `prepare_inputs.py` lists the commands in the project folder that do.
- `common.py` holds the shared settings: the main band, the 0.5 threshold rule, the folds and the metrics.
- Parts 1 to 8 use held-out training predictions; parts 9 and 10 use the test set, which was scored once. Do not choose bands or models from parts 9 and 10.
- `vinai/bertweet-base` now needs an access request on Hugging Face. If the model is already on the computer, set `HF_HUB_OFFLINE=1` before running `roberta_baseline.py`.
- The tweets quoted in part 10 are listed by Id in `error_cases.py`. Pick new ones from `part10/all_cases.csv` if you change the model or the band.
- Packages: pandas, numpy, scikit-learn, scipy, statsmodels, matplotlib.
