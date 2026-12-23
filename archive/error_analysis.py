"""Error analysis on out-of-fold (CV) predictions: run after experiment.py, gcn.py, roberta_baseline.py.

    python -m archive.error_analysis   # -> test playground/error_cases.csv, test playground/error_overlap.csv

Error = actual - predicted probability (sarcastic = 1). Largest |error| = most confident mistakes.
"""
import pandas as pd

from archive.experiment import OUT, load

X, y, _ = load("train.En")
d = pd.read_csv(OUT / "oof_lr.csv", index_col="Id")
d["LR (Set C)"] = d.pop("Set C")
d["GCN"] = pd.read_csv(OUT / "oof_gcn.csv", index_col="Id").prob
d["RoBERTa"] = pd.read_csv(OUT / "oof_roberta.csv", index_col="Id").prob
models = ["LR (Set C)", "GCN", "RoBERTa"]
feats = ["sent_pos", "sent_neg", "sent_contrast", "dep_contrast_clausal", "cue_question", "cue_emoji", "pos_INTJ"]
d = d.join(X[feats])

rows = []
for m in models:
    err = d.sarcastic - d[m]
    for kind, idx in [("false negative", err[d.sarcastic == 1].nlargest(5).index),
                      ("false positive", err[d.sarcastic == 0].nsmallest(5).index)]:
        for i in idx:
            rows.append({"model": m, "type": kind, "Id": i, "actual": d.sarcastic[i],
                         "pred": round(d.at[i, m], 3), "error": round(err[i], 3),
                         **{o: round(d.at[i, o], 3) for o in models if o != m},
                         **{f: round(float(d.at[i, f]), 3) for f in feats}, "tweet": d.tweet[i]})
pd.DataFrame(rows).to_csv(OUT / "error_cases.csv", index=False)

# Which tweets every model gets wrong (threshold 0.5) -> shared failure patterns
wrong = pd.DataFrame({m: (d[m] > 0.5) != d.sarcastic.astype(bool) for m in models})
overlap = wrong.groupby(list(models)).size().rename("n").reset_index().sort_values("n", ascending=False)
overlap.to_csv(OUT / "error_overlap.csv", index=False)
print(overlap.to_string(index=False))
both = d[wrong.all(axis=1)]
print(f"\nall three wrong: {len(both)} tweets, {both.sarcastic.mean():.0%} of them sarcastic")
print("feature means, all-wrong vs rest:\n", pd.DataFrame({"all_wrong": both[feats].mean(),
                                                         "rest": d.loc[~wrong.all(axis=1), feats].mean()}).round(3))
