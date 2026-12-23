"""Frozen contrastive sentence embedding (SimCSE) + logistic regression, same 5 folds as experiment.py.

    python -m archive.embedding_lr          # -> test playground/cv_folds_simcse.csv, test playground/oof_simcse.csv
    python -m archive.embedding_lr --test   # -> test playground/test_scores_simcse.csv, test playground/test_probs_simcse.csv (once, at the end)

The encoder is never fine-tuned: each tweet -> one 768-d vector (supervised SimCSE, pooler output as in
Gao et al. 2021), then LogisticRegression(class_weight="balanced") on standardised vectors.
experiment.py picks the files up for cv_summary.csv / significance.csv like any other model.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from archive.experiment import FOLDS, OUT
from model.roberta_baseline import DATA, DEV, read, score

MODEL = "princeton-nlp/sup-simcse-roberta-base"


@torch.no_grad()
def encode(texts, name, cache):
    if cache.exists():
        return np.load(cache)
    tok, enc = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(DEV).eval()
    out = [enc(**tok(texts[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt")
               .to(DEV)).pooler_output.cpu().numpy() for i in range(0, len(texts), 64)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, np.concatenate(out))
    return np.load(cache)


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    tag, method = "simcse", f"Embedding: {args.model.split('/')[-1]} + LR"
    if args.model != MODEL:
        tag = args.model.split("/")[-1]
    emb = DATA / "features/embedding"
    x, y = read(DATA / "train/train.En.csv", "tweet")
    E = encode(x, args.model, emb / f"train.En_{tag}.npy")
    if args.test:
        xt, yt = read(DATA / "test/task_A_En_test.csv", "text")
        p = clf().fit(E, y).predict_proba(encode(xt, args.model, emb / f"task_A_En_test_{tag}.npy"))[:, 1]
        s = score(yt, p)
        pd.DataFrame([{"method": method, **s}]).round(3).to_csv(OUT / f"test_scores_{tag}.csv", index=False)
        pd.DataFrame({"prob": p}).to_csv(OUT / f"test_probs_{tag}.csv", index_label="Id")
        print("Task A test:", s)
        return
    rows, oof = [], np.zeros(len(y))
    for k, (tr, va) in enumerate(FOLDS.split(E, y)):
        oof[va] = clf().fit(E[tr], y[tr]).predict_proba(E[va])[:, 1]
        rows.append({"method": method, "fold": k, **score(y[va], oof[va])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"cv_folds_{tag}.csv", index=False)
    pd.DataFrame({"prob": oof}).to_csv(OUT / f"oof_{tag}.csv", index_label="Id")
    print(df[["f1", "pr_auc"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
