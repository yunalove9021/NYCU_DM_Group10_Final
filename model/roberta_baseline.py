"""Strong baseline: fine-tune a pretrained encoder on the raw tweet (Task A), same 5 folds as every other script.

    python -m model.roberta_baseline                          # RoBERTa, 5-fold CV -> test playground/cv_folds_roberta.csv
    python -m model.roberta_baseline --model bert-base-uncased  # other encoder -> test playground/cv_folds_bert-base-uncased.csv
    python -m model.roberta_baseline --model cardiffnlp/twitter-roberta-base-irony  # intermediate-task transfer
    python -m model.roberta_baseline --test                   # train on all train, score Task A test ONCE
    python -m model.roberta_baseline --model vinai/bertweet-base --strip  # cue ablation: drop "?" and oh/wow/... first
    python -m model.roberta_baseline --model vinai/bertweet-base --test --strip-test  # train as usual, score test with and without cues
    python -m model.roberta_baseline --time cardiffnlp/twitter-roberta-base vinai/bertweet-base  # inference speed only
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils.common import CUE, DATA as DATA_DIR, FOLDS, RAW as OUT, SEED

DATA = DATA_DIR / "iSarcasmEval-main"

# ponytail: one seed, fixed epochs, no early stopping; average 3-5 seeds for the final table.
MODEL, LR, EPOCHS, BATCH, MAX_LEN = "cardiffnlp/twitter-roberta-base", 2e-5, 4, 32, 128
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def read(path, col, strip=False):
    d = pd.read_csv(path).dropna(subset=[col])
    x = d[col].astype(str)
    if strip:
        x = x.str.replace(CUE, "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    return x.tolist(), d["sarcastic"].to_numpy()


def train_predict(tok, tr_x, tr_y, te_x, model_name=MODEL):
    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, dtype=torch.float32,
                                                               ignore_mismatched_sizes=True).to(DEV)  # 3-label heads
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    w = torch.tensor(len(tr_y) / (2 * np.bincount(tr_y)), dtype=torch.float, device=DEV)  # = class_weight="balanced"
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    enc = lambda xs: tok(xs, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEV)
    rng = np.random.default_rng(SEED)
    model.train()
    for _ in range(EPOCHS):
        for b in np.array_split(rng.permutation(len(tr_x)), len(tr_x) // BATCH):
            loss = loss_fn(model(**enc([tr_x[i] for i in b])).logits, torch.tensor(tr_y[b], device=DEV))
            loss.backward(); opt.step(); opt.zero_grad()
    model.eval(); probs = []
    with torch.no_grad():
        for i in range(0, len(te_x), 64):
            probs.append(model(**enc(te_x[i:i + 64])).logits.softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def time_inference(models, xs, reps=3):
    """Seconds to score every tweet in xs (batch 64, same code path as train_predict's prediction loop).
    Fine-tuning changes weights, not compute, so the pretrained checkpoint times the same as the trained model."""
    import time
    rows = []
    for m in models:
        tok = AutoTokenizer.from_pretrained(m)
        model = AutoModelForSequenceClassification.from_pretrained(m, num_labels=2, dtype=torch.float32,
                                                                   ignore_mismatched_sizes=True).to(DEV).eval()
        enc = lambda b: tok(b, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEV)
        secs = []
        with torch.no_grad():
            for r in range(reps + 1):  # first pass is warm-up (CUDA kernels, caches), not counted
                t0 = time.perf_counter()
                for i in range(0, len(xs), 64):
                    model(**enc(xs[i:i + 64])).logits.softmax(-1)[:, 1].cpu()
                if r:
                    secs.append(time.perf_counter() - t0)
        s = float(np.median(secs))
        rows.append({"model": m, "device": torch.cuda.get_device_name() if DEV == "cuda" else "cpu",
                     "tweets": len(xs), "seconds": round(s, 3), "ms_per_tweet": round(1000 * s / len(xs), 3)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "inference_time.csv", index=False)


def score(y, p):
    return {"f1": f1_score(y, p > 0.5), "pr_auc": average_precision_score(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--model", default=MODEL, help="any Hugging Face encoder")
    ap.add_argument("--strip", action="store_true", help="remove CUE from train and test; files get suffix _nocue")
    ap.add_argument("--strip-test", action="store_true", help="with --test: train on raw text, score test raw and without CUE")
    ap.add_argument("--time", nargs="+", metavar="MODEL", help="only time the prediction pass over train for these")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.time:
        return time_inference(args.time, read(DATA / "train/train.En.csv", "tweet")[0])
    m = args.model
    tag = ("roberta" if m == MODEL else m.split("/")[-1]) + ("_nocue" if args.strip else "")  # default keeps old names
    tok = AutoTokenizer.from_pretrained(m)
    x, y = read(DATA / "train/train.En.csv", "tweet", args.strip)
    if args.test:
        xt, yt = read(DATA / "test/task_A_En_test.csv", "text", args.strip)
        if args.strip_test:
            xs = read(DATA / "test/task_A_En_test.csv", "text", True)[0]
            p = train_predict(tok, x, y, xt + xs, m)
            pd.DataFrame({"prob": p[:len(xt)], "prob_nocue": p[len(xt):]}).to_csv(OUT / f"test_probs_{tag}_cue_removed_at_test.csv", index_label="Id")
            print("raw:", score(yt, p[:len(xt)]), "cues removed:", score(yt, p[len(xt):]))
            return
        p = train_predict(tok, x, y, xt, m)
        s = score(yt, p)
        pd.DataFrame([{"method": f"Strong: {m}", **s}]).round(3).to_csv(OUT / f"test_scores_{tag}.csv", index=False)
        pd.DataFrame({"prob": p}).to_csv(OUT / f"test_probs_{tag}.csv", index_label="Id")  # for stacking
        print("Task A test:", s)
        return
    rows, oof = [], np.zeros(len(y))  # out-of-fold probabilities for error analysis
    for k, (tr, va) in enumerate(FOLDS.split(x, y)):  # identical folds for every model
        p = train_predict(tok, [x[i] for i in tr], y[tr], [x[i] for i in va], m)
        oof[va] = p
        rows.append({"method": f"Strong: {m}", "fold": k, **score(y[va], p)})
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"cv_folds_{tag}.csv", index=False)
    pd.DataFrame({"prob": oof}).to_csv(OUT / f"oof_{tag}.csv", index_label="Id")
    print(df[["f1", "pr_auc"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
