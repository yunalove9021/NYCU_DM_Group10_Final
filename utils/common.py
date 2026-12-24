"""Shared by every report script: reading inputs/, metrics, the BERT + LLM rule, band search and figure style.

Every part script takes the same options, so a part can be rerun on other files:
    python -m evaluation.bands [--inputs DIR] [--out DIR] [--base MODEL]
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"  # the report, its inputs/ and one partN/ folder per part
DATA = ROOT / "data"
RAW = ROOT / "test playground"  # outputs of roberta_baseline.py and llm_cascade.py; prepare_inputs.py reads them
SEED = 42
FOLDS = StratifiedKFold(5, shuffle=True, random_state=SEED)  # same folds the BERT models were trained on
BOOT = 2000
BASE = "bertweet-base"
BAND = (0.05, 0.95)  # the main BERT + LLM setting of the report: fixed by hand, not searched
NAMES = {"bert-base-uncased": "BERT-base", "bertweet-base": "BERTweet",
         "twitter-roberta-base-irony": "Irony RoBERTa", "twitter-roberta-base-sentiment-latest": "Sentiment RoBERTa",
         "roberta": "Twitter-RoBERTa", "deberta-v3-base": "DeBERTa-v3"}
MAIN = list(NAMES)[:4]  # the BERT models of parts 1 and 2; the other two are only candidates in part 6
LLM = "Gemini 3.5 Flash-Lite"
JEV = "jev-1.14.0"  # decision model of parts 1 and 4: the version jev-latest pointed to (Dec 2026), free on jevmodel.org
# "?" and interjections, more common in sarcastic tweets (37% vs 23% sarcastic in train); removed by the cue ablation of part 10
CUE = r"(?i)\?|\b(?:oh+|wow+|ah+|aw+|ha(?:ha)+|yay|yeah|lol|lmao|omg|ugh)\b"
GRID = [0, .01, .02, .05, .08, .1, .12, .15, .2, .25, .3, .35, .4, .45, .5, .6, .7, .8, .9, .95, .98, .99, 1]
BERT_C, LLM_C, MIX_C, INK, MUTED = "#008a17", "#6a4ce2", "#f47230", "#191919", "#666666"


class Part:
    """Options + data of one part. y = gold, p = the base BERT's out-of-fold probability, llm = 0/1/NaN per tweet."""

    def __init__(self, name):
        ap = argparse.ArgumentParser()
        ap.add_argument("--inputs", type=Path, default=RESULTS / "inputs")
        ap.add_argument("--out", type=Path, default=RESULTS / name)
        ap.add_argument("--base", default=BASE, help="column of bert_probs_train.csv")
        a = ap.parse_args()
        self.inputs, self.out, self.base = a.inputs, a.out, a.base
        self.out.mkdir(parents=True, exist_ok=True)
        self.train = pd.read_csv(self.inputs / "train.csv", index_col="Id")
        self.probs = pd.read_csv(self.inputs / "bert_probs_train.csv", index_col="Id")
        self.calls = pd.read_csv(self.inputs / "llm_labels_train.csv", index_col="Id")
        assert self.train.index.equals(self.probs.index) and self.train.index.equals(self.calls.index)
        self.y = self.train.sarcastic.to_numpy()
        self.p, self.llm = self.probs[self.base].to_numpy(), self.calls.llm.to_numpy(float)
        self.solo = alone(self.llm)
        self.split = list(FOLDS.split(np.zeros(len(self.y)), self.y))

    def folds(self, pred, score=None):
        """Mean over the 5 folds of every metric (what all tables of the report show)."""
        return self.per_fold(pred, score).mean()

    def per_fold(self, pred, score=None):
        return pd.DataFrame([metrics(self.y[v], pred[v], None if score is None else score[v]) for _, v in self.split])

    def full(self, pred, score=None):
        """folds() plus, for F1 and F2, the std between the folds and the 95% interval of boot_ci."""
        f = self.per_fold(pred, score)
        return {**f.mean(), "f1_std": f.f1.std(), "f2_std": f.f2.std(), **boot_ci(self.y, pred)}

    def table(self, rows, name, show=True):
        d = pd.DataFrame(rows)
        d.round(4).to_csv(self.out / f"{name}.csv", index=False)
        if show:
            print(f"\n{name}\n{d.round(3).to_string(index=False)}")
        return d

    def figure(self, fig, name):
        fig.savefig(self.out / f"{name}.png", dpi=200, facecolor="white")
        plt.close(fig)


def alone(llm):
    return (llm == 1).astype(int)  # no answer = not sarcastic


def metrics(y, pred, score=None):
    tp, fp, fn = ((y == 1) & (pred == 1)).sum(), ((y == 0) & (pred == 1)).sum(), ((y == 1) & (pred == 0)).sum()
    f = lambda b: (1 + b * b) * tp / max((1 + b * b) * tp + b * b * fn + fp, 1)  # F2: recall counts more than precision
    m = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": f(1), "f2": f(2),
         "error_rate": (fp + fn) / len(y)}
    if score is not None:
        m["pr_auc"] = average_precision_score(y, score)
    return m


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    return th[(2 * pr * rc / np.maximum(pr + rc, 1e-12))[:-1].argmax()]


def in_band(p, lo, hi):
    return (p >= lo) & (p <= hi)


def combine(p, llm, lo, hi, t=.5):
    """BERT + LLM: the LLM decides tweets with lo <= p <= hi; BERT (p > t) all others and any the LLM left unanswered."""
    return np.where(in_band(p, lo, hi) & ~np.isnan(llm), llm == 1, p > t).astype(int)


def centred_band(p, budget):
    """Widest [0.5 - h, 0.5 + h] (h in steps of 0.01) that sends at most `budget` of the tweets. Uses no labels."""
    half = max(h for h in range(51) if in_band(p, (50 - h) / 100, (50 + h) / 100).mean() <= budget)
    return (50 - half) / 100, (50 + half) / 100


def search_band(y, p, llm, budget=1., metric="f1"):
    """Band from GRID x GRID with the best metric among those sending at most `budget` of the tweets."""
    ok = [(lo, hi) for lo in GRID for hi in GRID if lo < hi and in_band(p, lo, hi).mean() <= budget]
    return max(ok, key=lambda b: metrics(y, combine(p, llm, *b))[metric])


def held_out(part, choose):
    """Pick the band on 4 folds with choose(train_idx), apply it to the 5th -> (predictions, sent mask, 5 bands)."""
    pred, sent, bands = np.zeros(len(part.y), int), np.zeros(len(part.y), bool), []
    for tr, va in part.split:
        b = choose(tr)
        bands.append(b)
        pred[va], sent[va] = combine(part.p, part.llm, *b)[va], in_band(part.p, *b)[va]
    return pred, sent, bands


def boot_diff(y, a, b, metric="f1"):
    """Paired bootstrap over tweets: 95% interval of metric(a) - metric(b)."""
    beta2 = {"f1": 1, "f2": 4}[metric]
    i = np.random.default_rng(0).integers(0, len(y), (BOOT, len(y)))
    yb = y[i]

    def f(q):
        q = q[i]
        return (1 + beta2) * (yb & q).sum(1) / (beta2 * yb.sum(1) + q.sum(1))
    return np.quantile(f(a) - f(b), [.025, .975])


def boot_ci(y, pred):
    """95% bootstrap interval of F1 and F2 over tweets. "Always not sarcastic" scores 0, so the difference is the score."""
    return {f"{k}_ci_{e}": v for k in ("f1", "f2") for e, v in zip(("lo", "hi"), boot_diff(y, pred, np.zeros_like(pred), k))}


def style():
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED})


def clean(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=.6)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def title(ax, head, sub):
    ax.set_title(head, loc="left", fontsize=10.5, fontweight="bold", pad=18)
    ax.text(0, 1.03, sub, transform=ax.transAxes, color=MUTED, fontsize=8.5)
