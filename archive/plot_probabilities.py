"""Distribution of the fine-tuned models' out-of-fold probabilities, with the F1-tuned thresholds (Task A, train only).

    python -m archive.plot_probabilities   # needs test playground/oof_<model>.csv and the finished llm_cascade.py label cache
    -> test playground/prob_distribution.png, .pdf, .csv    all fine-tuned BERT-type models
    -> test playground/error_distribution.png, .pdf, .csv   BERTweet's and Gemini's errors along BERTweet's probability
    -> test playground/error_rate_0.5.png, .pdf, .csv       error rates of the 4 cascade bases at threshold 0.5, and of Gemini

First figure: up = sarcastic tweets, down = not sarcastic, each as a share of its own class (25% / 75% of train).
Each fold has its own threshold, picked on the other 4 folds (same as everywhere else in the project).
Gemini answers only yes/no and has no probability, so its errors are placed at BERTweet's probability for the tweet.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from archive.experiment import FOLDS, OUT, best_threshold
from model.llm_cascade import BASES, MODEL

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = {"bertweet-base": "BERTweet", "twitter-roberta-base-sentiment-latest": "Sentiment RoBERTa",
          "roberta": "Twitter-RoBERTa", "twitter-roberta-base-irony": "Irony RoBERTa",
          "deberta-v3-base": "DeBERTa-v3", "bert-base-uncased": "BERT-base"}  # best tuned F1 first
BINS = np.linspace(0, 1, 21)
SARC, NOT, INK, MUTED = "#f47230", "#257de0", "#191919", "#666666"
BERT, GEMINI = "#008a17", "#6a4ce2"


def clean(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=.6)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def save(fig, table, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white")
    table.round(3).to_csv(OUT / f"{name}.csv", index=False)
    print(table.round(3).to_string(index=False), "\n")


def gemini(n):
    cache = (OUT / f"llm_labels_train_{MODEL}.jsonl").read_text(encoding="utf-8").splitlines()
    llm = {d["Id"]: d["llm"] for d in map(json.loads, cache)}
    return np.array([llm[i] or 0 for i in range(n)])  # no answer = 0


def error_rates_default(y):
    """Error rate per bin of each base model's own probability: the base at 0.5, and Gemini on the same tweets."""
    g, rows = gemini(len(y)), []
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, tag in zip(axes.flat, [m for m in MODELS if m in BASES]):
        p = pd.read_csv(OUT / f"oof_{tag}.csv", index_col="Id").prob.to_numpy()
        n = np.histogram(p, BINS)[0]
        ax.axvline(.5, color=INK, lw=.9, ls=(0, (4, 2)), zorder=2)
        overall = []
        for m, q, color in (("base model", p > .5, BERT), ("Gemini", g, GEMINI)):
            k = np.histogram(p[q != y], BINS)[0]
            lo, hi = proportion_confint(k, n, method="wilson")
            ax.fill_between(BINS[:-1] + .025, lo, hi, color=color, alpha=.15, lw=0, zorder=1)
            ax.plot(BINS[:-1] + .025, k / n, color=color, lw=2, marker="o", ms=5, mec="white", mew=1, zorder=3)
            overall.append((q != y).mean())
            rows += [{"model": MODELS[tag], "errors_of": m, "bin_start": b, "tweets": nn, "errors": kk,
                      "error_rate": kk / nn, "lo95": l, "hi95": h} for b, nn, kk, l, h in zip(BINS, n, k, lo, hi)]
        ax.set_title(MODELS[tag], loc="left", fontsize=10.5, fontweight="bold", pad=18)
        ax.text(0, 1.03, f"wrong overall: {overall[0]:.1%}, Gemini {overall[1]:.1%}", transform=ax.transAxes,
                color=MUTED, fontsize=8.5)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        clean(ax)
    for ax in axes[1]:
        ax.set_xlabel("the panel's model: predicted probability of sarcasm")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of tweets in the bin that are wrong")
    fig.legend([plt.Line2D([], [], color=BERT, lw=2, marker="o"), plt.Line2D([], [], color=GEMINI, lw=2, marker="o"),
                plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=.25, lw=0),
                plt.Line2D([], [], color=INK, lw=.9, ls=(0, (4, 2)))],
               ["the panel's model", "Gemini, same tweets", "95% interval", "threshold 0.5"],
               loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, pd.DataFrame(rows), "error_rate_0.5")


def errors(y):
    """BERTweet's and Gemini's misses, false alarms and error rate per bin of BERTweet's probability."""
    p = pd.read_csv(OUT / "oof_bertweet-base.csv", index_col="Id").prob.to_numpy()
    t = np.zeros(len(y))
    for tr, va in FOLDS.split(np.zeros(len(y)), y):
        t[va] = best_threshold(y[tr], p[tr])
    pred = {"BERTweet": (p >= t).astype(int), "Gemini": gemini(len(y))}
    count = lambda m: np.histogram(p[m], BINS)[0]
    d = pd.DataFrame({"bin_start": BINS[:-1], "tweets": count(y >= 0), "sarcastic": count(y == 1)})
    for m, q in pred.items():
        d[f"{m}_missed"], d[f"{m}_false_alarms"] = count((y == 1) & (q == 0)), count((y == 0) & (q == 1))
        d[f"{m}_error_rate"] = (d[f"{m}_missed"] + d[f"{m}_false_alarms"]) / d.tweets
        assert d[f"{m}_missed"].sum() + d[f"{m}_false_alarms"].sum() == (q != y).sum()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharex=True)
    panels = [("missed", "Missed sarcasm", "tweets"), ("false_alarms", "False alarms", "tweets"),
              ("error_rate", "Error rate", "share of the tweets in each bin")]
    for ax, (col, title, unit) in zip(axes, panels):
        ax.axvspan(t.min(), t.max(), color="#d9d9d9", lw=0, zorder=1)
        for k, (m, color) in enumerate((("BERTweet", BERT), ("Gemini", GEMINI))):
            v = d[f"{m}_{col}"]
            if col == "error_rate":
                ax.plot(BINS[:-1] + .025, v, color=color, lw=2, marker="o", ms=5, mec="white", mew=1, zorder=3)
            else:
                ax.bar(BINS[:-1] + .014 + .022 * k, v, width=.019, color=color, zorder=3)
        sub = (f"{(pred['BERTweet'] != y).mean():.0%} BERTweet, {(pred['Gemini'] != y).mean():.0%} Gemini overall"
               if col == "error_rate" else f"{d[f'BERTweet_{col}'].sum()} BERTweet, {d[f'Gemini_{col}'].sum()} Gemini")
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", pad=18)
        ax.text(0, 1.03, sub, transform=ax.transAxes, color=MUTED, fontsize=8.5)
        ax.set(xlim=(0, 1), ylim=(0, None), xlabel="BERTweet's predicted probability of sarcasm", ylabel=unit)
        if col == "error_rate":
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        clean(ax)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BERT, GEMINI, "#d9d9d9")],
               ["BERTweet errors", "Gemini errors", "BERTweet's threshold (range over folds)"],
               loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, d, "error_distribution")


def main():
    y = pd.read_csv("data/train.En_after_preprocess.csv").sarcastic.to_numpy()
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "pdf.fonttype": 42})
    errors(y)
    error_rates_default(y)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    rows = []
    for ax, (tag, name) in zip(axes.flat, MODELS.items()):
        p = pd.read_csv(OUT / f"oof_{tag}.csv", index_col="Id").prob.to_numpy()
        assert len(p) == len(y) and not np.isnan(p).any(), tag
        t, per_fold = np.zeros(len(y)), []
        for tr, va in FOLDS.split(np.zeros(len(y)), y):
            t[va] = best_threshold(y[tr], p[tr])
            per_fold.append(t[va][0])
        missed, alarm = (p < t)[y == 1].mean(), (p >= t)[y == 0].mean()
        rows.append({"model": name, **{f"threshold_fold{k}": v for k, v in enumerate(per_fold)},
                     "threshold_mean": np.mean(per_fold), "missed": missed, "false_alarm": alarm,
                     "missed_at_0.5": (p < .5)[y == 1].mean(), "false_alarm_at_0.5": (p >= .5)[y == 0].mean()})
        for c, sign, color in ((1, 1, SARC), (0, -1, NOT)):
            share = np.histogram(p[y == c], BINS)[0] / (y == c).sum() * 100
            ax.bar(BINS[:-1] + .025, sign * share, width=.042, color=color, zorder=2)
        ax.axhline(0, color=MUTED, lw=.8, zorder=3)
        ax.vlines(per_fold, -74, 42, color=INK, lw=.9, ls=(0, (4, 2)), zorder=4)
        ax.set_title(name, loc="left", fontsize=10.5, fontweight="bold", pad=18)
        ax.text(0, 1.03, f"threshold {min(per_fold):.2f}–{max(per_fold):.2f} · {missed:.0%} missed · "
                f"{alarm:.0%} false alarms", transform=ax.transAxes, color=MUTED, fontsize=8)
        ax.set(xlim=(0, 1), ylim=(-74, 42), yticks=[-60, -40, -20, 0, 20, 40])
        ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}%")
        clean(ax)
    for ax in axes[1]:
        ax.set_xlabel("predicted probability of sarcasm")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of each class")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SARC), plt.Rectangle((0, 0), 1, 1, color=NOT),
               plt.Line2D([], [], color=INK, lw=.9, ls=(0, (4, 2)))]
    fig.legend(handles, [f"sarcastic ({(y == 1).sum():,}, up)", f"not sarcastic ({(y == 0).sum():,}, down)",
                         "F1-tuned threshold, one per fold"], loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, pd.DataFrame(rows), "prob_distribution")


if __name__ == "__main__":
    main()
