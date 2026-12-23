"""Training sarcasm ratio ("contamination rate") vs performance, Set C logistic regression, same 5 folds.

    python -m archive.ratio_experiment   # -> test playground/ratio_curve.csv, test playground/ratio_curve.png

Train has 25% sarcastic tweets, the Task A test set 14%. Per fold, the TRAINING part is downsampled to a target
sarcastic ratio r (drop negatives to raise r, positives to lower it; no duplication). Each r is trained
  - with class_weight="balanced" (as in experiment.py) and without weighting,
and scored on the untouched validation fold twice:
  - natural prior (25% sarcastic) and test-like prior (positives downsampled to 14%).
Thresholds: f1 = 0.5; f1_tuned = F1-optimal threshold from a 3-fold inner CV on the resampled training part only.
"""
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from archive.experiment import FOLDS, OUT, SEED, best_threshold, load, pipeline

RATIOS = [0.05, 0.10, 0.14, 0.20, 0.25, 0.33, 0.40, 0.50]
TEST_PRIOR = 0.14


def resample(idx, y, r, rng):
    """Downsample idx to sarcastic ratio r without duplicating anything."""
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    if r < len(pos) / len(idx):
        pos = rng.choice(pos, round(r / (1 - r) * len(neg)), replace=False)
    else:
        neg = rng.choice(neg, round((1 - r) / r * len(pos)), replace=False)
    return np.concatenate([pos, neg])


def main():
    X, y, _ = load("train.En")
    eng = [c for c in X.columns if c != "tweet"]
    rng = np.random.default_rng(SEED)
    rows = []
    for k, (tr, va) in enumerate(FOLDS.split(X, y)):
        va_test = resample(va, y, TEST_PRIOR, rng)  # same test-like validation set for every r
        for r in RATIOS:
            sub = resample(tr, y, r, rng)
            for weight in ["balanced", None]:
                est = pipeline(eng)
                est.set_params(clf__class_weight=weight)
                inner = cross_val_predict(est, X.iloc[sub], y[sub], method="predict_proba",
                                          cv=StratifiedKFold(3, shuffle=True, random_state=SEED))[:, 1]
                t = best_threshold(y[sub], inner)
                est.fit(X.iloc[sub], y[sub])
                for prior, v in [("natural 0.25", va), (f"test-like {TEST_PRIOR}", va_test)]:
                    p = est.predict_proba(X.iloc[v])[:, 1]
                    rows.append({"fold": k, "train_ratio": r, "n_train": len(sub), "class_weight": str(weight),
                                 "eval_prior": prior, "threshold": t, "f1": f1_score(y[v], p >= 0.5),
                                 "f1_tuned": f1_score(y[v], p >= t), "pr_auc": average_precision_score(y[v], p)})
        print("fold", k, "done")
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "ratio_folds.csv", index=False)
    s = df.groupby(["class_weight", "eval_prior", "train_ratio"])[["n_train", "threshold", "f1", "f1_tuned", "pr_auc"]]
    s = s.mean().round(3)
    s.to_csv(OUT / "ratio_curve.csv")
    print(s.to_string())

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
    for ax, metric in zip(axes, ["f1", "f1_tuned", "pr_auc"]):
        for (w, prior), g in s.reset_index().groupby(["class_weight", "eval_prior"]):
            ax.plot(g.train_ratio, g[metric], marker="o", ms=3, ls="-" if w == "balanced" else "--",
                    label=f"{'balanced' if w == 'balanced' else 'unweighted'}, eval {prior}")
        ax.axvline(0.25, color="grey", lw=0.6)
        ax.set_title(metric)
        ax.set_xlabel("sarcastic share of training data")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "ratio_curve.png", dpi=200)


if __name__ == "__main__":
    main()
