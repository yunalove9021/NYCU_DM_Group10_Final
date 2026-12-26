"""Training-only checks for the logistic regression feature ablations."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from archive.experiment import FOLDS, SEED, load, pipeline

HERE = Path(__file__).resolve().parent
K_VALUES = (10, 25, 50, 100, 250, 500, 1000)
C_VALUES = (0.01, 0.03, 0.1, 0.3, 1, 3)
# Groups A and C use all of their columns. Group B uses a subset of C.
SETS = {"A": (None,), "B": K_VALUES, "C": (None,)}


def grouped_splits(y, groups, n):
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED)
    for train, valid in cv.split(np.zeros(len(y)), y, groups):
        assert not set(groups[train]).intersection(groups[valid])
        yield train, valid


def evaluate(X, y, tr, va, grid):
    """Fit one vocabulary, scaler and chi-square ranking per training partition."""
    columns = list(X.columns[1:])
    features = pipeline(columns).named_steps["feat"]
    a = features.fit_transform(X.iloc[tr], y[tr]).tocsr()
    b = features.transform(X.iloc[va]).tocsr()
    ranker = SelectKBest(chi2, k="all").fit(a, y[tr])
    for name, k, strength in grid:
        if name == "A":
            keep = slice(None, -len(columns))
        elif name == "B":
            ranker.k = k
            keep = ranker.get_support(indices=True)
        else:
            keep = slice(None)
        model = LogisticRegression(C=strength, class_weight="balanced", max_iter=3000)
        model.fit(a[:, keep], y[tr])
        p = model.predict_proba(b[:, keep])[:, 1]
        yield dict(model=name, k=k, C=strength, f1=f1_score(y[va], p > .5),
                   ap=average_precision_score(y[va], p))


def nested(X, y):
    """Score one setting per feature set on each outer fold, with no test data."""
    groups = X.tweet.str.casefold().str.split().str.join(" ").to_numpy()
    grid = [(name, k, c) for name, ks in SETS.items() for c in C_VALUES for k in ks]
    results = []
    for outer, (tr, va) in enumerate(grouped_splits(y, groups, 5), start=1):
        aps = []
        for inner_tr, inner_va in grouped_splits(y[tr], groups[tr], 4):
            scores = evaluate(X, y, tr[inner_tr], tr[inner_va], grid)
            aps.append([s["ap"] for s in scores])
        means = np.mean(aps, axis=0)
        best = [max((i for i, params in enumerate(grid) if params[0] == name),
                    key=means.__getitem__) for name in SETS]
        for row in evaluate(X, y, tr, va, [grid[i] for i in best]):
            results.append(dict(fold=outer, n_valid=len(va), **row))
        print(f"Grouped nested CV fold {outer}/5 complete", flush=True)
    return pd.DataFrame(results)


def check_original(X, y):
    """Validate the optimized transforms against the original five-fold scores."""
    settings = [("A", None, .3), ("B", 1000, 1), ("C", None, .3)]
    saved = pd.read_csv("test playground/cv_folds.csv")
    for fold, (tr, va) in enumerate(FOLDS.split(X, y)):
        for row in evaluate(X, y, tr, va, settings):
            ref = saved[(saved.fold == fold) & saved.method.str.startswith("Set " + row["model"])]
            assert len(ref) == 1
            np.testing.assert_allclose([row["ap"], row["f1"]], ref[["pr_auc", "f1"]].values[0],
                                       atol=1e-5, rtol=0)


def effects(X, y):
    """Convert each refit to the same input units BEFORE taking percentiles."""
    cols = list(X.columns[1:])

    def fit(x, labels):
        est = pipeline(cols).set_params(clf__C=.3).fit(x, labels)
        scaled = est.named_steps["clf"].coef_[0][-len(cols):]
        scale = est.named_steps["feat"].named_transformers_["eng"].scale_
        return scaled, scaled / scale

    scaled, beta = fit(X, y)
    ref = pd.read_csv("test playground/feature_effects.csv").set_index("feature").loc[cols]
    np.testing.assert_allclose(scaled, ref.coef, atol=.0006, rtol=0)
    samples = []
    for seed in range(200):
        idx = np.random.default_rng(seed).choice(len(y), len(y))
        samples.append(fit(X.iloc[idx], y[idx])[1])
    # A one-count increment, or 0.1 for continuous scores and shares.
    units = np.array([.1 if c.startswith(("sent_", "pos_")) or c == "dep_contrast_rate"
                      else 1.0 for c in cols])
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return pd.DataFrame(dict(feature=cols, step=units, odds_ratio=np.exp(beta * units),
                             lo=np.exp(lo * units), hi=np.exp(hi * units)))


def main():
    X, y, _ = load("train.En")
    assert len(y) == 3467 and y.sum() == 867 and X.shape[1] == 25
    check_original(X, y)
    print("Original five-fold scores verified", flush=True)
    corr = X.iloc[:, 1:].corr()
    corr.to_csv(HERE / "correlations.csv", float_format="%.6f")
    print(corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
          .sort_values(key=abs, ascending=False).head(), flush=True)
    scores = nested(X, y)
    scores.to_csv(HERE / "nested.csv", index=False, float_format="%.8f")
    print(scores.groupby("model")[["f1", "ap"]].agg(["mean", "std"]), flush=True)
    table = effects(X, y)
    table.to_csv(HERE / "effects.csv", index=False, float_format="%.8f")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
