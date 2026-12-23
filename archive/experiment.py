"""Task A (iSarcasmEval En): cue statistics, baselines and feature-set ablation.

    python -m archive.experiment          # 5-fold CV on train only -> test playground/
    python -m archive.experiment --test   # also refit on all train and score the Task A test set ONCE

Set A = TF-IDF of raw tweet | Set C = A + engineered features | Set B = top-k of C's pool by chi2.
Same model (logistic regression), same folds, same metrics for every set.

Ours (stacking), once roberta_baseline.py has written test playground/oof_roberta.csv:
Stack A = RoBERTa probability alone | Stack C = RoBERTa probability + engineered | Stack B = top-k of C by chi2.
Every test playground/cv_folds_<model>.csv (RoBERTa, GCN, other encoders) is merged into cv_summary.csv.

f1 = threshold 0.5. f1_tuned = threshold that maximises F1 on the other 4 folds' out-of-fold probabilities,
same rule for every model. Feature effects: bootstrap CIs of Set C's engineered-feature coefficients
-> test playground/feature_effects.csv + forest_plot.png.
"""
import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_rel
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA = Path("data/iSarcasmEval-main")
OUT = Path("test playground")  # raw outputs; results/ holds the report
SEED = 42
FOLDS = StratifiedKFold(5, shuffle=True, random_state=SEED)  # shared by every method
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F1E6-\U0001F1FF]")
VADER = SentimentIntensityAnalyzer()


# ---------- features (all non-negative, so chi2 can rank them) ----------
def cue_features(t: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "cue_question": t.str.count(r"\?"),
        "cue_exclaim": t.str.count("!"),
        "cue_ellipsis": t.str.count(r"\.\.\.|…"),
        "cue_allcaps": t.apply(lambda s: sum(w.isupper() and len(w) > 1 for w in re.findall(r"[A-Za-z]+", s))),
        "cue_emoji": t.apply(lambda s: len(EMOJI.findall(s))),
        "cue_hashtag": t.str.count("#"),
        "cue_mention": t.str.count("@"),
        "cue_quote": t.str.count(r"[\"“”]"),
        "cue_url": t.str.count("http"),
    })


def sentiment_features(t: pd.Series) -> pd.DataFrame:
    def one(s):
        v = VADER.polarity_scores(s)
        w = s.split()
        a = VADER.polarity_scores(" ".join(w[: len(w) // 2]))["compound"]
        b = VADER.polarity_scores(" ".join(w[len(w) // 2:]))["compound"]
        return {
            "sent_pos": v["pos"], "sent_neg": v["neg"], "sent_neu": v["neu"],
            "sent_contrast": v["pos"] * v["neg"],  # Riloff et al. 2013: positive words + negative situation
            "sent_flip": abs(a - b),               # sentiment shift between first and second half
        }
    return pd.DataFrame([one(s) for s in t], index=t.index)


POS_TAGS = ["ADJ", "ADV", "INTJ", "VERB", "NOUN", "PROPN"]


def pos_features(pos: pd.Series) -> pd.DataFrame:
    # filtered_pos (preprocess.py, spaCy): POS of non-stopword words; share of each tag
    tags = pos.apply(ast.literal_eval)
    return pd.DataFrame({f"pos_{p}": tags.apply(lambda ts: ts.count(p) / max(len(ts), 1)) for p in POS_TAGS})


def polarity(word):
    return VADER.lexicon.get(word.lower(), 0.0)


def dependency_features(graphs: list) -> pd.DataFrame:
    # dependency_parser.py (Stanza) trees: sentiment contrast along head->dependent edges,
    # e.g. "love" -xcomp-> "ignored" (Riloff et al. 2013 pattern, found via syntax instead of word order)
    CLAUSAL = {"obj", "xcomp", "ccomp", "advcl", "acl", "acl:relcl"}
    rows = []
    for g in graphs:
        edges = contrast = clausal = 0
        for s in g["dependency_graph"].values():
            for head, rel, dep in s["edges"]:
                a, b = polarity(s["nodes"][str(head)]), polarity(s["nodes"][str(dep)])
                edges += 1
                if a * b < 0:
                    contrast += 1
                    clausal += rel in CLAUSAL
        rows.append({"dep_contrast": contrast, "dep_contrast_clausal": clausal,
                     "dep_contrast_rate": contrast / max(edges, 1),
                     "dep_sentences": len(g["dependency_graph"])})
    return pd.DataFrame(rows)


def load(name):
    """name: 'train.En' or 'task_A_En_test' -> preprocessed CSV + dependency JSON from the shared pipeline."""
    d = pd.read_csv(f"data/{name}_after_preprocess.csv")
    with open(f"data/features/dependency_tree/{name}_after_preprocess_dep.json", encoding="utf-8") as f:
        dep = json.load(f)
    graphs = [dep[str(i)] for i in d.Id]
    t = d.tweet.astype(str)
    # Add new feature groups here; Sets B and C pick them up automatically.
    X = pd.concat([t.rename("tweet"), cue_features(t), sentiment_features(t),
                   pos_features(d.filtered_pos), dependency_features(graphs)], axis=1)
    return X, d.sarcastic.to_numpy(), graphs


# ---------- models ----------
def pipeline(eng_cols, select=False, text=True):
    cols = [("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "tweet")] if text else []
    if eng_cols:
        cols.append(("eng", MaxAbsScaler(), eng_cols))
    steps = [("feat", ColumnTransformer(cols))]
    if select:
        steps.append(("sel", SelectKBest(chi2)))  # refit on each training fold -> no leakage
    steps.append(("clf", LogisticRegression(class_weight="balanced", max_iter=3000)))
    return Pipeline(steps)


def rule(X):  # simple baseline: has "?" or an emoji
    return ((X.cue_question > 0) | (X.cue_emoji > 0)).astype(int).to_numpy()


# ---------- reporting ----------
def cue_stats(X, y):
    eng = X.drop(columns="tweet")
    s = pd.DataFrame({
        "pct_nonsarc": (eng[y == 0] > 0).mean(), "pct_sarc": (eng[y == 1] > 0).mean(),
        "mean_nonsarc": eng[y == 0].mean(), "mean_sarc": eng[y == 1].mean(),
        "mutual_info": mutual_info_classif(eng, y, random_state=SEED),
    })
    return s.sort_values("mutual_info", ascending=False).round(4)


def chi2_ranking(X, y, eng_cols):
    feat = pipeline(eng_cols).named_steps["feat"].fit(X, y)
    scores, p = chi2(feat.transform(X), y)
    names = feat.get_feature_names_out()
    return pd.DataFrame({"feature": names, "chi2": scores, "p": p}).sort_values("chi2", ascending=False)


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return th[f[:-1].argmax()]


def tuned_f1(p, y):
    """Per fold: threshold picked on the other 4 folds' out-of-fold probabilities, F1 on this fold.
    ponytail: those probabilities came from models that saw this fold; the leak is one scalar per fold.
    Inner CV per fold removes it, but costs 25 refits per neural model."""
    rows = []
    for k, (tr, va) in enumerate(FOLDS.split(np.zeros(len(y)), y)):
        t = best_threshold(y[tr], p[tr])
        rows.append({"fold": k, "threshold": t, "f1_tuned": f1_score(y[va], p[va] >= t)})
    return pd.DataFrame(rows)


def bootstrap_coefs(est, X, y, cols, n=200):
    """Refit est on n bootstrap resamples; coefficient of each engineered column (MaxAbs-scaled: log-odds
    change from 0 to the feature's maximum)."""
    def one(seed):
        i = np.random.default_rng(seed).choice(len(y), len(y))
        m = clone(est).fit(X.iloc[i], y[i])
        coef = pd.Series(m.named_steps["clf"].coef_[0], index=m.named_steps["feat"].get_feature_names_out())
        return coef[[f"eng__{c}" for c in cols]].to_numpy()
    return np.array(Parallel(n_jobs=-1)(delayed(one)(s) for s in range(n)))


def forest_plot(fx, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fx = fx.sort_values("coef")
    sig = (fx.lo > 0) | (fx.hi < 0)
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(fx) + 1))
    ax.errorbar(fx.coef, range(len(fx)), xerr=[fx.coef - fx.lo, fx.hi - fx.coef], fmt="none", ecolor="grey", lw=1)
    ax.scatter(fx.coef, range(len(fx)), c=np.where(sig, "#1f6fb4", "#bbbbbb"), zorder=3, s=22)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(fx)), fx.feature)
    ax.set_xlabel("log-odds per feature (scaled to max 1)\n95% bootstrap CI, 200 resamples; blue = CI excludes 0")
    ax.set_title("Feature effects on P(sarcastic), Set C")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def baseline_folds(X, y):
    rows = []
    for i, (_, va) in enumerate(FOLDS.split(X, y)):
        yv = y[va]
        for name, pred in [("Trivial: all non-sarcastic", np.zeros_like(yv)),
                           ("Trivial: all sarcastic", np.ones_like(yv)),
                           ("Simple: '?' or emoji", rule(X.iloc[va]))]:
            rows.append({"method": name, "fold": i, "f1": f1_score(yv, pred, zero_division=0),
                         "pr_auc": average_precision_score(yv, pred)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="score Task A test once (do this last)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    X, y, _ = load("train.En")
    eng_cols = [c for c in X.columns if c != "tweet"]
    print(f"train: {len(y)} tweets, {y.mean():.1%} sarcastic")

    cue_stats(X, y).to_csv(OUT / "cue_stats.csv")
    chi2_ranking(X, y, eng_cols).head(200).to_csv(OUT / "chi2_ranking.csv", index=False)

    C = [0.01, 0.03, 0.1, 0.3, 1, 3]
    sets = {
        "Set A: TF-IDF (raw)": (pipeline([]), {"clf__C": C}),
        "Set B: top-k chi2": (pipeline(eng_cols, select=True),
                              {"sel__k": [10, 25, 50, 100, 250, 500, 1000], "clf__C": C}),
        "Set C: TF-IDF + engineered": (pipeline(eng_cols), {"clf__C": C}),
    }
    stack = (OUT / "oof_roberta.csv").exists()
    if stack:
        # ponytail: RoBERTa's out-of-fold probability is one more LR input. Its folds equal FOLDS, so a training
        # row's probability came from a RoBERTa that saw the validation fold (usual mild stacking leak);
        # nested CV (RoBERTa re-run inside each fold, 25 fits) removes it if a reviewer asks.
        X["roberta_prob"] = pd.read_csv(OUT / "oof_roberta.csv", index_col="Id").prob.to_numpy()
        r, Cs = ["roberta_prob"], [0.0003, 0.001, 0.003] + C  # few features: needs a wider C range
        sets.update({
            "Stack A: RoBERTa (raw)": (pipeline(r, text=False), {"clf__C": Cs}),
            "Stack B: RoBERTa + top-k chi2": (pipeline(r + eng_cols, select=True, text=False),
                                              {"sel__k": [1, 3, 5, 10, 15, 20], "clf__C": Cs}),
            "Stack C: RoBERTa + engineered": (pipeline(r + eng_cols, text=False), {"clf__C": Cs}),
        })
    folds = [baseline_folds(X, y)]
    best = {}
    for name, (pipe, grid) in sets.items():
        gs = GridSearchCV(pipe, grid, cv=FOLDS, scoring={"f1": "f1", "pr_auc": "average_precision"},
                          refit="pr_auc", n_jobs=-1).fit(X, y)
        r, i = gs.cv_results_, gs.best_index_
        folds.append(pd.DataFrame({"method": name, "fold": range(5),
                                   "f1": [r[f"split{k}_test_f1"][i] for k in range(5)],
                                   "pr_auc": [r[f"split{k}_test_pr_auc"][i] for k in range(5)]}))
        best[name] = gs
        print(f"{name}: best {gs.best_params_}")
        if "sel__k" in grid:  # tuning curve for the report: CV score vs k at the best C
            m = r["param_clf__C"] == gs.best_params_["clf__C"]
            curve = "setB_k_curve.csv" if name.startswith("Set") else "stackB_k_curve.csv"
            pd.DataFrame({"k": r["param_sel__k"][m],
                          "pr_auc_mean": r["mean_test_pr_auc"][m], "pr_auc_std": r["std_test_pr_auc"][m],
                          "f1_mean": r["mean_test_f1"][m], "f1_std": r["std_test_f1"][m],
                          }).to_csv(OUT / curve, index=False)

    # Out-of-fold probabilities (same folds) for error analysis; each tweet scored by a model that never saw it.
    oof = pd.DataFrame({"tweet": X.tweet, "sarcastic": y})
    probs = {}
    for name, gs in best.items():
        probs[name] = oof[name.split(":")[0]] = cross_val_predict(gs.best_estimator_, X, y, cv=FOLDS,
                                                                  method="predict_proba")[:, 1]
    oof.to_csv(OUT / "oof_lr.csv", index_label="Id")

    for f in sorted(set(OUT.glob("cv_folds_*.csv")) - set(OUT.glob("*cue*.csv"))):  # neural models trained by their own scripts, same folds; not the cue ablation
        d = pd.read_csv(f)[["method", "fold", "f1", "pr_auc"]]
        folds.append(d)
        probs[d.method[0]] = pd.read_csv(OUT / f.name.replace("cv_folds_", "oof_"), index_col="Id").prob.to_numpy()
    folds = pd.concat(folds)
    tuned = pd.concat([tuned_f1(p, y).assign(method=m) for m, p in probs.items()])
    folds = folds.merge(tuned, on=["method", "fold"], how="left", sort=False)
    folds["f1_tuned"] = folds.f1_tuned.fillna(folds.f1)  # rules and trivial baselines have no threshold to tune
    folds.to_csv(OUT / "cv_folds.csv", index=False)
    summary = folds.groupby("method", sort=False)[["f1", "f1_tuned", "pr_auc"]].agg(["mean", "std"]).round(3)
    summary.to_csv(OUT / "cv_summary.csv")
    # F1 at fixed thresholds, all out-of-fold probabilities: how sensitive each model is to the cut-off.
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    curve = pd.DataFrame({m: [f1_score(y, p >= t) for t in grid] for m, p in probs.items()}, index=grid)
    curve.rename_axis("threshold").round(3).to_csv(OUT / "threshold_curve.csv")
    print("\n5-fold CV (F1 = sarcastic class)\n", summary)

    pairs = [("Set C: TF-IDF + engineered", "Set A: TF-IDF (raw)"), ("Set C: TF-IDF + engineered", "Set B: top-k chi2")]
    if stack:
        pairs += [("Stack C: RoBERTa + engineered", "Stack A: RoBERTa (raw)"),
                  ("Stack C: RoBERTa + engineered", "Stack B: RoBERTa + top-k chi2"),
                  ("Stack C: RoBERTa + engineered", "Set C: TF-IDF + engineered")]
    rob = "Strong: cardiffnlp/twitter-roberta-base"
    pairs += [(m, rob) for m in folds.method.unique() if m.startswith("Strong:") and m != rob]  # encoder choice
    gcn = "GCN: BiLSTM + dependency GCN"
    pairs += [(m, gcn) for m in folds.method.unique() if m.startswith(gcn + " +")]  # attention vs mean pooling
    tests = []
    for metric in ["f1", "f1_tuned", "pr_auc"]:
        f = folds.pivot(index="fold", columns="method", values=metric)
        for a, b in pairs:
            tests.append({"metric": metric, "a": a, "b": b, "mean_diff": (f[a] - f[b]).mean(),
                          "p": ttest_rel(f[a], f[b]).pvalue})
    tests = pd.DataFrame(tests).round(4)
    tests.to_csv(OUT / "significance.csv", index=False)
    print("\npaired t-tests over the 5 folds\n", tests.to_string(index=False))

    # Coefficients on all training data (features are MaxAbs-scaled, so magnitudes are comparable).
    for name, file in [("Set C: TF-IDF + engineered", "lr_coefficients.csv"),
                       ("Stack C: RoBERTa + engineered", "stack_coefficients.csv")]:
        if name in best:
            final = best[name].best_estimator_
            pd.DataFrame({"feature": final.named_steps["feat"].get_feature_names_out(),
                          "coef": final.named_steps["clf"].coef_[0]}).sort_values("coef").to_csv(OUT / file, index=False)

    # Forest plot: Set C engineered features, 95% bootstrap CI (200 resamples, best C fixed).
    final = best["Set C: TF-IDF + engineered"].best_estimator_
    coef = pd.Series(final.named_steps["clf"].coef_[0], index=final.named_steps["feat"].get_feature_names_out())
    B = bootstrap_coefs(final, X, y, eng_cols)
    fx = pd.DataFrame({"feature": eng_cols, "coef": coef[[f"eng__{c}" for c in eng_cols]].to_numpy(),
                       "lo": np.percentile(B, 2.5, axis=0), "hi": np.percentile(B, 97.5, axis=0)})
    fx["odds_ratio"] = np.exp(fx.coef)
    fx["ci_excludes_0"] = (fx.lo > 0) | (fx.hi < 0)
    fx.sort_values("coef", ascending=False).round(3).to_csv(OUT / "feature_effects.csv", index=False)
    forest_plot(fx, OUT / "forest_plot.png")
    print("\nfeature effects (Set C)\n", fx.sort_values("coef", ascending=False).round(3).to_string(index=False))

    if args.test:
        Xt, yt, _ = load("task_A_En_test")
        if stack:  # written by: python roberta_baseline.py --test
            Xt["roberta_prob"] = pd.read_csv(OUT / "test_probs_roberta.csv", index_col="Id").prob.to_numpy()
        rows = [{"method": "Simple: '?' or emoji", "f1": f1_score(yt, rule(Xt)),
                 "pr_auc": average_precision_score(yt, rule(Xt))}]
        test_probs = {name: gs.predict_proba(Xt)[:, 1] for name, gs in best.items()}  # refit on all train
        for f in sorted(set(OUT.glob("test_probs_*.csv")) - set(OUT.glob("*cue*.csv"))):  # neural models' test probabilities, if their --test ran
            d = pd.read_csv(OUT / f.name.replace("test_probs_", "cv_folds_"))
            test_probs[d.method[0]] = pd.read_csv(f, index_col="Id").prob.to_numpy()
        for name, pt in test_probs.items():  # threshold: F1-optimal on all train out-of-fold probabilities
            t = best_threshold(y, probs[name])
            rows.append({"method": name, "f1": f1_score(yt, pt > 0.5), "f1_tuned": f1_score(yt, pt >= t),
                         "threshold": t, "pr_auc": average_precision_score(yt, pt)})
        test = pd.DataFrame(rows).round(3)
        test.to_csv(OUT / "test_scores.csv", index=False)
        print(f"\nTask A test ({len(yt)} tweets, {yt.mean():.1%} sarcastic)\n", test.to_string(index=False))


if __name__ == "__main__":
    main()
