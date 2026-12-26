"""Reproduce diagnostics from existing predictions without training encoders or making API calls."""

from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from evaluation.error_cases import TOPIC
from utils.common import BAND, BASE, FOLDS, RESULTS, boot_diff, combine

HERE = Path(__file__).resolve().parent
SECOND = "twitter-roberta-base-sentiment-latest"


def exact_swap(y, a, b):
    """Two-sided paired randomization test of the difference in sarcastic-class F1.

    Only disagreements change under swapping. Group them by reference label.
    Count equally likely assignments exactly, including ties in the tails.
    """
    y, a, b = (np.asarray(x, dtype=bool) for x in (y, a, b))
    common_tp = int((a & b & y).sum())
    common_fp = int((a & b & ~y).sum())
    pos = int(((a != b) & y).sum())
    neg = int(((a != b) & ~y).sum())
    truth = int(y.sum())

    def f1(i, j):
        tp, fp = common_tp + i, common_fp + j
        return Fraction(2 * tp, max(1, truth + tp + fp))

    def gap(i, j):
        return abs(f1(i, j) - f1(pos - i, neg - j))

    observed = gap(int((a & ~b & y).sum()), int((a & ~b & ~y).sum()))
    tail = sum(comb(pos, i) * comb(neg, j) for i in range(pos + 1)
               for j in range(neg + 1) if gap(i, j) >= observed)
    return tail / 2 ** (pos + neg)


def inputs(split):
    def read(prefix):
        return pd.read_csv(RESULTS / "inputs" / f"{prefix}{split}.csv", index_col="Id")

    tweets, scores, llm = read(""), read("bert_probs_"), read("llm_labels_")
    assert tweets.index.is_unique and tweets.index.equals(scores.index) and tweets.index.equals(llm.index)
    y = tweets.sarcastic.to_numpy()
    p, g = scores[BASE].to_numpy(), llm.llm.to_numpy()
    assert set(np.unique(y)) == {0, 1} and np.all((0 <= p) & (p <= 1))
    assert np.isnan(g).sum() == int(split == "train")
    predictions = {"BERTweet": (p > .5).astype(int), "Gemini": (g == 1).astype(int),
                   "cascade": combine(p, g, *BAND)}
    return tweets, y, scores, g, predictions


def validation():
    tweets, y, scores, g, pred = inputs("train")
    p = scores[BASE].to_numpy()
    folds = list(FOLDS.split(p, y))
    ids = np.empty(len(y), dtype=int)
    for number, (_, va) in enumerate(folds):
        ids[va] = number
    key = tweets.tweet.str.casefold().str.split().str.join(" ")
    cross = pd.Series(ids, index=tweets.index).groupby(key).transform("nunique") > 1
    print("Groups spanning folds", key[cross].nunique(), "rows", cross.sum())
    links = tweets.tweet.str.contains("http")
    print("Sarcastic tweets with URLs / tweets with URLs", y[links].sum(), links.sum())

    # Only the scoring sample changes. Excluding repeated texts cannot undo training exposure.
    masks = {"original": np.ones(len(y), bool), "exclude_cross_fold": ~cross.to_numpy(),
             "exclude_all_repeats": ~key.duplicated(keep=False).to_numpy()}
    rows = []
    for sample, mask in masks.items():
        for model, labels in pred.items():
            f1 = [f1_score(y[v[mask[v]]], labels[v[mask[v]]]) for _, v in folds]
            rows.append(dict(sample=sample, model=model, n=mask.sum(),
                             f1_mean=np.mean(f1), f1_sd=np.std(f1, ddof=1)))
    save("duplicates", rows)

    # Post-review follow-up. Fill the remaining validation call budget from the low band.
    # Compare two rankings for the same extra calls, using only cached training OOF scores.
    rows = []
    band = (p >= BAND[0]) & (p <= BAND[1])
    for model in (BASE, SECOND):
        extra = np.zeros(len(y), bool)
        # The budget is an aggregate target. A single fold can exceed 50%.
        k = len(y) // 2 - band.sum()
        pool = np.flatnonzero(p < BAND[0])
        assert 0 <= k <= len(pool)
        order = np.argsort(-scores[model].to_numpy()[pool], kind="stable")
        extra[pool[order[:k]]] = True
        new = np.where(extra & ~np.isnan(g), g, pred["cascade"]).astype(int)
        f1 = [f1_score(y[v], new[v]) for _, v in folds]
        rows.append(dict(ranking=model, additional_calls=extra.sum(), total_calls=(band | extra).sum(),
                         recovered=((new == 1) & extra & (y == 1)).sum(),
                         new_false_alarms=((new == 1) & extra & (y == 0)).sum(),
                         f1_mean=np.mean(f1), f1_sd=np.std(f1, ddof=1)))
    save("extra_calls_cv", rows)


def held_out():
    tweets, y, scores, g, pred = inputs("test")
    c, gem = pred["cascade"], pred["Gemini"]
    comparisons = []
    for name in ("BERTweet", "Gemini"):
        b = pred[name]
        diff = f1_score(y, c) - f1_score(y, b)
        lo, hi = boot_diff(y, c, b)
        comparisons.append(dict(reference=name, disagreements=(c != b).sum(), delta_f1=diff,
                                bootstrap_lo=lo, bootstrap_hi=hi, exact_p=exact_swap(y, c, b)))
    save("paired", comparisons)

    # This list was completed after inspecting test texts. It is descriptive only.
    body = TOPIC.split("(?:", 1)[1].rsplit(")", 1)[0]
    politics, rest = body.split("|covid", 1)
    covid, sport = ("covid" + rest).split("|liverpool", 1)
    groups = {"politics": politics, "covid": covid, "sports": "liverpool" + sport}
    masks = {key: tweets.tweet.str.contains(r"(?i)\b(?:" + words + r")\b").to_numpy()
             for key, words in groups.items()}
    union = np.logical_or.reduce(list(masks.values()))
    assert np.array_equal(union, tweets.tweet.str.contains(TOPIC).to_numpy())
    masks.update(any_topic=union, other=~union)
    rows = []
    for group, mask in masks.items():
        sincere = mask & (y == 0)
        rows.append(dict(group=group, n=mask.sum(), negative=sincere.sum(),
                         shared_false_alarms=(sincere & (c == 1) & (gem == 1)).sum(),
                         disagreements=(mask & (c != gem)).sum()))
    save("topics", rows)

    # Raw-text predictions from two same-seed fits, holding Gemini labels fixed.
    second = pd.read_csv(RESULTS / "inputs/bert_probs_test_no_cues.csv", index_col="Id")
    assert tweets.index.equals(second.index)
    rows = []
    for name, col in [("original", scores[BASE]), ("cue_study_raw", second.prob)]:
        p = col.to_numpy()
        rows.append(dict(fit=name, bert_f1=f1_score(y, p > .5),
                         cascade_f1=f1_score(y, combine(p, g, *BAND)),
                         calls=col.between(*BAND).sum()))
    save("same_seed", rows)


def save(name, rows):
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(HERE / f"{name}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    validation()
    held_out()
