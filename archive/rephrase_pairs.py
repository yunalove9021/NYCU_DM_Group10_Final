"""Minimal pairs: each sarcastic train tweet vs its author's non-sarcastic rephrase, in SimCSE space.

    python -m archive.rephrase_pairs   # after embedding_lr.py -> test playground/rephrase_pairs.csv, test playground/rephrase_summary.txt

1. Similarity: cosine(tweet, own rephrase) vs cosine(tweet, a random other rephrase) -> how close the pair is.
2. Pair test (Task C style): the SimCSE + LR model of embedding_lr.py, trained on the other 4 folds (tweets only,
   rephrases never trained on), scores both texts; pair correct if P(sarcastic) is higher for the original.
   Also: share of rephrases still called sarcastic at the tuned threshold.
3. Pair accuracy by similarity quartile and by sarcasm type (the train file's category labels).
"""
import numpy as np
import pandas as pd

from archive.embedding_lr import MODEL, clf, encode
from archive.experiment import DATA, FOLDS, OUT, SEED, best_threshold
from model.roberta_baseline import read

TYPES = ["sarcasm", "irony", "satire", "understatement", "overstatement", "rhetorical_question"]


def main():
    d = pd.read_csv(DATA / "train/train.En.csv").dropna(subset=["tweet"]).reset_index(drop=True)
    x, y = read(DATA / "train/train.En.csv", "tweet")
    assert len(d) == len(y)
    emb = DATA / "features/embedding"
    E = encode(x, MODEL, emb / "train.En_simcse.npy")
    pairs = np.where(d.rephrase.notna())[0]
    R = encode(d.rephrase[pairs].astype(str).tolist(), MODEL, emb / "train.En_rephrase_simcse.npy")

    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    Eu, Ru = unit(E[pairs]), unit(R)
    own = (Eu * Ru).sum(1)
    other = (Eu * Ru[np.random.default_rng(SEED).permutation(len(pairs))]).sum(1)

    p_tweet, p_reph = np.zeros(len(pairs)), np.zeros(len(pairs))
    pos = {i: k for k, i in enumerate(pairs)}
    for tr, va in FOLDS.split(E, y):
        m = clf().fit(E[tr], y[tr])
        ks = [pos[i] for i in va if i in pos]
        p_tweet[ks] = m.predict_proba(E[pairs[ks]])[:, 1]
        p_reph[ks] = m.predict_proba(R[ks])[:, 1]
    t = best_threshold(y, pd.read_csv(OUT / "oof_simcse.csv", index_col="Id").prob.to_numpy())

    df = pd.DataFrame({"Id": pairs, "cos_own": own, "cos_random": other, "p_tweet": p_tweet, "p_rephrase": p_reph,
                       "pair_correct": p_tweet > p_reph, "tweet_flagged": p_tweet >= t, "rephrase_flagged": p_reph >= t,
                       **{c: d[c][pairs].to_numpy() for c in TYPES}})
    df.round(4).to_csv(OUT / "rephrase_pairs.csv", index=False)

    df["similarity_quartile"] = pd.qcut(df.cos_own, 4, labels=["Q1 least similar", "Q2", "Q3", "Q4 most similar"])
    types = pd.DataFrame([{"type": c, "n": int(df[c].sum()), "pair_acc": df.pair_correct[df[c] == 1].mean(),
                           "cos_own": df.cos_own[df[c] == 1].mean()} for c in TYPES])
    lines = [
        f"{len(df)} pairs; threshold {t:.3f} (tuned on SimCSE+LR out-of-fold probabilities)",
        f"cosine own rephrase  mean {own.mean():.3f}  median {np.median(own):.3f}",
        f"cosine random other  mean {other.mean():.3f}  median {np.median(other):.3f}",
        f"pair accuracy (P tweet > P rephrase): {df.pair_correct.mean():.3f}   (chance 0.5)",
        f"mean P(sarcastic): tweet {p_tweet.mean():.3f}, rephrase {p_reph.mean():.3f}",
        f"flagged sarcastic at threshold: tweet {df.tweet_flagged.mean():.3f}, rephrase {df.rephrase_flagged.mean():.3f}",
        "", df.groupby("similarity_quartile", observed=True).agg(
            n=("pair_correct", "size"), cos_own=("cos_own", "mean"), pair_acc=("pair_correct", "mean")).round(3).to_string(),
        "", types.round(3).to_string(index=False)]
    (OUT / "rephrase_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
