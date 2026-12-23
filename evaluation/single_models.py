"""Part 1: trivial rules, simple rules, BERT models (threshold 0.5), the LLM and Jev, 5-fold means on train."""
import numpy as np
import pandas as pd

from utils.common import LLM, MAIN, NAMES, Part

EMOJI = "[\U0001F300-\U0001FAFF☀-➿\U0001F1E6-\U0001F1FF]"


def main():
    d = Part("part1")
    q = d.train.tweet.str.contains("?", regex=False).to_numpy()
    emoji = d.train.tweet.str.contains(EMOJI).to_numpy()
    systems = {"Always not sarcastic": (np.zeros(len(d.y), int), None),
               "Always sarcastic": (np.ones(len(d.y), int), None),
               'Contains "?"': (q.astype(int), None),
               'Contains "?" or an emoji': ((q | emoji).astype(int), None)}
    systems |= {NAMES[m]: ((d.probs[m].to_numpy() > .5).astype(int), d.probs[m].to_numpy()) for m in MAIN}
    systems[f"{LLM} alone"] = (d.solo, None)
    if (f := d.inputs / "jev_train.csv").exists() and len(j := pd.read_csv(f, index_col="Id").prob.reindex(d.train.index).dropna()) == len(d.y):
        systems["Jev alone"] = ((j > .5).astype(int).to_numpy(), j.to_numpy())
    rows = []
    for name, (pred, prob) in systems.items():
        f = d.per_fold(pred, pred if prob is None else prob)  # yes/no systems: PR-AUC of one operating point
        rows.append({"system": name, **f.mean(), "f1_std": f.f1.std(),
                     "pr_auc_from": "yes/no" if prob is None else "probability"})
    d.table(rows, "single_models")


if __name__ == "__main__":
    main()
