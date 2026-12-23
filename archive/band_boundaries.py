"""When is Gemini alone better than the cascade? (Task A, train only, no API calls)

    python -m archive.band_boundaries    # needs test playground/oof_<base>.csv and the finished llm_cascade.py label cache

Cost per 1,000 tweets = w * missed sarcasm + false alarms, where w = how many false alarms one miss is worth.
For every w, base model and cap on the share sent to Gemini: pick the cheapest band on 4 folds, score it on the 5th,
and compare with Gemini alone by paired bootstrap over tweets (95% CI per w, not corrected for testing many w).
-> test playground/band_boundaries.csv (one row per sarcasm rate, base, cap, call cost, w) and test playground/band_boundaries.txt (the ranges of w)

Time enters in two ways:
  CALL_COST  each Gemini call also costs something, in false alarms (assumes 30 s of review per false alarm)
  speed      if tweets arrive R times faster than Gemini can answer, at most 1/R of them can be sent
             -> test playground/band_speed.csv: best cascade per speed limit, compared with the base model alone
"""
import json

import numpy as np
import pandas as pd

from archive.experiment import FOLDS, OUT, best_threshold
from model.llm_cascade import BASES, BOOT, GRID, MODEL, cascade

PREVALENCES = [0.25, 0.14]  # sarcastic share to report for. 25% = train, use this for design decisions;
# 14% = the Task A test set, a what-if scenario only (a real team would not know it: estimate it from a labelled sample)
CAPS = [0.8, 0.5]  # max share of tweets sent to Gemini; without a cap the "cascade" is just Gemini at 99%
CALL_COST = {"free": 0, "API fee": 0.003, "someone waits": 0.04}  # $0.00035 vs $0.125 (30 s at $15/h); 1.19 s vs 30 s
OVERLOAD = [2, 4, 10]  # incoming tweets per second / Gemini's capacity (parallel calls / 1.19 s)
W = np.concatenate([np.arange(0.25, 10.01, 0.25), np.arange(11, 31)])


def ranges(mask):
    """Runs of consecutive tested w where mask holds, e.g. '0.25-2.25, 8.75-30'."""
    out, idx = [], np.flatnonzero(mask)
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []:
        out.append(f"{W[run[0]]:g}-{W[run[-1]]:g}")
    return ", ".join(out) or "none"


def analyse(prev):
    """Boundaries and speed table if a share prev of the tweets is sarcastic -> (rows, speed, text lines)."""
    y = pd.read_csv("data/train.En_after_preprocess.csv").sarcastic.to_numpy()
    n = len(y)
    cache = (OUT / f"llm_labels_train_{MODEL}.jsonl").read_text(encoding="utf-8").splitlines()
    llm = {d["Id"]: d["llm"] for d in map(json.loads, cache)}
    assert set(range(n)) <= set(llm), "run llm_cascade.py until every train tweet is labelled"
    split = list(FOLDS.split(np.zeros(n), y))
    # each tweet's contribution to misses / false alarms per 1,000 tweets at this prevalence
    miss = lambda q: 1000 * prev / (y == 1).sum() * ((y == 1) & (q == 0))
    alarm = lambda q: 1000 * (1 - prev) / (y == 0).sum() * ((y == 0) & (q == 1))
    gem = np.array([llm[i] or 0 for i in range(n)])  # unanswered counts as "not sarcastic"
    gm, ga = miss(gem), alarm(gem)
    boot = np.random.default_rng(0).integers(0, n, (BOOT, n))
    at = np.arange(n)
    weight = np.where(y == 1, 1000 * prev / (y == 1).sum(), 1000 * (1 - prev) / (y == 0).sum())
    ci = lambda d: np.quantile(d[boot].sum(1), [.025, .975])

    def held_out(cost, ok):
        """Per tweet: index of the cheapest allowed band, chosen on the folds that do not contain the tweet."""
        k = np.zeros(n, int)
        for tr, va in split:
            k[va] = ok[cost[np.ix_(ok, tr)].sum(1).argmin()]
        return k

    lines = [f"Gemini alone, per 1,000 tweets at {prev:.0%} sarcastic: {gm.sum():.0f} missed, {ga.sum():.0f} false alarms"]
    rows, speed = [], []
    for b in BASES:
        p = pd.read_csv(OUT / f"oof_{b}.csv", index_col="Id").prob.to_numpy()
        t = np.zeros(n)
        for tr, va in split:
            t[va] = best_threshold(y[tr], p[tr])
        bands = [(lo, hi) for lo in GRID for hi in GRID if lo < hi]
        sent = np.array([(p >= lo) & (p <= hi) for lo, hi in bands])
        preds = [cascade(p, t, llm, lo, hi) for lo, hi in bands]
        M, A, share = np.array([miss(q) for q in preds]), np.array([alarm(q) for q in preds]), sent.mean(1)
        for cap in CAPS:
            ok = np.flatnonzero(share <= cap)
            for name, c in CALL_COST.items():
                new = []
                for w in W:
                    cost = w * M + A + c * weight * sent
                    k = held_out(cost, ok)
                    d = cost[k, at] - (w * gm + ga + c * weight)
                    lo95, hi95 = ci(d)
                    j = ok[cost[ok].sum(1).argmin()]  # band from all train: the one to deploy, descriptive
                    new.append({"prevalence": prev, "base": b, "max_share": cap, "call_cost": c, "w": w, "cost_diff_vs_gemini": d.sum(),
                                "boot_lo95": lo95, "boot_hi95": hi95, "share_to_llm_cv": sent[k, at].mean(),
                                "lo": bands[j][0], "hi": bands[j][1], "share_to_llm": share[j],
                                "missed": M[j].sum(), "false_alarms": A[j].sum()})
                rows += new
                new = pd.DataFrame(new)
                lines += [f"\n{b}, at most {cap:.0%} sent to Gemini, Gemini call cost: {name} ({c}) (ranges of w)",
                          f"  cascade significantly better: {ranges(new.boot_hi95 < 0)}",
                          f"  Gemini alone ahead:           {ranges(new.cost_diff_vs_gemini > 0)}",
                          f"  Gemini significantly better:  {ranges(new.boot_lo95 > 0)}"]
        alone = (p >= t).astype(int)
        load = (weight * sent).sum(1) / 1000  # share sent at this prevalence, what the speed limit is about
        for w in (1, 5, 10):
            base_cost = w * miss(alone) + alarm(alone)
            speed += [{"prevalence": prev, "base": b, "w": w, "system": "Gemini alone", "share": 1, "missed": gm.sum(),
                       "false_alarms": ga.sum(), "cost": w * gm.sum() + ga.sum()},
                      {"prevalence": prev, "base": b, "w": w, "system": "base alone", "share": 0, "missed": miss(alone).sum(),
                       "false_alarms": alarm(alone).sum(), "cost": base_cost.sum()}]
            for x in OVERLOAD:
                cost = w * M + A
                k = held_out(cost, np.flatnonzero(load <= 1 / x))
                d = cost[k, at] - base_cost
                lo95, hi95 = ci(d)
                speed.append({"prevalence": prev, "base": b, "w": w, "system": f"cascade at {x}x capacity",
                              "share": (weight * sent[k, at]).sum() / 1000, "missed": M[k, at].sum(),
                              "false_alarms": A[k, at].sum(), "cost": cost[k, at].sum(), "diff_vs_base": d.sum(),
                              "boot_lo95": lo95, "boot_hi95": hi95})
    speed = pd.DataFrame(speed).round(3)
    lines += ["\nSpeed limit, w = 5, per 1,000 tweets:", speed[speed.w == 5].round(2).to_string(index=False)]
    return pd.DataFrame(rows).round(4), speed, lines


def main():
    rows, speed, lines = zip(*[analyse(prev) for prev in PREVALENCES])
    pd.concat(rows).to_csv(OUT / "band_boundaries.csv", index=False)
    pd.concat(speed).to_csv(OUT / "band_speed.csv", index=False)
    text = "\n\n".join(f"===== {prev:.0%} sarcastic =====\n" + "\n".join(l) for prev, l in zip(PREVALENCES, lines))
    (OUT / "band_boundaries.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
