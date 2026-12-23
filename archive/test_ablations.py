"""No longer in the report (was the end of part 9): the ablations of parts 5a (BERT model), 5b (routing) and 5c (who decides inside the band), repeated on the test set.

Only a check: the rules and the band were fixed before, and nothing is chosen here. The learned mix is fitted on the
in-band training tweets and applied to the test set. -> bert_models.csv, bert_models_same_budget.csv, routing.csv, what_the_llm_changes.csv, deciders.csv, agreement.csv
"""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.contingency_tables import mcnemar

from utils.common import BAND, BOOT, NAMES, Part, alone, boot_diff, combine, in_band, metrics
from ablation.routing_ablation import decide, fast, scores, top


def features(p, llm):
    return np.c_[logit(p.clip(1e-6, 1 - 1e-6)), combine(p, llm, 0, 1)]


def main():
    d = Part("../archive/part9b")
    tr = in_band(d.p, *BAND)
    mixer = LogisticRegression(class_weight="balanced").fit(features(d.p, d.llm)[tr], d.y[tr])
    test, probs, calls = (pd.read_csv(d.inputs / f"{f}_test.csv" if f else d.inputs / "test.csv", index_col="Id")
                          for f in ("", "bert_probs", "llm_labels"))
    assert test.index.equals(calls.index) and test.index.equals(probs.index)
    # from here on d holds the test set, as one single fold
    d.y, d.p, d.llm = test.sarcastic.to_numpy(), probs[d.base].to_numpy(), calls.llm.to_numpy(float)
    d.solo, N = alone(d.llm), len(test)
    d.split = [(None, np.arange(N))]
    band, bert, llm = in_band(d.p, *BAND), (d.p > .5).astype(int), combine(d.p, d.llm, 0, 1)
    ours = combine(d.p, d.llm, *BAND)

    P = {m: probs[m].to_numpy() for m in NAMES if m in probs}
    solo_bert, rows = {m: metrics(d.y, (p > .5).astype(int), p) for m, p in P.items()}, []
    for m, p in {**P, "no BERT": None}.items():
        pred = d.solo if p is None else combine(p, d.llm, *BAND)
        r = {"model": NAMES.get(m, "no BERT (LLM alone)"), "share_to_llm": 1 if p is None else in_band(p, *BAND).mean(),
             **metrics(d.y, pred)}
        if p is not None:
            r |= {f"{k}_bert_alone": solo_bert[m][k] for k in ("f1", "pr_auc")}
            r["f1_bert_alone_vs_base"] = r["f1_bert_alone"] - solo_bert[d.base]["f1"]
            r["f1_bert_alone_lo95"], r["f1_bert_alone_hi95"] = boot_diff(d.y, (p > .5).astype(int), bert)
        for other, o in (("base", ours), ("llm", d.solo)):
            for k in ("f1", "f2"):
                r[f"{k}_vs_{other}"] = r[k] - metrics(d.y, o)[k]
                r[f"{k}_vs_{other}_lo95"], r[f"{k}_vs_{other}_hi95"] = boot_diff(d.y, pred, o, k)
            good, was = pred == d.y, o == d.y
            r[f"error_p_vs_{other}"] = mcnemar([[0, (good & ~was).sum()], [(~good & was).sum(), 0]]).pvalue
        rows.append(r)
    print(d.table(rows, "bert_models", show=False).round(3).set_index("model").T.to_string())
    rows = []
    for share in (.1, .25, .5):  # control: every model sends exactly the same number of tweets, its least sure ones
        q = {m: np.where(top(d, np.abs(p - .5), [round(share * N)])[0] & ~np.isnan(d.llm), d.llm == 1, p > .5).astype(int)
             for m, p in P.items()}
        for m in P:
            lo, hi = boot_diff(d.y, q[m], q[d.base])
            rows.append({"share": share, "model": NAMES[m], **metrics(d.y, q[m]),
                         "f1_vs_base": metrics(d.y, q[m])["f1"] - metrics(d.y, q[d.base])["f1"], "lo95": lo, "hi95": hi})
    d.table(rows, "bert_models_same_budget")

    rng, gap, n = np.random.default_rng(0), np.abs(d.p - .5), [band.sum()]
    noise = rng.random((BOOT, N))
    weight = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(BOOT)])
    rows, changes = [], []
    for name, sent in {"least sure (our band)": band[None], "random": top(d, noise, n), "most sure": top(d, -gap, n)}.items():
        q = decide(d, sent)
        s = scores(d, q)
        r = {"routing": name, "share_to_llm": band.mean(), **{k: v.mean() for k, v in s.items()}}
        if name != "least sure (our band)":
            for k in ("f1", "f2"):
                diff = fast(d, np.broadcast_to(q, (BOOT, N)), weight)[k] - fast(d, np.broadcast_to(ours, (BOOT, N)), weight)[k]
                r[f"{k}_vs_ours"] = r[k] - metrics(d.y, ours)[k]
                r[f"{k}_lo95"], r[f"{k}_hi95"] = np.quantile(diff, [.025, .975])
            diff = (weight * ((q != d.y).astype(int) - (ours != d.y))).mean(1)
            r["error_vs_ours"], (r["error_lo95"], r["error_hi95"]) = r["error_rate"] - (ours != d.y).mean(), np.quantile(diff, [.025, .975])
            r["draws_with_f1_as_good"], r["best_draw_f1"] = (s["f1"] >= metrics(d.y, ours)["f1"]).mean(), s["f1"].max()
        rows.append(r)
        fixed, added = ((sent & z).sum(1).mean() for z in ((bert != d.y) & (llm == d.y), (bert == d.y) & (llm != d.y)))
        changes.append({"routing": name, "bert_errors_sent": (sent & (bert != d.y)).sum(1).mean(),
                        "errors_fixed": fixed, "errors_added": added, "net_fixed": fixed - added})
    d.table(rows, "routing")
    d.table(changes, "what_the_llm_changes")

    rows = []
    for name, q in {"LLM (our rule)": llm, "learned mix": mixer.predict(features(d.p, d.llm)), "either says sarcastic": bert | llm,
                    "both say sarcastic": bert & llm, "BERT": bert, "LLM on every tweet": None}.items():
        pred = d.solo if q is None else np.where(band, q, bert)
        r = {"decides": name, **metrics(d.y, pred), "answers_changed": (pred != ours).sum()}
        for other, o in (("ours", ours), ("llm_alone", d.solo)):
            for k in ("f1", "f2"):
                r[f"{k}_vs_{other}"] = r[k] - metrics(d.y, o)[k]
                r[f"{k}_vs_{other}_lo95"], r[f"{k}_vs_{other}_hi95"] = boot_diff(d.y, pred, o, k)
        good, was = pred == d.y, ours == d.y
        r["error_p_vs_ours"] = mcnemar([[0, (good & ~was).sum()], [(~good & was).sum(), 0]]).pvalue
        rows.append(r)
    d.table(rows, "deciders", show=False)
    print(pd.DataFrame(rows).round(3).set_index("decides").T.to_string())
    d.table([{"bert": b, "llm": l, "tweets": z.sum(), "sarcastic": d.y[z].mean()}
             for b in (0, 1) for l in (0, 1) for z in [band & (bert == b) & (llm == l)]], "agreement")


if __name__ == "__main__":
    main()
