"""Part 5c: ablation of who decides inside the main band. Outside it BERT always decides, so the LLM cost never changes.

"learned mix" is a class-weighted logistic regression on BERT's log-odds and the LLM's answer, fitted on the in-band
tweets of 4 folds and applied to the 5th (class-weighted because BERT was trained that way).
"""
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.contingency_tables import mcnemar

from utils.common import BAND, Part, boot_diff, combine, in_band, metrics


def main():
    d = Part("part5c")
    band, bert, llm = in_band(d.p, *BAND), (d.p > .5).astype(int), combine(d.p, d.llm, 0, 1)  # unanswered -> BERT
    x, mix, coefs = np.c_[logit(d.p.clip(1e-6, 1 - 1e-6)), llm], bert.copy(), []
    for tr, va in d.split:
        tr, va = tr[band[tr]], va[band[va]]
        m = LogisticRegression(class_weight="balanced").fit(x[tr], d.y[tr])
        mix[va] = m.predict(x[va])
        (a, b), c = m.coef_[0], m.intercept_[0]
        coefs.append({"weight_bert_log_odds": a, "weight_llm_yes": b,  # sarcastic if BERT's p is above this:
                      "p_needed_if_llm_yes": 1 / (1 + np.exp((c + b) / a)), "p_needed_if_llm_no": 1 / (1 + np.exp(c / a))})
    rules = {"LLM (our rule)": llm, "BERT": bert, "either says sarcastic": bert | llm, "both say sarcastic": bert & llm,
             "learned mix": mix}
    ours, rows = combine(d.p, d.llm, *BAND), []
    for name, q in rules.items():
        pred = np.where(band, q, bert)
        r = {"decides": name, **d.folds(pred), "band_error_rate": metrics(d.y[band], q[band])["error_rate"],
             "band_f1": metrics(d.y[band], q[band])["f1"], "answers_changed": (pred != ours).sum()}
        for other, o in (("ours", ours), ("llm_alone", d.solo)):
            for k in ("f1", "f2"):
                r[f"{k}_vs_{other}"] = r[k] - d.folds(o)[k]
                r[f"{k}_vs_{other}_lo95"], r[f"{k}_vs_{other}_hi95"] = boot_diff(d.y, pred, o, k)
        good, was = pred == d.y, ours == d.y
        r["error_p_vs_ours"] = mcnemar([[0, (good & ~was).sum()], [(~good & was).sum(), 0]]).pvalue
        rows.append(r)
    d.table(rows, "deciders")
    d.table(coefs, "learned_mix")
    d.table([{"bert": b, "llm": l, "tweets": z.sum(), "sarcastic": d.y[z].mean()}
             for b in (0, 1) for l in (0, 1) for z in [band & (bert == b) & (llm == l)]], "agreement")


if __name__ == "__main__":
    main()
