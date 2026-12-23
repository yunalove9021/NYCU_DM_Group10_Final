"""Part 5a: ablation of the BERT model. Only the BERT changes; LLM labels, band, threshold and folds stay the same.

Same band (main test, same_band.csv): the models send different shares to the LLM, because their probabilities are spread
differently. Each is tested against --base + LLM and against the LLM alone (paired bootstrap, 95% interval).
Same budget (control, bert_ablation.csv): each model sends the tweets it is least sure about (smallest |p - 0.5|); the cut is set on 4 folds and
applied to the 5th, so all models use the LLM about equally often. Differences are tested against --base + LLM.
"""
import numpy as np

from utils.common import BAND, LLM_C, NAMES, Part, boot_diff, clean, combine, in_band, plt, style, title

SHARES = [.1, .25, .5]
CURVE = [0, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9, 1]
COLORS = dict(zip(NAMES, ["#8c8c8c", "#008a17", "#257de0", "#f47230", "#191919", "#b8479e"]))


def least_sure(d, p, share):
    """-> predictions and sent mask when the LLM gets the `share` of tweets with p closest to 0.5."""
    gap, sent = np.abs(p - .5), np.zeros(len(p), bool)
    for tr, va in d.split:
        sent[va] = gap[va] <= (np.quantile(gap[tr], share) if share else -1)
    if share == 1:
        sent[:] = True
    return np.where(sent & ~np.isnan(d.llm), d.llm == 1, p > .5).astype(int), sent


def main():
    d = Part("part5a")
    P = {m: d.probs[m].to_numpy() for m in NAMES}
    ref, rows = combine(P[d.base], d.llm, *BAND), []
    for m, (pred, share) in {**{m: (combine(p, d.llm, *BAND), in_band(p, *BAND).mean()) for m, p in P.items()},
                             "no BERT": (d.solo, 1)}.items():
        r = {"model": NAMES.get(m, "no BERT (LLM alone)"), "share_to_llm": share, **d.folds(pred)}
        for name, other in (("base", ref), ("llm", d.solo)):
            for k in ("f1", "f2"):
                r[f"{k}_vs_{name}"] = r[k] - d.folds(other)[k]
                r[f"{k}_vs_{name}_lo95"], r[f"{k}_vs_{name}_hi95"] = boot_diff(d.y, pred, other, k)
        rows.append(r)
    d.table(rows, "same_band")

    rows = []
    for name, run in [("same band", lambda p: (combine(p, d.llm, *BAND), in_band(p, *BAND)))] + [
            (f"least sure {s:.0%}", lambda p, s=s: least_sure(d, p, s)) for s in SHARES]:
        ref = run(P[d.base])[0]
        for m, p in P.items():
            pred, sent = run(p)
            r = {"setting": name, "model": NAMES[m], "share_to_llm": sent.mean(), **d.folds(pred),
                 "f1_bert_alone": d.folds((p > .5).astype(int)).f1}
            if m != d.base:
                r["f1_vs_base"] = r["f1"] - d.folds(ref).f1
                r["lo95"], r["hi95"] = boot_diff(d.y, pred, ref)
            rows.append(r)
    d.table(rows, "bert_ablation")

    curve = [{"model": m, "share": s, "share_to_llm": sent.mean(), **d.folds(q)}
             for m, p in P.items() for s in CURVE for q, sent in [least_sure(d, p, s)]]
    c = d.table([{**r, "model": NAMES[r["model"]]} for r in curve], "share_curves", show=False)
    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, k in zip(axes, ("f1", "f2")):
        for m in NAMES:
            x = c[c.model == NAMES[m]]
            ax.plot(x.share_to_llm, x[k], color=COLORS[m], lw=3 if m == d.base else 1.6, zorder=4 if m == d.base else 3,
                    label=NAMES[m])
        ax.axhline(d.folds(d.solo)[k], color=LLM_C, lw=1.6, ls=(0, (4, 2)), label="LLM alone")
        title(ax, k.upper(), "each model sends the tweets it is least sure about")
        ax.set(xlim=(0, 1), xlabel="share of tweets sent to the LLM", ylabel=k.upper())
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        clean(ax)
    h, names = axes[0].get_legend_handles_labels()
    fig.legend(h, names, loc="upper center", ncol=8, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, .93))
    d.figure(fig, "bert_ablation")


if __name__ == "__main__":
    main()
