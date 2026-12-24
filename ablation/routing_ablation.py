"""Part 5b: ablation of the routing rule. The LLM gets the same number of tweets per fold, but chosen differently:
least sure (our band), at random (mean of BOOT draws) or most sure (BERT's probability furthest from 0.5).

routing.csv compares them at the share the main band sends; share_curves.csv repeats it for other shares.
"""
import numpy as np

from utils.common import BAND, BERT_C, BOOT, INK, LLM_C, MIX_C, Part, clean, combine, in_band, plt, style, title

SHARES = [.05, .1, .2, .3, .4, .5, .6, .7, .8, .9]


def top(d, key, n):
    """-> mask of the n[k] tweets with the smallest key in fold k. key may hold many draws (draws x tweets)."""
    key = np.atleast_2d(key)
    sent = np.zeros(key.shape, bool)
    for (_, va), k in zip(d.split, n):
        np.put_along_axis(sent, va[np.argsort(key[:, va], axis=1, kind="stable")[:, :k]], True, axis=1)
    return sent


def decide(d, sent):
    return np.where(sent & ~np.isnan(d.llm), d.llm == 1, d.p > .5).astype(int)


def scores(d, preds):
    """Mean over the folds, then over the draws."""
    return {k: np.array([d.folds(q)[k] for q in preds]) for k in ("precision", "recall", "f1", "f2", "error_rate")}


def fast(d, preds, weight=None):
    """Pooled F1, F2 of each row of preds; weight = how often each tweet is drawn in the bootstrap sample of that row."""
    w = np.ones(preds.shape) if weight is None else weight
    tp, pos, hit = (w * (preds & d.y)).sum(1), (w * d.y).sum(1), (w * preds).sum(1)
    return {"f1": 2 * tp / (pos + hit), "f2": 5 * tp / (4 * pos + hit)}


def main():
    d = Part("part5b")
    rng, N = np.random.default_rng(0), len(d.y)
    gap, noise = np.abs(d.p - .5), rng.random((BOOT, N))
    weight = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(BOOT)])
    band = in_band(d.p, *BAND)
    n = [band[v].sum() for _, v in d.split]
    ours = decide(d, band)
    assert (ours == combine(d.p, d.llm, *BAND)).all()
    random = decide(d, top(d, noise, n))
    runs = {"least sure (our band)": ours[None], "random": random, "most sure": decide(d, top(d, -gap, n))}
    base = {k: v.mean() for k, v in scores(d, runs["least sure (our band)"]).items()}
    rows = []
    for name, q in runs.items():
        s = scores(d, q)
        r = {"routing": name, "share_to_llm": band.mean(), **{k: v.mean() for k, v in s.items()}}
        if name == "random":  # std: mean over the draws; interval: every bootstrap sample gets its own draw
            r["f1_std"] = np.mean([d.per_fold(x).f1.std() for x in q])
            r["f1_ci_lo"], r["f1_ci_hi"] = np.quantile(fast(d, q, weight)["f1"], [.025, .975])
        else:
            r |= {k: v for k, v in d.full(q[0]).items() if k in ("f1_std", "f1_ci_lo", "f1_ci_hi")}
        if name != "least sure (our band)":
            for k in ("f1", "f2"):  # random: every bootstrap sample also gets its own draw
                diff = fast(d, np.broadcast_to(q, (BOOT, N)), weight)[k] - fast(d, np.broadcast_to(ours, (BOOT, N)), weight)[k]
                r[f"{k}_vs_ours"], (r[f"{k}_lo95"], r[f"{k}_hi95"]) = r[k] - base[k], np.quantile(diff, [.025, .975])
            r["draws_with_f1_as_good"] = (s["f1"] >= base["f1"]).mean()
            r["best_draw_f1"] = s["f1"].max()
        rows.append(r)
    d.table(rows, "routing")

    # which tweets each rule sends, and what the LLM changes there
    bert, llm, rows = (d.p > .5).astype(int), combine(d.p, d.llm, 0, 1), []
    for name, sent in {"least sure (our band)": band[None], "random": top(d, noise, n), "most sure": top(d, -gap, n)}.items():
        rows.append({"routing": name, "sent": sent.sum(1).mean(), **{
            k: (sent & z).sum(1).mean() for k, z in {"bert_errors_sent": bert != d.y,
                                                     "errors_fixed": (bert != d.y) & (llm == d.y),
                                                     "errors_added": (bert == d.y) & (llm != d.y)}.items()}})
        rows[-1]["net_fixed"] = rows[-1]["errors_fixed"] - rows[-1]["errors_added"]
    d.table(rows, "what_the_llm_changes")

    curve = []
    for share in SHARES:
        n = [round(share * len(v)) for _, v in d.split]
        for name, key in {"least sure": gap, "random": noise[:200], "most sure": -gap}.items():
            s = scores(d, decide(d, top(d, key, n)))
            curve.append({"routing": name, "share": share, **{k: v.mean() for k, v in s.items()}})
    for name in ("least sure", "random", "most sure"):
        curve += [{"routing": name, "share": x, **d.folds(q)} for x, q in ((0, bert), (1, decide(d, np.ones(N, bool))))]
    c = d.table(curve, "share_curves").sort_values("share")
    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, k in zip(axes, ("f1", "f2")):
        for name, col, ls in (("least sure", BERT_C, "-"), ("random", INK, (0, (2, 2))), ("most sure", MIX_C, "-")):
            x = c[c.routing == name]
            ax.plot(x.share, x[k], color=col, lw=2, ls=ls, label=f"send the {name}" if name != "random" else "send at random")
        ax.axhline(d.folds(d.solo)[k], color=LLM_C, lw=1.6, ls=(0, (4, 2)), label="LLM alone")
        ax.axvline(band.mean(), color="#cccccc", lw=1, zorder=0)
        title(ax, k.upper(), f"grey line: the {band.mean():.0%} our band sends")
        ax.set(xlim=(0, 1), xlabel="share of tweets sent to the LLM", ylabel=k.upper())
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        clean(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, .93))
    d.figure(fig, "routing")


if __name__ == "__main__":
    main()
