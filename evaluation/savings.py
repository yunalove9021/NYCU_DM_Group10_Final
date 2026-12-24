"""Part 8: how much LLM time and how many tokens BERT + LLM saves against the LLM alone, and what that does to F1 and F2.

Two ways to set the band for a budget (largest share of tweets allowed to go to the LLM), both chosen on 4 folds and
scored on the 5th: "centred" = widest band around 0.5 that fits, no labels needed; "searched" = best F1 that fits.
Time saved assumes every call takes the same time. Tokens were not logged for the first calls, so every tweet's tokens
are estimated from its length, with a line fitted to all logged calls (train and test tweets).
"""
import numpy as np
import pandas as pd

from utils.common import (BAND, BERT_C, LLM, LLM_C, MIX_C, MUTED, NAMES, Part, boot_diff, centred_band, clean, combine, held_out,
                          plt, search_band, style, title)

BUDGETS = [.05, .1, .2, .25, .3, .4, .5, .6, .7, .75, .8, .9]


def tokens(d):
    """Estimated tokens (prompt + answer) per train tweet, and the fitted line."""
    log = pd.concat([pd.read_csv(d.inputs / f"llm_labels_{s}.csv", index_col="Id").join(
        pd.read_csv(d.inputs / f"{s}.csv", index_col="Id").tweet.str.len().rename("chars")) for s in ("train", "test")])
    log = log.dropna(subset=["prompt_tokens"])
    used = log.prompt_tokens + log.output_tokens + log.thinking_tokens
    slope, base = np.polyfit(log.chars, used, 1)
    est = base + slope * d.train.tweet.str.len().to_numpy()
    return est, {"logged_calls": len(log), "tokens_fixed": base, "tokens_per_character": slope,
                 "mean_tokens_logged": used.mean(), "mean_tokens_estimated_train": est.mean()}


def main():
    d = Part("part8")
    t = pd.read_csv(d.inputs / "bert_inference_time.csv").set_index("model").ms_per_tweet
    bert_ms, llm_ms = t[[m for m in t.index if m.endswith(d.base)][0]], 1000 * d.calls.seconds.mean()
    tok, fit = tokens(d)
    solo, bert = d.folds(d.solo), d.folds((d.p > .5).astype(int))
    rows = []
    for kind in ("centred", "searched"):
        for b in BUDGETS:
            pred, sent, bands = held_out(d, lambda tr: centred_band(d.p[tr], b) if kind == "centred"
                                         else search_band(d.y[tr], d.p[tr], d.llm[tr], b))
            s = sent.mean()
            r = {"band": kind, "budget": b, "lo": "/".join(f"{x[0]:g}" for x in bands),
                 "hi": "/".join(f"{x[1]:g}" for x in bands), "share_to_llm": s,
                 "time_saved": 1 - (s * llm_ms + bert_ms) / llm_ms,
                 "tokens_saved": 1 - tok[sent].sum() / tok.sum(), **d.full(pred)}
            for k in ("f1", "f2"):
                r[f"{k}_diff"] = r[k] - solo[k]
                r[f"{k}_lo95"], r[f"{k}_hi95"] = boot_diff(d.y, pred, d.solo, k)
            rows.append(r)
    s = d.table(rows, "savings")
    d.table([{"bert_ms_per_tweet": bert_ms, "llm_ms_per_call": llm_ms, "llm_times_slower": llm_ms / bert_ms,
              **fit}], "speed")
    d.table([{"system": name, **d.full(pred)} for name, pred in (
        (f"{NAMES[d.base]} alone", (d.p > .5).astype(int)), (f"{LLM} alone", d.solo), ("BERT + LLM", combine(d.p, d.llm, *BAND)))],
        "f1_intervals")

    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, k in zip(axes, ("f1", "f2")):
        for kind, c in (("centred", BERT_C), ("searched", MIX_C)):
            x = s[s.band == kind]
            ax.plot(x.time_saved, x[k], color=c, lw=2, marker="o", ms=6, mec="white", mew=1, label=f"BERT + LLM, {kind} band")
        ax.axhline(solo[k], color=LLM_C, lw=1.6, ls=(0, (4, 2)), label="LLM alone")
        ax.plot(1 - bert_ms / llm_ms, bert[k], marker="D", ms=7, color=MUTED, ls="none", label="BERT alone")
        title(ax, k.upper(), f"LLM alone {solo[k]:.3f}, BERT alone {bert[k]:.3f}")
        ax.set(xlim=(0, 1.02), xlabel="LLM time saved", ylabel=k.upper())
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        clean(ax)
    h, names = axes[0].get_legend_handles_labels()
    fig.legend(h, names, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .93))
    d.figure(fig, "savings")


if __name__ == "__main__":
    main()
