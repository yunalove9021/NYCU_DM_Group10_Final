"""Part 9: the bands of part 8 on the Task A test set, next to what they did on the training folds.

The bands in SETTINGS were fixed on train before the test set was scored; nothing is chosen here.
-> test_scores.csv, train_vs_test.csv, why_different.csv, by_confidence.csv, test_vs_train.png. Stops without scoring if test labels or predictions are missing.
"""
import numpy as np
import pandas as pd

from utils.common import LLM, LLM_C, MIX_C, NAMES, Part, alone, boot_ci, boot_diff, centred_band, clean, combine, held_out, in_band, metrics, plt, search_band, style, title
from evaluation.savings import tokens

# goal -> (band, how part 8 chose it on the other 4 folds: kind, largest share to the LLM, metric)
SETTINGS = {"Save the most without a significant F1 loss": ((.06, .94), ("centred", .4, None)),
            "Main setting": ((.05, .95), ("centred", .5, None)),
            "Stay close to the LLM's F1": ((.04, .96), ("centred", .6, None)),
            "Beat the LLM on F2": ((.02, .95), ("searched", .9, "f1")),
            "Best F2 (part 7)": ((0, .5), ("searched", 1, "f2"))}


def compare(y, pred, solo, sent, tok, bert_ms, llm_ms, score):
    """Savings and scores of BERT + LLM, and its difference from the LLM alone with a 95% interval."""
    r = {"share_to_llm": sent.mean(), "time_saved": 1 - (sent.mean() * llm_ms + bert_ms) / llm_ms,
         "tokens_saved": 1 - tok[sent].sum() / tok.sum(), **score(pred)}
    for k in ("f1", "f2"):
        r[f"{k}_diff"] = r[k] - score(solo)[k]
        lo, hi = r[f"{k}_lo95"], r[f"{k}_hi95"] = boot_diff(y, pred, solo, k)
        r[f"{k}_verdict"] = "higher" if lo > 0 else "lower" if hi < 0 else "no significant difference"
    return r


def main():
    d = Part("part9")
    test, calls = (pd.read_csv(d.inputs / f, index_col="Id") for f in ("test.csv", "llm_labels_test.csv"))
    probs = d.inputs / "bert_probs_test.csv"
    if len(calls) < len(test) or not probs.exists():
        return print(f"SKIPPED, no test scores: {len(calls)}/{len(test)} LLM labels, BERT test predictions: {probs.exists()}")
    probs = pd.read_csv(probs, index_col="Id")
    assert test.index.equals(calls.index) and test.index.equals(probs.index)
    y, p, llm = test.sarcastic.to_numpy(), probs[d.base].to_numpy(), calls.llm.to_numpy(float)
    solo, score = alone(llm), lambda q, s=None: {**metrics(y, q, s), **boot_ci(y, q)}
    t = pd.read_csv(d.inputs / "bert_inference_time.csv").set_index("model").ms_per_tweet
    bert_ms = t[[m for m in t.index if m.endswith(d.base)][0]]
    tok, used = tokens(d)[0], calls[["prompt_tokens", "output_tokens", "thinking_tokens"]].sum(axis=1).to_numpy()

    rows, both = [{"system": f"{LLM} alone", "share_to_llm": 1, **score(solo)},
                  {"system": f"{NAMES[d.base]} alone", "share_to_llm": 0, **score((p > .5).astype(int), p)}], []
    for goal, (band, (kind, budget, metric)) in SETTINGS.items():
        pred, sent, _ = held_out(d, lambda tr: centred_band(d.p[tr], budget) if kind == "centred"
                                 else search_band(d.y[tr], d.p[tr], d.llm[tr], budget, metric))  # = part 8's numbers
        train = compare(d.y, pred, d.solo, sent, tok, bert_ms, 1000 * d.calls.seconds.mean(), d.full)
        r = compare(y, combine(p, llm, *band), solo, in_band(p, *band), used, bert_ms, 1000 * calls.seconds.mean(), score)
        rows.append({"system": f"BERT + LLM, {band[0]}-{band[1]}", **r})
        both += [{"goal": goal, "band": f"{band[0]}-{band[1]}", "data": n, **x} for n, x in (("train", train), ("test", r))]
    d.table(rows, "test_scores")
    b = d.table(both, "train_vs_test")
    d.table([{"data": n, "llm_recall": s[g == 1].mean(), "sarcastic_below_0.05_missed_by_bert": ((q < .05) & (g == 1)).sum(),
              "of_these_missed_by_llm": ((q < .05) & (g == 1) & (s == 0)).sum()}
             for n, g, q, s in (("train", d.y, d.p, d.solo), ("test", y, p, solo))], "why_different")
    d.table([{"data": n, "bert_probability": k, "share": z.mean(), "sarcastic": g[z].mean(),
              "bert_error_rate": ((q > .5) != g)[z].mean(), "llm_error_rate": (s != g)[z].mean()}
             for n, g, q, s in (("train", d.y, d.p, d.solo), ("test", y, p, solo))
             for k, z in (("below 0.05", q < .05), ("0.05-0.95", in_band(q, .05, .95)), ("above 0.95", q > .95))], "by_confidence")

    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, k in zip(axes, ("f1", "f2")):
        for data, c, dy in (("train", "#8c8c8c", -.13), ("test", MIX_C, .13)):
            x = b[b.data == data]
            at = np.arange(len(x)) + dy
            ax.hlines(at, x[f"{k}_lo95"], x[f"{k}_hi95"], color=c, lw=2)
            ax.plot(x[f"{k}_diff"], at, "o", color=c, ms=7, label="training folds" if data == "train" else "test set")
        ax.axvline(0, color=LLM_C, lw=1.6, ls=(0, (4, 2)), label="LLM alone")
        title(ax, f"{k.upper()} difference from the LLM alone", "dot: difference, line: 95% interval")
        ax.set(yticks=range(len(SETTINGS)), yticklabels=b.band[::2].str.replace("-", "–"), xlabel=f"{k.upper()} difference")
        clean(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e6e6e6", lw=.6)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("band")
    h, names = axes[0].get_legend_handles_labels()
    fig.legend(h, names, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .92))
    d.figure(fig, "test_vs_train")


if __name__ == "__main__":
    main()
