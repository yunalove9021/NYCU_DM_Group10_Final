"""Part 3: where the best BERT (threshold 0.5) and the LLM go wrong, along BERT's predicted probability."""
import numpy as np
import pandas as pd

from utils.common import BERT_C, INK, LLM_C, NAMES, Part, clean, plt, style, title

BINS = np.linspace(0, 1, 21)
RANGES = [0, .05, .2, .5, .8, .95, 1]


def by_bin(d, pred, bins):
    count = lambda mask: np.histogram(d.p[mask], bins)[0]
    t = pd.DataFrame({"from": bins[:-1], "to": bins[1:], "tweets": count(d.y >= 0)})
    for m, q in pred.items():
        t[f"{m}_missed"], t[f"{m}_false_alarms"] = count((d.y == 1) & (q == 0)), count((d.y == 0) & (q == 1))
        t[f"{m}_error_rate"] = (t[f"{m}_missed"] + t[f"{m}_false_alarms"]) / t.tweets
        assert t[f"{m}_missed"].sum() + t[f"{m}_false_alarms"].sum() == (q != d.y).sum()
    return t


def main():
    d = Part("part3")
    name = NAMES[d.base]
    pred = {"BERT": (d.p > .5).astype(int), "LLM": d.solo}
    t = by_bin(d, pred, BINS)
    style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharex=True)
    panels = [("missed", "Missed sarcasm", "tweets"), ("false_alarms", "False alarms", "tweets"),
              ("error_rate", "Error rate", "share of the tweets in each bin")]
    for ax, (col, head, unit) in zip(axes, panels):
        for k, (m, c) in enumerate((("BERT", BERT_C), ("LLM", LLM_C))):
            if col == "error_rate":
                ax.plot(BINS[:-1] + .025, t[f"{m}_{col}"], color=c, lw=2, marker="o", ms=5, mec="white", mew=1, zorder=3)
            else:
                ax.bar(BINS[:-1] + .014 + .022 * k, t[f"{m}_{col}"], width=.019, color=c, zorder=3)
        ax.axvline(.5, color=INK, lw=.9, ls=(0, (4, 2)))
        a, b = ([f"{(q != d.y).mean():.1%}" for q in pred.values()] if col == "error_rate"
                else [t[f"{m}_{col}"].sum() for m in pred])
        title(ax, head, f"{a} {name}, {b} Gemini")
        ax.set(xlim=(0, 1), ylim=(0, None), xlabel=f"{name}'s predicted probability of sarcasm", ylabel=unit)
        if col == "error_rate":
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        clean(ax)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=BERT_C), plt.Rectangle((0, 0), 1, 1, color=LLM_C),
                plt.Line2D([], [], color=INK, lw=.9, ls=(0, (4, 2)))],
               [f"{name} errors", "Gemini errors", "threshold 0.5"], loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .93))
    d.figure(fig, "error_distribution")
    d.table(t, "error_distribution", show=False)
    d.table(by_bin(d, pred, np.array(RANGES)), "error_by_range")
    d.table([{"system": m, "missed": ((d.y == 1) & (q == 0)).sum(), "false_alarms": ((d.y == 0) & (q == 1)).sum(),
              "missed_rate": (q == 0)[d.y == 1].mean(), "false_alarm_rate": (q == 1)[d.y == 0].mean(),
              "error_rate": (q != d.y).mean()} for m, q in pred.items()], "error_totals")


if __name__ == "__main__":
    main()
