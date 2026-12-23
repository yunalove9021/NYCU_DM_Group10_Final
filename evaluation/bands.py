"""Part 7: BERT + LLM for fixed bands around 0.5, bands starting at 0.5, and bands searched in [0, 1]."""
import numpy as np

from utils.common import GRID, LLM, NAMES, Part, boot_diff, combine, held_out, in_band, plt, search_band, style

AROUND = [(.4, .6), (.3, .7), (.2, .8), (.1, .9), (.05, .95)]
FROM_HALF = [(.5, .6), (.5, .7), (.5, .8), (.5, .9)]


def main():
    d = Part("part7")
    solo = d.folds(d.solo)

    def row(group, name, pred, sent):
        r = {"group": group, "band": name, "share_to_llm": sent, **d.folds(pred)}
        for k in ("f1", "f2"):
            r[f"{k}_diff"] = r[k] - solo[k]
            r[f"{k}_lo95"], r[f"{k}_hi95"] = boot_diff(d.y, pred, d.solo, k)
        return r

    rows = [row("reference", f"{LLM} alone", d.solo, 1),
            row("reference", f"{NAMES[d.base]} alone", (d.p > .5).astype(int), 0)]
    rows += [row(g, f"{b[0]}-{b[1]}", combine(d.p, d.llm, *b), in_band(d.p, *b).mean())
             for g, bands in (("around 0.5", AROUND), ("from 0.5", FROM_HALF)) for b in bands]
    picks = []
    for metric in ("f1", "f2"):
        pred, sent, bands = held_out(d, lambda tr: search_band(d.y[tr], d.p[tr], d.llm[tr], 1, metric))
        rows.append(row("searched", f"best {metric.upper()} on the other 4 folds", pred, sent.mean()))
        picks += [{"optimised": metric, "fold": k, "lo": lo, "hi": hi} for k, (lo, hi) in enumerate(bands)]
    d.table(rows, "bands")
    d.table(picks, "searched_bands")

    g = d.table([{"lo": lo, "hi": hi, "share_to_llm": in_band(d.p, lo, hi).mean(), **d.folds(combine(d.p, d.llm, lo, hi))}
                 for lo in GRID for hi in GRID if lo < hi], "band_grid", show=False)
    style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, (k, head) in zip(axes, (("f1", "F1"), ("f2", "F2"), ("share_to_llm", "Share of tweets sent to the LLM"))):
        z = g.pivot(index="lo", columns="hi", values=k).reindex(index=GRID[:-1], columns=GRID[1:]).to_numpy()
        im = ax.imshow(z, origin="lower", cmap="Greys" if k == "share_to_llm" else "Blues", aspect="auto")
        ax.set_xlabel("hi")
        if k != "share_to_llm":
            i, j = np.unravel_index(np.nanargmax(z), z.shape)
            ax.plot(j, i, marker="o", ms=9, mfc="none", mec="#f47230", mew=2)
            ax.set_xlabel(f"hi   (circle: best, {GRID[i]}-{GRID[1:][j]}, {head} {z[i, j]:.3f})")
        ax.set_title(head, loc="left", fontsize=10.5, fontweight="bold")
        ax.set_xticks(range(len(GRID) - 1), GRID[1:], rotation=90, fontsize=7.5)
        ax.set_yticks(range(len(GRID) - 1), GRID[:-1], fontsize=7.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        fig.colorbar(im, ax=ax, shrink=.85).outline.set_visible(False)
    axes[0].set_ylabel("lo")
    fig.tight_layout()
    d.figure(fig, "band_grid")
    print("\nbest 5 bands by F1 (all folds, descriptive)\n", g.nlargest(5, "f1").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
