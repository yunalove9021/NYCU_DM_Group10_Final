"""Part 2: threshold 0.5 against the F1-tuned threshold (picked on 4 folds, applied to the 5th) for the BERT models."""
import numpy as np
from scipy.stats import ttest_rel

from utils.common import INK, MAIN, NAMES, Part, best_threshold, clean, metrics, plt, style, title


def main():
    d = Part("part2")
    rows, tests, curve = [], [], []
    style()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharex=True, sharey=True)
    for ax, m in zip(axes, MAIN):
        p = d.probs[m].to_numpy()
        t = np.zeros(len(p))
        for tr, va in d.split:
            t[va] = best_threshold(d.y[tr], p[tr])
        half, tuned = (p > .5).astype(int), (p >= t).astype(int)
        a, b = d.per_fold(half, p), d.per_fold(tuned, p)
        rows += [{"model": NAMES[m], "threshold": "0.5", **d.full(half, p)},
                 {"model": NAMES[m], "threshold": f"tuned {t.min():.2f}-{t.max():.2f}", **d.full(tuned, p)}]
        test = {"model": NAMES[m]}
        for k in ("precision", "recall", "f1", "f2", "error_rate"):
            test[f"{k}_change"], test[f"{k}_p"] = (b[k] - a[k]).mean(), ttest_rel(b[k], a[k]).pvalue
        tests.append(test)
        grid = np.arange(1, 20) / 20
        f = [metrics(d.y, (p > g).astype(int)) for g in grid]
        curve += [{"model": NAMES[m], "threshold": g, **v} for g, v in zip(grid, f)]
        for k, c in (("f1", "#257de0"), ("recall", "#008a17"), ("precision", "#f47230")):
            ax.plot(grid, [v[k] for v in f], color=c, lw=2, label="F1" if k == "f1" else k)
        ax.axvline(.5, color=INK, lw=.9, ls=(0, (4, 2)))
        ax.axvspan(t.min(), t.max(), color="#d9d9d9", lw=0, zorder=0)
        title(ax, NAMES[m], f"F1 {a.f1.mean():.3f} at 0.5, {b.f1.mean():.3f} tuned")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="threshold")
        clean(ax)
    h, names = axes[0].get_legend_handles_labels()
    fig.legend([*h, plt.Line2D([], [], color=INK, lw=.9, ls=(0, (4, 2))), plt.Rectangle((0, 0), 1, 1, color="#d9d9d9")],
               [*names, "threshold 0.5", "tuned threshold (range over folds)"], loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .92))
    d.figure(fig, "threshold_curves")
    d.table(rows, "threshold_ablation")
    d.table(tests, "threshold_tests")
    d.table(curve, "threshold_curves", show=False)


if __name__ == "__main__":
    main()
