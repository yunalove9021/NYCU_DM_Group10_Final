"""Part 6: every BERT-type candidate, 5-fold, and paired t-tests of the chosen one (--base) against each of the others."""
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

from utils.common import NAMES, Part, boot_ci


def main():
    d = Part("part6")
    f = {m: d.per_fold((d.probs[m] > .5).astype(int).to_numpy(), d.probs[m].to_numpy()) for m in NAMES}
    rows = []
    for m, v in sorted(f.items(), key=lambda x: -x[1].f1.mean()):
        r = {"model": NAMES[m], **v.mean(), "f1_std": v.f1.std(), "pr_auc_std": v.pr_auc.std(),
             **boot_ci(d.y, (d.probs[m] > .5).astype(int).to_numpy())}
        if m != d.base:
            r |= {f"{k}_p": ttest_rel(f[d.base][k], v[k]).pvalue for k in ("f1", "pr_auc")}
        rows.append(r)
    for k in ("f1_p", "pr_auc_p"):
        others = [r for r in rows if k in r]
        for r, q in zip(others, multipletests([r[k] for r in others], method="holm")[1]):
            r[k + "_holm"] = q
    d.table(rows, "model_choice")


if __name__ == "__main__":
    main()
