"""No longer in the report (was part 1b and the end of part 9): Jev alone against our BERT + LLM system: is a cheap decision model enough on its own?

Jev is scored at 0.5 and at the threshold with the best F1 on train: per fold the one of the other 4 folds, on test the one
of all training tweets. Every system is scored on the tweets Jev answered (a random sample if jev_labels.py has not finished).
-> jev.csv (all training tweets: mean of the 5 folds; otherwise pooled; time and US$ per 1,000 tweets),
   jev_vs_others.csv (each system minus Jev at either threshold: F1 with a 95% paired-bootstrap interval, McNemar p for the error rate)
"""
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from utils.common import BAND, LLM, NAMES, Part, alone, best_threshold, boot_diff, combine, in_band, metrics
from evaluation.time_cost import USD_IN, USD_JEV, USD_OUT


def main():
    d = Part("../archive/part1b")
    have = [s for s in ("train", "test") if (d.inputs / f"jev_{s}.csv").exists()]
    if not have:
        return print("SKIPPED: no Jev answers yet, run jev_labels.py and prepare_inputs.py")
    read = lambda f: pd.read_csv(d.inputs / f, index_col="Id")
    ms = pd.read_csv(d.inputs / "bert_inference_time.csv").set_index("model").ms_per_tweet
    bert_s = ms[[m for m in ms.index if m.endswith(d.base)][0]]  # ms per tweet = seconds per 1,000
    rows, diffs, tuned_on_train = [], [], None
    for data in have:
        gold, p = read(f"{data}.csv").sarcastic, read(f"bert_probs_{data}.csv")[d.base]
        calls, jev = read(f"llm_labels_{data}.csv"), read(f"jev_{data}.csv")
        assert gold.index.equals(p.index) and gold.index.equals(calls.index)
        whole = gold.index.equals(jev.index)
        gold, p, calls, all_calls = gold[jev.index], p[jev.index], calls.loc[jev.index], calls
        y, p, q, llm = gold.to_numpy(), p.to_numpy(), jev.prob.to_numpy(), calls.llm.to_numpy(float)
        score = d.folds if data == "train" and whole else lambda pred, prob=None: metrics(y, pred, prob)
        timed, share = all_calls.dropna(subset=["seconds"]), in_band(p, *BAND).mean()
        llm_s = 1000 * timed.seconds.mean()
        llm_usd = (timed.prompt_tokens.mean() * USD_IN + (timed.output_tokens + timed.thinking_tokens).mean() * USD_OUT) / 1000
        ours, own = combine(p, llm, *BAND), (q > .5).astype(int)
        versions = {"Jev alone": own}
        if data == "train" and whole:
            tuned, cuts = own.copy(), []
            for tr, va in d.split:
                cuts.append(best_threshold(y[tr], q[tr]))
                tuned[va] = q[va] >= cuts[-1]
            tuned_on_train = best_threshold(y, q)
            print("Jev thresholds: folds", [round(c, 2) for c in cuts], "all train", round(tuned_on_train, 2))
            versions["Jev alone, tuned"] = tuned
        elif data == "test" and tuned_on_train is not None:
            versions["Jev alone, tuned"] = (q >= tuned_on_train).astype(int)
        jev_cost = 1000 * jev.seconds.mean(), jev.input_tokens.mean() * USD_JEV / 1000
        for name, pred, prob, sec, usd in (
                *((n, v, q, *jev_cost) for n, v in versions.items()),
                (f"{NAMES[d.base]} alone", (p > .5).astype(int), p, bert_s, 0),
                (f"{LLM} alone", alone(llm), None, llm_s, llm_usd),
                ("BERT + LLM", ours, None, bert_s + share * llm_s, share * llm_usd)):
            rows.append({"data": data, "tweets": len(y), "sarcastic": y.sum(), "system": name, **score(pred, prob), "seconds_per_1000": sec, "usd_per_1000": usd})
            for version, v in versions.items() if name not in versions else ():
                a, b = pred == y, v == y
                lo, hi = boot_diff(y, pred, v)
                diffs.append({"data": data, "system": name, "against": version, "f1_minus_jev": score(pred)["f1"] - score(v)["f1"], "lo95": lo,
                              "hi95": hi, "only_it_right": (a & ~b).sum(), "only_jev_right": (~a & b).sum(),
                              "error_p": mcnemar([[0, (a & ~b).sum()], [(~a & b).sum(), 0]], exact=True).pvalue})
    d.table(rows, "jev")
    d.table(diffs, "jev_vs_others")


if __name__ == "__main__":
    main()
