"""Part 10: error analysis on the TEST set (main band): what only one system gets wrong, and what both get wrong.

The word lists were completed after reading test tweets, so every pattern is also counted on the training folds.
-> all_cases.csv (every test error), case_counts.csv, fixed_vs_new.csv, causes.csv, examples.csv (quoted tweets),
   topic_check.csv (the topic pattern without keyword matches that are clearly wrong),
   patterns.csv (how often each system is wrong on tweets with a pattern and on all others, Fisher's exact test)
"""
import pandas as pd
from scipy.stats import binomtest, fisher_exact

from common import BAND, Part, alone, combine

# Ids quoted in the report, picked by reading all_cases.csv
QUOTED = [738, 723, 1271, 1184, 802, 1130, 61, 1369]
# Test tweets that TOPIC matches by mistake ("match" for hair colour, "goal" for a resolution), found by reading all matches
WRONG_TOPIC = [22, 378, 381, 417, 675, 715, 806, 939, 1133, 1186]
QUESTION = r"\?"
OPENER = r"(?i)^\W*(?:oh+|wow|ah+a*|a+w+|ha(?:ha)+|yay|well|yeah|yes|ok|really|funny|love|great|nice|thanks?)\b"
TOPIC = (r"(?i)\b(?:boris|johnson|tor(?:y|ies)|labour|brexit|pm|mps?|government|govt|number 10|downing|starmer|raab|election|"
         r"covid\S*|omicron|vaccin\w*|jabs?|booster|lockdown|restrictions|masks?|"
         r"liverpool|united|chelsea|arsenal|spurs|everton|leeds|newcastle|norwich|ronaldo|salah|goal|pen|penalty|football|"
         r"league|fans|match|squad|manager|cricket|ashes)\b")


def kinds(tweet):
    has = tweet.str.contains
    k = {'contains "?"': has(QUESTION), "opens with oh, wow, ah, well, ...": has(OPENER)}
    k["obvious cue (either of the two)"] = k['contains "?"'] | k["opens with oh, wow, ah, well, ..."]
    k |= {"at most 6 words": tweet.str.split().str.len() <= 6, "football, politics or Covid": has(TOPIC)}
    k["needs context (either of the two)"] = k["at most 6 words"] | k["football, politics or Covid"]
    return k


def patterns(data, t, p, mix, solo):
    y, bert = t.sarcastic, (p > .5).astype(int)
    wrong = {"bert": bert != y, "llm": solo != y, "both": (mix != y) & (solo != y)}  # both = BERT + LLM and LLM alone
    for k, m in kinds(t.tweet).items():
        for what, gold in (("missed sarcasm", 1), ("false alarm", 0)):
            g = y == gold
            r = {"data": data, "kind": k, "error": what, "n": (m & g).sum(), "n_others": (~m & g).sum()}
            for s, w in wrong.items():
                c = [[(w & q & g).sum(), (~w & q & g).sum()] for q in (m, ~m)]
                r |= {s: c[0][0] / max(sum(c[0]), 1), f"{s}_others": c[1][0] / sum(c[1]), f"{s}_p": fisher_exact(c)[1]}
            yield r


def main():
    d = Part("part10")
    t = pd.read_csv(d.inputs / "test.csv", index_col="Id")
    p = pd.read_csv(d.inputs / "bert_probs_test.csv", index_col="Id")[d.base].reindex(t.index).to_numpy()
    llm = pd.read_csv(d.inputs / "llm_labels_test.csv", index_col="Id").llm.reindex(t.index).to_numpy(float)
    y, mix, solo = t.sarcastic, combine(p, llm, *BAND), alone(llm)
    a, b = mix == y, solo == y
    group = pd.Series("both right", t.index)
    group[a & ~b], group[~a & b], group[~a & ~b] = "only BERT + LLM right", "only LLM right", "both wrong"
    cases = t.assign(bert_prob=p, llm=llm, bert_llm=mix, group=group).round(3)
    cases[group != "both right"].sort_values(["group", "sarcastic", "bert_prob"]).to_csv(d.out / "all_cases.csv", encoding="utf-8-sig")
    d.table(pd.crosstab(group, y).rename(columns={0: "not_sarcastic", 1: "sarcastic"}).rename_axis("group").reset_index(), "case_counts")
    fixed, new = int((a & ~b).sum()), int((~a & b).sum())
    d.table([{"llm_errors_fixed": fixed, "new_errors": new, "sign_test_p": binomtest(fixed, fixed + new).pvalue}], "fixed_vs_new")
    d.table([*patterns("test", t, p, mix, solo), *patterns("train", d.train, d.p, combine(d.p, d.llm, *BAND), d.solo)], "patterns")

    k = kinds(t.tweet)
    topic, sincere, both = k["football, politics or Covid"], y == 0, ~a & ~b
    rows = []
    for name, m in (("all matches", topic), ("without wrong matches", topic & ~t.index.isin(WRONG_TOPIC))):
        c = [[(both & q & sincere).sum(), (~both & q & sincere).sum()] for q in (m, ~m)]
        rows.append({"keywords": name, "tweets": m.sum(), "sincere": (m & sincere).sum(), "false_alarm": c[0][0] / sum(c[0]),
                     "false_alarm_others": c[1][0] / sum(c[1]), "p": fisher_exact(c)[1]})
    d.table(rows, "topic_check")
    cue, ctx = k["obvious cue (either of the two)"], k["needs context (either of the two)"]
    cause = pd.Series("neither", t.index).mask(cue, "obvious cue").mask(ctx, "needs context").mask(cue & ctx, "cue and context")
    d.table(pd.crosstab(cause, [(group == "both wrong").map({True: "both wrong", False: "other"})]).rename_axis("cause").reset_index(), "causes")
    cases.assign(cause=cause).loc[QUOTED].to_csv(d.out / "examples.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
