"""No longer in the report (was part 5): do BERT and the LLM make different errors, and is BERT reliable where it is confident?"""
from utils.common import BAND, Part, combine, in_band


def main():
    d = Part("../archive/part5")
    bert = (d.p > .5).astype(int)
    b_wrong, l_wrong = bert != d.y, d.solo != d.y
    d.table([{"gold": name, "tweets": m.sum(), "both_right": (~b_wrong & ~l_wrong & m).sum(),
              "only_bert_wrong": (b_wrong & ~l_wrong & m).sum(), "only_llm_wrong": (~b_wrong & l_wrong & m).sum(),
              "both_wrong": (b_wrong & l_wrong & m).sum()}
             for name, m in (("sarcastic", d.y == 1), ("not sarcastic", d.y == 0), ("all", d.y >= 0))], "error_overlap")
    mix, sent = combine(d.p, d.llm, *BAND), in_band(d.p, *BAND)
    d.table([{"bert_is": name, "tweets": m.sum(), "share": m.mean(), "sarcastic": d.y[m].mean(),
              "bert_error": b_wrong[m].mean(), "llm_error": l_wrong[m].mean()}
             for name, m in ((f"sure it is not sarcastic (p < {BAND[0]})", d.p < BAND[0]),
                             (f"unsure ({BAND[0]}-{BAND[1]})", sent),
                             (f"sure it is sarcastic (p > {BAND[1]})", d.p > BAND[1]))], "by_confidence")
    d.table([{"system": n, "share_to_llm": s, **d.folds(q)} for n, q, s in
             (("BERT alone", bert, 0), ("LLM alone", d.solo, 1),
              (f"BERT + LLM {BAND[0]}-{BAND[1]}", mix, sent.mean()))], "systems")


if __name__ == "__main__":
    main()
