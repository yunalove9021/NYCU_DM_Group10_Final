"""Summary statistics for report Section 3 (Task Definition & Data).

Reads the *_after_preprocess.csv files produced by preprocess.py and writes:
  data/summary/summary_stats.csv / .tex   overall statistics per split and class
  data/summary/type_counts.csv / .tex     ironic speech category counts (Task B)
Run from the project root:  python summary_stats.py
"""
import ast
import os
import re

import pandas as pd

DATA = "./data/"
OUT = DATA + "summary/"
TYPES = ["sarcasm", "irony", "satire", "understatement", "overstatement", "rhetorical_question"]

PATTERNS = {
    "URL (%)": r"https?://|www\.",
    "@mention (%)": r"@\w",
    "#hashtag (%)": r"#\w",
    "emoji (%)": "[\U0001F300-\U0001FAFF\u2600-\u27BF]",  # not raw: Python turns the escapes into real characters (pyarrow regex rejects \U)
    "question mark (%)": r"\?",
    "exclamation (%)": r"!",
    "all-caps word (%)": r"\b[A-Z]{3,}\b",
}
NEGATION = {"not", "no", "never", "nothing", "nobody", "none", "nor"}


def describe(df, name):
    text = df["tweet"].astype(str)
    words = text.str.split().str.len()
    lemmas = df["lemmas"].apply(ast.literal_eval)
    row = {
        "split": name,
        "rows": len(df),
        "sarcastic (%)": round(100 * df["sarcastic"].mean(), 1) if "sarcastic" in df else None,
        "words mean": round(words.mean(), 1),
        "words median": words.median(),
        "words min-max": f"{words.min()}-{words.max()}",
        "filtered words mean": round(df["filtered_word_count"].mean(), 1),
        "empty filtered_sentence": int(df["filtered_sentence"].isna().sum()),
    }
    for col, pat in PATTERNS.items():
        row[col] = round(100 * text.str.contains(pat, regex=True).mean(), 1)
    row["negation (%)"] = round(100 * lemmas.apply(lambda l: any(w in NEGATION for w in l)).mean(), 1)
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    tr = pd.read_csv(DATA + "train.En_after_preprocess.csv", index_col=0)
    a = pd.read_csv(DATA + "task_A_En_test_after_preprocess.csv", index_col=0)
    b = pd.read_csv(DATA + "task_B_En_test_after_preprocess.csv", index_col=0)

    rows = [
        describe(tr, "train"),
        describe(tr[tr.sarcastic == 1], "train / sarcastic"),
        describe(tr[tr.sarcastic == 0], "train / non-sarcastic"),
        describe(a, "test A"),
        describe(a[a.sarcastic == 1], "test A / sarcastic"),
        describe(a[a.sarcastic == 0], "test A / non-sarcastic"),
    ]
    stats = pd.DataFrame(rows).set_index("split")
    stats.to_csv(OUT + "summary_stats.csv")
    stats.T.to_latex(OUT + "summary_stats.tex", caption="Summary statistics of the English iSarcasmEval data after preprocessing.",
                     label="tab:summary", escape=True)

    types = pd.DataFrame({
        "train (sarcastic only)": tr.loc[tr.sarcastic == 1, TYPES].sum().astype(int),
        "test B": b[TYPES].sum().astype(int),
    })
    types.loc["multi-label rows"] = [int((tr.loc[tr.sarcastic == 1, TYPES].sum(axis=1) > 1).sum()),
                                     int((b[TYPES].sum(axis=1) > 1).sum())]
    types.to_csv(OUT + "type_counts.csv")
    types.to_latex(OUT + "type_counts.tex", caption="Ironic speech category counts (Task B).", label="tab:types", escape=True)

    pd.set_option("display.width", 200)
    print(stats.T.to_string())
    print()
    print(types.to_string())


if __name__ == "__main__":
    main()