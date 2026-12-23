"""Cut the columns the report needs out of data/ and "test playground/" into results/inputs/ (no model runs, no API calls).

    python -m preprocessing.prepare_inputs     # rerun after new BERT predictions or new LLM labels

Where the raw files come from (run in the project folder):
    python -m model.roberta_baseline --model vinai/bertweet-base          -> test playground/oof_bertweet-base.csv   (5-fold)
    python -m model.roberta_baseline --time vinai/bertweet-base ...       -> test playground/inference_time.csv
    python -m model.llm_cascade                                           -> test playground/llm_labels_train_*.jsonl
    python -m model.llm_cascade --label-test                              -> test playground/llm_labels_test_*.jsonl
    python -m model.roberta_baseline --model vinai/bertweet-base --test   -> test playground/test_probs_bertweet-base.csv (ONCE)
    the same plus --strip-test                                      -> cue removal of part 10
    python -m model.jev_labels                                            -> test playground/jev_{train,test}_*.jsonl
    the same with the other models in common.NAMES                  -> test scores only for archive/test_ablations.py
"""
import json

import pandas as pd

from utils.common import BASE, DATA, JEV, NAMES, RAW, RESULTS

IN = RESULTS / "inputs"
TYPES = ["sarcasm", "irony", "satire", "understatement", "overstatement", "rhetorical_question"]


def labels(split, n):
    """One row per answered call; token counts and seconds exist only for calls made after they were logged."""
    f = RAW / f"llm_labels_{split}_gemini-3.5-flash-lite.jsonl"
    d = pd.DataFrame([json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.endswith("}")])
    d = d.set_index("Id").sort_index()[["llm", "served", "prompt_tokens", "output_tokens", "thinking_tokens", "seconds"]]
    assert d.index.is_unique and d.index.max() < n
    d.to_csv(IN / f"llm_labels_{split}.csv")
    print(f"{split}: {len(d)}/{n} tweets labelled by the LLM, {d.llm.isna().sum()} unanswered")


def main():
    IN.mkdir(exist_ok=True)
    tr = pd.read_csv(DATA / "train.En_after_preprocess.csv", index_col="Id")
    tr[["tweet", "sarcastic", "rephrase", *TYPES]].to_csv(IN / "train.csv")
    te = pd.read_csv(DATA / "task_A_En_test_after_preprocess.csv", index_col="Id")
    te[["tweet", "sarcastic"]].to_csv(IN / "test.csv")
    pd.DataFrame({m: pd.read_csv(RAW / f"oof_{m}.csv", index_col="Id").prob for m in NAMES}
                 ).to_csv(IN / "bert_probs_train.csv")
    pd.read_csv(RAW / "inference_time.csv").to_csv(IN / "bert_inference_time.csv", index=False)
    labels("train", len(tr))
    labels("test", len(te))
    for split, d in (("train", tr), ("test", te)):
        if (f := RAW / f"jev_{split}_{JEV}.jsonl").exists():
            j = pd.read_json(f, lines=True).set_index("Id").sort_index()
            assert j.index.is_unique and j.index.isin(d.index).all()
            if len(j):
                j.to_csv(IN / f"jev_{split}.csv")
            print(f"Jev {split}: {len(j)}/{len(d)} tweets answered")
    if (f := RAW / f"test_probs_{BASE}_cue_removed_at_test.csv").exists():
        pd.read_csv(f, index_col="Id").to_csv(IN / "bert_probs_test_no_cues.csv")
    probs = {m: f for m in NAMES if (f := RAW / f"test_probs_{m}.csv").exists()}
    if BASE in probs:
        pd.DataFrame({m: pd.read_csv(f, index_col="Id").prob for m, f in probs.items()}).to_csv(IN / "bert_probs_test.csv")
        print("BERT test predictions:", *probs)
    else:
        print("no BERT predictions for the test set yet: part 9 will be skipped")


if __name__ == "__main__":
    main()
