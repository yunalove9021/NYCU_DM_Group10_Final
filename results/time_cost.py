"""Part 4: time and tokens per 1,000 tweets. BERT: batches of 64 on a laptop GPU. LLM: one API call after another."""
import pandas as pd

from common import LLM, Part

USD_IN, USD_OUT = .30, 2.50  # paid tier, US$ per million tokens (ai.google.dev pricing page)


def main():
    d = Part("part4")
    rows = [{"model": r.model, "runs_on": r.device, "measured_on": f"{r.tweets} tweets",
             "seconds_per_1000": r.ms_per_tweet} for r in pd.read_csv(d.inputs / "bert_inference_time.csv").itertuples()]
    for split in ("train", "test"):  # the two labelling runs; only tokens and seconds are read, no gold labels
        c = pd.read_csv(d.inputs / f"llm_labels_{split}.csv").dropna(subset=["seconds"])
        out = c.output_tokens + c.thinking_tokens
        rows.append({"model": f"{LLM} ({split} tweets)", "runs_on": "Google API", "measured_on": f"{len(c)} calls",
                     "seconds_per_1000": 1000 * c.seconds.mean(), "median_seconds_per_call": c.seconds.median(),
                     "input_tokens_per_1000": 1000 * c.prompt_tokens.mean(), "output_tokens_per_1000": 1000 * out.mean(),
                     "usd_per_1000": (c.prompt_tokens.mean() * USD_IN + out.mean() * USD_OUT) / 1000})
    d.table(rows, "time_cost")


if __name__ == "__main__":
    main()
