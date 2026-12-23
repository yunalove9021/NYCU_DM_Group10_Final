"""Part 4: time and tokens per 1,000 tweets. BERT: batches of 64 on a laptop GPU. LLM and Jev: one API call after another."""
import pandas as pd

from utils.common import LLM, Part

USD_IN, USD_OUT = .30, 2.50  # paid tier, US$ per million tokens (ai.google.dev pricing page)
USD_JEV = .042  # standard price, US$ per million input tokens, output free (typesafe.ai/pricing, read 21 Dec 2026)


def main():
    d = Part("part4")
    rows = [{"model": r.model, "runs_on": r.device, "measured_on": f"{r.tweets} tweets",
             "seconds_per_1000": r.ms_per_tweet} for r in pd.read_csv(d.inputs / "bert_inference_time.csv").itertuples()]
    c = d.calls.dropna(subset=["seconds"])
    out = c.output_tokens + c.thinking_tokens
    rows.append({"model": LLM, "runs_on": "Google API", "measured_on": f"{len(c)} calls",
                 "seconds_per_1000": 1000 * c.seconds.mean(), "median_seconds_per_call": c.seconds.median(),
                 "input_tokens_per_1000": 1000 * c.prompt_tokens.mean(), "output_tokens_per_1000": 1000 * out.mean(),
                 "usd_per_1000": (c.prompt_tokens.mean() * USD_IN + out.mean() * USD_OUT) / 1000})
    if (f := d.inputs / "jev_train.csv").exists():
        j = pd.read_csv(f)  # tokens of every call, seconds only of the calls made one after another
        rows.append({"model": "Jev", "runs_on": "TypeSafe API", "measured_on": f"{j.seconds.count()} calls",
                     "seconds_per_1000": 1000 * j.seconds.mean(), "median_seconds_per_call": j.seconds.median(),
                     "input_tokens_per_1000": 1000 * j.input_tokens.mean(), "usd_per_1000": j.input_tokens.mean() * USD_JEV / 1000})
    d.table(rows, "time_cost")


if __name__ == "__main__":
    main()
