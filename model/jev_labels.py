"""Ask Jev, TypeSafe AI's hosted decision model, about every tweet: one yes/no ("noul") question, zero-shot.

    python -m model.jev_labels --limit 20      # small trial first
    python -m model.jev_labels --url https://jevmodel.org/v1/systemone --rpm 110 --split train --limit 330   # free key of that site
    python -m model.jev_labels                 # all train and test tweets -> test playground/jev_{train,test}_<model>.jsonl

Reads no gold labels and prints no score. Answers are cached, so rerun to resume. The question was written once, before any
answer was seen, and asks the same as Gemini's prompt; the threshold is 0.5 as for BERT. The first TIMED calls of a file run one
after another, as Gemini's did, and only these store their seconds; the rest run WORKERS at a time.
Credentials: set TYPESAFE_API_KEY (console.typesafe.ai/keys). Never commit the key.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from utils.common import DATA, JEV, RAW as OUT

TIMED, WORKERS = 50, 16
URL = "https://api.typesafe.ai/v1/systemone"
QUESTION = "Did the author of this tweet mean it sarcastically?"
FILES = {"train": "train.En_after_preprocess.csv", "test": "task_A_En_test_after_preprocess.csv"}  # column tweet = raw text


def ask(session, url, model, tweet):
    body = {"model": model, "state": tweet, "questions": {"sarcastic": {"type": "noul", "instructions": QUESTION}}}
    for attempt in range(8):
        t0 = time.perf_counter()
        try:
            r = session.post(url, json=body, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 7:
                raise
        else:
            if r.status_code == 200:
                d = r.json()
                return {"prob": float(d["answers"]["sarcastic"]["noul"]), "served": d["model"],
                        "input_tokens": d["usage"]["input_tokens"], "seconds": round(time.perf_counter() - t0, 3)}
            if r.status_code != 429 and r.status_code < 500 or attempt == 7:
                raise SystemExit(f"HTTP {r.status_code}: {r.text[:300]}\nAnswers so far are cached; rerun to resume.")
        time.sleep(2 ** attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=JEV, help="pin a version; an alias such as jev-latest changes over time")
    ap.add_argument("--limit", type=int, help="ask about at most this many new tweets per file")
    ap.add_argument("--url", default=URL, help="other host with the same API; the key must come from that host")
    ap.add_argument("--split", choices=FILES, help="only this file")
    ap.add_argument("--rpm", type=float, help="most requests per minute, for a key with a limit (default: no pacing)")
    a = ap.parse_args()
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise SystemExit("set TYPESAFE_API_KEY first")
    s = requests.Session()
    s.headers["Authorization"] = "Bearer " + os.environ["TYPESAFE_API_KEY"].strip()
    for split, name in FILES.items():
        if a.split and split != a.split:
            continue
        tweets = pd.read_csv(DATA / name, index_col="Id").tweet.astype(str)
        f = OUT / f"jev_{split}_{a.model}.jsonl"
        done = {json.loads(x)["Id"] for x in f.read_text(encoding="utf-8").splitlines()} if f.exists() else set()
        todo = tweets.drop(index=list(done)).sample(frac=1, random_state=0)[:a.limit]  # random order: file is sorted by label
        first = max(0, TIMED - len(done))
        with f.open("a", encoding="utf-8") as out:
            def save(i, answer):
                out.write(json.dumps({"Id": int(i), **answer}) + "\n")
                out.flush()
            for i, tweet in todo[:first].items():
                save(i, ask(s, a.url, a.model, tweet))
            pool = ThreadPoolExecutor(WORKERS)
            start, gap = time.monotonic(), 60 / a.rpm if a.rpm else 0

            def paced(n, tweet):
                time.sleep(max(0.0, start + n * gap - time.monotonic()))
                return ask(s, a.url, a.model, tweet)
            jobs = {pool.submit(paced, n, tweet): i for n, (i, tweet) in enumerate(todo[first:].items())}
            try:
                for j in as_completed(jobs):
                    save(jobs[j], j.result() | {"seconds": None})
            finally:
                pool.shutdown(cancel_futures=True)  # after an error: do not send the rest
        print(f"{split}: {len(done) + len(todo)}/{len(tweets)} tweets answered")


if __name__ == "__main__":
    main()
