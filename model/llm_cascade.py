"""LLM + RoBERTa cascade (Task A): RoBERTa decides confident tweets, Gemini decides the uncertain band.

    python -m model.llm_cascade --dry-run   # no API calls: error-by-confidence tables + how many tweets would be sent
    python -m model.llm_cascade             # label the widest band of TRAIN tweets for every base, pick the band, 5-fold CV
    python -m model.llm_cascade --label-test  # label all test tweets with the LLM and stop: reads no gold labels, prints no score
    python -m model.llm_cascade --test      # after roberta_baseline.py --test: apply the chosen bands to the test set ONCE
    python -m model.llm_cascade --base bertweet-base   # one base model only (default: RoBERTa, BERTweet, irony, sentiment)

Band choice uses train only. RoBERTa's out-of-fold probabilities say where it is unsure (test playground/cascade_bins.csv).
Gemini labels every train tweet inside the widest candidate band once (cached in test playground/llm_labels_train_<model>.jsonl,
shared by all base models since the label depends on the tweet only),
so any narrower band costs nothing extra. Per CV fold, the band [lo, hi] that maximises cascade F1 on the other 4
folds is applied to this fold -> test playground/cascade_cv_<base>_<model>.csv (paired t-test vs RoBERTa with its tuned threshold).
Prompt: chain of contradiction (Yao et al. 2024, SarcasmCue): surface sentiment -> intended meaning -> compare.

Credentials: set GEMINI_API_KEY (Google AI Studio). Never commit the key.
Model tracing: every cached label stores the requested model and the model_version Google reports back
(an alias such as gemini-3.5-flash may be served by a newer model); the run prints the counts.
Rate limits: at most --rpm requests per minute; on HTTP 429 wait the server's retryDelay (else exponential
backoff) and retry; a daily-quota 429 stops the run cleanly. Labels are cached, so rerun to resume.
"""
import argparse
import json
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score
from statsmodels.stats.multitest import multipletests

from utils.common import DATA, FOLDS, RAW as OUT, best_threshold

MODEL = "gemini-3.5-flash-lite"  # free tier: 3.5-flash allows only 20 requests/day, flash-lite 500
BASES = ["roberta", "bertweet-base", "twitter-roberta-base-irony", "twitter-roberta-base-sentiment-latest"]
WIDEST = (0.05, 0.95)  # candidate band; labelled over several days of free quota (labels are cached)
GRID = [0, 0.01, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95,
        0.98, 0.99, 1]  # [0, 1] = LLM alone; band search needs every train tweet labelled
TEST = DATA / "task_A_En_test_after_preprocess.csv"
BOOT = 2000  # paired bootstrap resamples of the train tweets
PROMPT = """Decide whether the author of this tweet meant it sarcastically.
Reason in three steps: (1) the surface sentiment of the words, (2) what the author actually intends, \
(3) whether the two contradict. Then end with exactly one line: "Answer: yes" or "Answer: no".

Tweet: {tweet}"""


def ask(client, tweet):
    """-> (label or None, model_version actually serving the request, usage: tokens + seconds of the answered call)."""
    from google.genai import errors
    for attempt in range(8):
        try:
            t0 = time.time()
            r = client.models.generate_content(model=MODEL, contents=PROMPT.format(tweet=tweet))
            sec = time.time() - t0
            break
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == 7:
                raise
            if e.code == 429 and "PerDay" in str(e):
                raise SystemExit("daily quota reached; labels so far are cached, rerun tomorrow to resume")
            m = re.search(r"retryDelay'?:\s*'?(\d+(?:\.\d+)?)s", str(e))
            wait = float(m.group(1)) + 1 if m else 2 ** attempt * 5
            print(f"HTTP {e.code}, waiting {wait:.0f}s")
            time.sleep(wait)
    text = (r.text or "").lower()  # None when blocked by a safety filter
    lab = int(text.rsplit("answer:", 1)[1].strip().startswith("yes")) if "answer:" in text else None
    u = r.usage_metadata
    usage = {"prompt_tokens": u.prompt_token_count, "output_tokens": u.candidates_token_count,
             "thinking_tokens": u.thoughts_token_count or 0, "seconds": round(sec, 3)}  # for paid-tier cost estimates
    return lab, r.model_version, usage  # None label: cascade keeps RoBERTa's decision


def label(tweets, ids, cache_file, rpm):
    """LLM label per tweet id; cached on disk so a rerun never pays twice."""
    rows = [json.loads(l) for l in cache_file.read_text(encoding="utf-8").splitlines()] if cache_file.exists() else []
    cache = {d["Id"]: d["llm"] for d in rows}
    todo = [i for i in ids if i not in cache]
    np.random.default_rng(0).shuffle(todo)  # train file is sorted by label: random order keeps a partial run unbiased
    if todo:
        from google import genai
        client = genai.Client()  # reads GEMINI_API_KEY
        with cache_file.open("a", encoding="utf-8") as f:
            for n, i in enumerate(todo):
                t0 = time.time()
                lab, served, usage = ask(client, tweets[i])
                cache[i] = lab
                rows.append({"Id": int(i), "llm": lab, "requested": MODEL, "served": served, **usage})
                f.write(json.dumps(rows[-1]) + "\n"); f.flush()
                if n % 50 == 0:
                    print(f"{n + 1}/{len(todo)} labelled, served by {served}")
                time.sleep(max(0.0, 60 / rpm - (time.time() - t0)))  # ponytail: sequential; fine at free-tier RPM
    print("responding models:", dict(Counter((d.get("requested"), d.get("served")) for d in rows)))
    return cache


def cascade(p, t, llm, lo, hi):
    pred = (p >= t).astype(int)
    for i in np.where((p >= lo) & (p <= hi))[0]:
        if llm.get(i) is not None:
            pred[i] = llm[i]
    return pred


def pick_band(y, p, t, llm, idx):
    bands = [(lo, hi) for lo in GRID for hi in GRID if lo < hi]
    return max(bands, key=lambda b: f1_score(y[idx], cascade(p, t, llm, *b)[idx]))


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--label-test", action="store_true", help="cache LLM labels for the test set, no scoring")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--rpm", type=float, default=10, help="max requests per minute (free tier is low)")
    ap.add_argument("--base", nargs="+", default=BASES, help="test playground/oof_<base>.csv to cascade from")
    args = ap.parse_args()
    MODEL = args.model
    OUT.mkdir(exist_ok=True)
    if args.label_test:  # same file, order and cache as --test, which then needs no further calls
        tt = pd.read_csv(TEST, usecols=["tweet"]).tweet.astype(str).to_numpy()
        done = label(tt, range(len(tt)), OUT / f"llm_labels_test_{MODEL}.jsonl", args.rpm)
        print(f"{len(done)}/{len(tt)} test tweets labelled, {sum(v is None for v in done.values())} unanswered")
        return
    d = pd.read_csv(DATA / "train.En_after_preprocess.csv")
    tweets, y = d.tweet.astype(str).to_numpy(), d.sarcastic.to_numpy()
    P = {b: pd.read_csv(OUT / f"oof_{b}.csv", index_col="Id").prob.to_numpy() for b in args.base}
    bands = {}
    for b, p in P.items():
        t = best_threshold(y, p)
        # Where is the base model wrong? Error rate by confidence bin (train OOF, threshold t).
        bins = pd.cut(p, [0, .02, .05, .1, .2, .3, .5, .7, .9, .95, 1], include_lowest=True)
        err = pd.DataFrame({"bin": bins, "error": (p >= t) != y, "sarcastic": y})
        err = err.groupby("bin", observed=True).agg(n=("error", "size"), error_rate=("error", "mean"),
                                                    sarcastic_rate=("sarcastic", "mean")).round(3)
        err.to_csv(OUT / f"cascade_bins_{b}.csv")
        bands[b] = np.where((p >= WIDEST[0]) & (p <= WIDEST[1]))[0]
        print(f"{b}: threshold {t:.3f}; widest band {WIDEST}: {len(bands[b])} train tweets, "
              f"{((p[bands[b]] >= t) != y[bands[b]]).mean():.2f} error inside vs {((p >= t) != y).mean():.2f} overall")
    union = np.unique(np.concatenate(list(bands.values())))  # LLM label depends on the tweet only: one cache for all bases
    cache_file = OUT / f"llm_labels_train_{MODEL}.jsonl"
    done = sum(1 for _ in cache_file.open(encoding="utf-8")) if cache_file.exists() else 0
    print(f"union of bands: {len(union)} train tweets; cache holds {done} labels")
    if args.dry_run:
        return
    llm = label(tweets, union, cache_file, args.rpm)
    llm = label(tweets, np.setdiff1d(np.arange(len(y)), union), cache_file, args.rpm)  # rest: full grid + LLM alone

    for b, p in P.items():
        rows = []
        for k, (tr, va) in enumerate(FOLDS.split(np.zeros(len(y)), y)):
            tk = best_threshold(y[tr], p[tr])  # same tuned-threshold rule as archive/experiment.py
            lo, hi = pick_band(y, p, tk, llm, tr)
            rows.append({"fold": k, "lo": lo, "hi": hi, "sent_to_llm": int(((p[va] >= lo) & (p[va] <= hi)).sum()),
                         "f1_base": f1_score(y[va], p[va] >= tk),
                         "f1_cascade": f1_score(y[va], cascade(p, tk, llm, lo, hi)[va])})
        cv = pd.DataFrame(rows)
        cv.round(4).to_csv(OUT / f"cascade_cv_{b}_{MODEL}.csv", index=False)
        ok = [i for i in bands[b] if llm.get(i) is not None]
        t = best_threshold(y, p)
        print(f"\n== {b} + {MODEL}\n" + cv.round(3).to_string(index=False))
        print("mean", cv[["f1_base", "f1_cascade"]].mean().round(3).to_dict(),
              "paired t-test p =", round(ttest_rel(cv.f1_cascade, cv.f1_base).pvalue, 4))
        print(f"inside widest band: LLM accuracy {np.mean([llm[i] == y[i] for i in ok]):.3f}, "
              f"{b} accuracy {np.mean((p[ok] >= t) == y[ok]):.3f}")
        # Accuracy vs cost: every band on all train OOF (descriptive, not a selection) -> cheapest band per F1 level
        curve = pd.DataFrame([{"lo": lo, "hi": hi, "share_to_llm": ((p >= lo) & (p <= hi)).mean(),
                               "f1": f1_score(y, cascade(p, t, llm, lo, hi))} for lo in GRID for hi in GRID if lo < hi])
        # Every fixed band vs [0, 1] (Gemini decides all): fold F1 with the fold's tuned threshold, paired t-test, Holm
        split = list(FOLDS.split(np.zeros(len(y)), y))
        tks = [best_threshold(y[tr], p[tr]) for tr, _ in split]
        def oof_pred(lo, hi):  # each tweet predicted with its own fold's threshold
            pred = np.zeros(len(y), int)
            for (_, va), tk in zip(split, tks):
                pred[va] = cascade(p, tk, llm, lo, hi)[va]
            return pred
        preds = [oof_pred(lo, hi) for lo, hi in zip(curve.lo, curve.hi)]
        ref_pred = oof_pred(0, 1)
        fold_f1 = lambda pred: np.array([f1_score(y[va], pred[va]) for _, va in split])
        ref = fold_f1(ref_pred)
        folds = [fold_f1(q) for q in preds]
        curve["f1_cv"] = [f.mean() for f in folds]
        curve["diff_vs_all_llm"] = [f.mean() - ref.mean() for f in folds]
        pv = np.array([1.0 if np.allclose(f, ref) else ttest_rel(f, ref).pvalue for f in folds])  # [0, 1] itself: p = 1
        curve["p_vs_all_llm"], curve["p_holm"] = pv, multipletests(pv, method="holm")[1]
        # Paired bootstrap over tweets (same resample for both systems): F1 difference CI and two-sided p
        idx = np.random.default_rng(0).integers(0, len(y), (BOOT, len(y)))
        yb = y[idx]
        f1b = lambda pred: 2 * (yb & pred[idx]).sum(1) / (yb.sum(1) + pred[idx].sum(1))  # F1 = 2TP / (#true + #predicted)
        ref_b = f1b(ref_pred)
        diffs = [f1b(q) - ref_b for q in preds]
        curve["boot_lo95"] = [np.quantile(d, .025) for d in diffs]
        curve["boot_hi95"] = [np.quantile(d, .975) for d in diffs]
        bp = np.array([1.0 if not d.any() else min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) for d in diffs])
        curve["p_boot"], curve["p_boot_holm"] = bp, multipletests(bp, method="holm")[1]
        curve = curve.sort_values(["share_to_llm", "f1"], ascending=[True, False])
        curve["pareto"] = curve.f1 > curve.f1.cummax().shift(fill_value=0)  # better than every cheaper band
        curve.round(4).to_csv(OUT / f"cascade_bands_{b}_{MODEL}.csv", index=False)
        print("cheapest band per F1 level:\n" + curve[curve.pareto].round(3).to_string(index=False))
        print(f"vs [0, 1] (5-fold F1 {ref.mean():.3f}): {(curve.p_holm < 0.05).sum()} of {len(curve) - 1} bands differ "
              f"after Holm ({((curve.p_holm < 0.05) & (curve.diff_vs_all_llm > 0)).sum()} better, "
              f"{((curve.p_holm < 0.05) & (curve.diff_vs_all_llm < 0)).sum()} worse); paired bootstrap: "
              f"{((curve.p_boot_holm < 0.05) & (curve.boot_hi95 < 0)).sum()} worse, "
              f"{((curve.p_boot_holm < 0.05) & (curve.boot_lo95 > 0)).sum()} better")

    # Single LLM baseline: Gemini alone on every train tweet.
    solo = np.array([llm.get(i) or 0 for i in range(len(y))])  # None (no answer) -> non-sarcastic
    rows = [{"fold": k, "f1_llm": f1_score(y[va], solo[va]),
             **{f"f1_{b}": f1_score(y[va], p[va] >= best_threshold(y[tr], p[tr])) for b, p in P.items()}}
            for k, (tr, va) in enumerate(FOLDS.split(np.zeros(len(y)), y))]
    cv = pd.DataFrame(rows)
    cv.round(4).to_csv(OUT / f"llm_alone_cv_{MODEL}.csv", index=False)
    print(f"\n== {MODEL} alone ({sum(llm.get(i) is None for i in range(len(y)))} unanswered)\n"
          + cv.round(3).to_string(index=False))
    for b in P:
        print(f"{MODEL} vs {b}: {cv.f1_llm.mean():.3f} vs {cv[f'f1_{b}'].mean():.3f}, "
              f"paired t-test p = {ttest_rel(cv.f1_llm, cv[f'f1_{b}']).pvalue:.4f}")

    if args.test:
        dt = pd.read_csv(TEST)
        tt, yt = dt.tweet.astype(str).to_numpy(), dt.sarcastic.to_numpy()
        PT = {b: pd.read_csv(OUT / f"test_probs_{b}.csv", index_col="Id").prob.to_numpy() for b in P}
        final = {b: pick_band(y, P[b], best_threshold(y, P[b]), llm, np.arange(len(y))) for b in P}  # band from all train
        ids = np.unique(np.concatenate([np.where((PT[b] >= lo) & (PT[b] <= hi))[0] for b, (lo, hi) in final.items()]))
        test_cache = OUT / f"llm_labels_test_{MODEL}.jsonl"
        llm_t = label(tt, ids, test_cache, args.rpm)  # bands first, then the rest for the single-LLM score
        llm_t = label(tt, np.setdiff1d(np.arange(len(yt)), ids), test_cache, args.rpm)
        s = {"method": f"LLM alone: {MODEL}", "f1": f1_score(yt, [llm_t.get(i) or 0 for i in range(len(yt))])}
        pd.DataFrame([s]).round(4).to_csv(OUT / f"test_scores_llm_{MODEL}.csv", index=False)
        print("Task A test:", s)
        for b, (lo, hi) in final.items():
            pt, t = PT[b], best_threshold(y, P[b])
            s = {"base": b, "band": f"[{lo}, {hi}]", "sent_to_llm": int(((pt >= lo) & (pt <= hi)).sum()),
                 "f1_base": f1_score(yt, pt >= t), "f1_cascade": f1_score(yt, cascade(pt, t, llm_t, lo, hi))}
            pd.DataFrame([s]).round(4).to_csv(OUT / f"test_scores_cascade_{b}_{MODEL}.csv", index=False)
            print("Task A test:", s)

if __name__ == "__main__":
    main()
