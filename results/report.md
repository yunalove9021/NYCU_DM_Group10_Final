# BERT + LLM sarcasm detection report

Dec 16, 2026

On the test set, combining BERTweet with Gemini 3.5 Flash-Lite cuts LLM time and token cost by 62%, but F1 drops from 0.544 to 0.506, a significant loss.

- **Training folds looked better:** there, the same setting saved 56% with no significant loss of F1 (0.622 against 0.635). This did not carry over to the test set.
- **What BERT + LLM still does better:** it makes fewer errors in total (19.1% against 21.8%), because it raises fewer false alarms.
- **What it does worse:** it misses much more sarcasm (recall 0.685 against 0.910). BERTweet is often sure that plainly worded sarcasm is sincere, so Gemini never sees it.

The choice of BERT is also less certain than it looked: BERTweet was best in training, but DeBERTa-v3 scores higher on the test set (part 9). Parts 1 to 8 use held-out predictions on the training set. Parts 9 and 10 use the test set.

## 1. Single models

The LLM alone is the strongest single system (F1 0.635), and BERTweet is the strongest BERT (F1 0.529). All fine-tuned Twitter models beat the trivial and simple rules; BERT-base barely beats "always sarcastic".

| System | Precision | Recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- |
| Always not sarcastic | 0.000 | 0.000 | 0.000 | 0.250\* |
| Always sarcastic | 0.250 | 1.000 | 0.400 | 0.250\* |
| Contains "?" | 0.328 | 0.144 | 0.200 | 0.263\* |
| Contains "?" or an emoji | 0.300 | 0.348 | 0.322 | 0.268\* |
| BERT-base | 0.391 | 0.461 | 0.422 | 0.434 |
| BERTweet | 0.539 | 0.526 | 0.529 | **0.576** |
| Irony RoBERTa | 0.531 | 0.503 | 0.513 | 0.560 |
| Sentiment RoBERTa | 0.511 | 0.544 | 0.525 | 0.567 |
| Gemini 3.5 Flash-Lite alone | **0.582** | 0.699 | **0.635** | 0.483\* |

\* These systems answer only yes or no, so their PR-AUC comes from a single point and cannot be compared with the BERT models' PR-AUC.

Every number in parts 1 to 8 is the mean over the same 5 folds of the training set (3,467 tweets, 25% sarcastic). BERT predictions are always for tweets the model was not trained on, and BERT says "sarcastic" above probability 0.5.

## 2. Effect of threshold tuning

Tuning the threshold does not significantly improve F1 for any of the four BERT models (p from 0.075 to 0.35). It mostly trades precision for recall, so the rest of this report uses 0.5.

![Precision, recall and F1 of four BERT models at every threshold, with 0.5 and the tuned range marked](part2/threshold_curves.png)

| Model | Threshold | Precision | Recall | F1 | F2 | Error rate |
| --- | --- | --- | --- | --- | --- | --- |
| BERT-base | 0.5 | 0.391 | 0.461 | 0.422 | 0.445 | 31.5% |
| BERT-base | tuned, 0.13–0.27 | 0.357 | 0.573 | 0.439 | 0.510 | 36.7% |
| BERTweet | 0.5 | 0.539 | 0.526 | 0.529 | 0.526 | 23.4% |
| BERTweet | tuned, 0.21–0.27 | 0.483 | 0.621 | 0.541 | 0.585 | 26.4% |
| Irony RoBERTa | 0.5 | 0.531 | 0.503 | 0.513 | 0.506 | 23.8% |
| Irony RoBERTa | tuned, 0.05–0.45 | 0.456 | 0.600 | 0.504 | 0.553 | 29.2% |
| Sentiment RoBERTa | 0.5 | 0.511 | 0.544 | 0.525 | 0.536 | 24.5% |
| Sentiment RoBERTa | tuned, 0.33–0.35 | 0.490 | 0.602 | 0.539 | 0.575 | 25.6% |

- **F2 does improve** for all four models (p from 0.003 to 0.033), because F2 gives recall more weight than precision. Tune the threshold if missing sarcasm is the bigger problem.
- **The error rate rises** by 1 to 5 points, because the extra "sarcastic" answers include many false alarms.
- **PR-AUC does not change**, because it does not depend on a threshold.

The tuned threshold is the one with the best F1 on four folds, applied to the fifth. The range shows the five thresholds. P-values are paired t-tests over the five folds.

## 3. Error rates of BERTweet and Gemini

BERTweet is more reliable than Gemini only when it is almost certain a tweet is not sarcastic. When BERTweet says "sarcastic", it is wrong about half the time.

![Missed sarcasm, false alarms and error rate of BERTweet and Gemini, by BERTweet's predicted probability](part3/error_distribution.png)

| BERTweet's probability | Tweets | BERTweet error rate | Gemini error rate |
| --- | --- | --- | --- |
| Below 0.05 | 1,570 | **10.4%** | 14.3% |
| 0.05–0.2 | 723 | 20.5% | 21.0% |
| 0.2–0.5 | 319 | 31.0% | **24.5%** |
| 0.5–0.8 | 227 | 59.5% | **35.7%** |
| 0.8–0.95 | 256 | 57.4% | **28.9%** |
| Above 0.95 | 372 | 31.5% | **23.4%** |
| All tweets | 3,467 | 23.4% | **20.1%** |

- **BERTweet misses more sarcasm:** 411 of 867 sarcastic tweets (47%), against 261 (30%) for Gemini.
- **False alarms are similar:** 399 for BERTweet and 436 for Gemini, out of 2,600 non-sarcastic tweets.
- **Their errors sit in different places:** Gemini raises 159 false alarms on tweets where BERTweet is below 0.05. BERTweet raises none there, but misses 164 sarcastic tweets.

Gemini gives no probability, so its errors are placed at BERTweet's probability for the same tweet.

## 4. Time cost per 1,000 tweets

The BERT models take about 4 seconds for 1,000 tweets. Gemini takes 20 to 46 minutes, which is 330 to 770 times longer than BERTweet.

| Model | Runs on | Time per 1,000 | Tokens per 1,000 (input + output) | API fee per 1,000 |
| --- | --- | --- | --- | --- |
| BERTweet | Laptop GPU (RTX 3050 Ti) | 3.6 s | none | none |
| Irony RoBERTa | Laptop GPU | 3.8 s | none | none |
| Sentiment RoBERTa | Laptop GPU | 3.9 s | none | none |
| Gemini, training tweets | Google API | 1,192 s (20 min) | 98,000 + 127,000 | US$0.35 |
| Gemini, test tweets | Google API | 2,778 s (46 min) | 90,000 + 133,000 | US$0.36 |

- **Gemini's speed varies:** the same model took more than twice as long per tweet on the test set, so parts 8 and 9 report savings as a share instead of minutes.
- **How it was measured:** BERT scored all 3,467 training tweets in batches of 64. Gemini was called for one tweet at a time (584 and 1,400 timed calls); parallel calls would shorten the wait but not reduce tokens.
- **Not included:** the time to fine-tune BERT, and BERT-base, which was not timed. Fees use Google's [paid-tier prices](https://aistudio.google.com/docs/pricing); our runs used the free tier.

## 5. Why combine BERT and the LLM

The LLM alone is more accurate than any BERT we tested, but it is hundreds of times slower, and it spends that time on tweets BERT can already handle. BERTweet is almost certain that 45% of the tweets are not sarcastic, and on those it makes fewer errors than Gemini (10.4% against 14.3%). On the 44% where it is unsure, Gemini is clearly better (25.2% against 34.7%). The two also fail on different tweets: BERTweet is right on 394 of Gemini's 697 errors. It is therefore reasonable to let BERTweet decide the tweets it is sure about and pay for the LLM only on the rest. Compared with the LLM alone, this BERT + LLM system uses 44% of the calls, with higher precision (0.617 against 0.582), lower recall (0.631 against 0.699) and an F1 that is not significantly different (0.622 against 0.635).

| System | Tweets sent to the LLM | Precision | Recall | F1 | Error rate |
| --- | --- | --- | --- | --- | --- |
| BERTweet alone | 0% | 0.539 | 0.526 | 0.529 | 23.4% |
| Gemini alone | 100% | 0.582 | **0.699** | **0.635** | 20.1% |
| BERTweet + Gemini, band 0.05–0.95 | 44% | **0.617** | 0.631 | 0.622 | **19.2%** |

**How the system works:** BERTweet scores every tweet. If its probability lies inside the band [lo, hi], Gemini decides; outside the band, BERTweet decides.

**One weak spot:** when BERTweet is almost certain a tweet is sarcastic (11% of tweets), it is still wrong more often than Gemini (31.5% against 23.4%).

**On the test set:** the case is weaker. The savings hold, but F1 falls significantly below Gemini alone (part 9).

## 5b. Ablation: changing only the BERT model

On the training folds, BERTweet is the best BERT for this system. On the test set, DeBERTa-v3 scores higher (part 9). With the same band in training, BERTweet gives the highest F1 and F2 of the six models, and it is the only one whose F1 is not significantly below Gemini alone.

### Same band for every model

Only the BERT model changes here. The band (0.05–0.95), Gemini's labels, the 0.5 threshold and the training folds stay the same. Bold differences are significant (95% interval excludes 0).

| BERT model | Sent to the LLM | Precision | Recall | F1 | F2 | Error rate | F1 vs BERTweet | F1 vs Gemini alone |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **BERTweet** | 44% | 0.617 | 0.631 | **0.622** | **0.627** | **19.2%** | – | −0.013 |
| Sentiment RoBERTa | 35% | 0.604 | 0.613 | 0.607 | 0.610 | 19.8% | −0.015 | **−0.028** |
| Irony RoBERTa | 32% | 0.627 | 0.574 | 0.598 | 0.583 | 19.3% | **−0.024** | **−0.037** |
| BERT-base | 55% | 0.568 | 0.613 | 0.589 | 0.603 | 21.3% | **−0.033** | **−0.046** |
| DeBERTa-v3 | 28% | 0.636 | 0.550 | 0.580 | 0.560 | 19.6% | **−0.042** | **−0.055** |
| Twitter-RoBERTa | 28% | 0.630 | 0.531 | 0.574 | 0.547 | 19.7% | **−0.048** | **−0.061** |
| No BERT (Gemini alone) | 100% | 0.582 | 0.699 | 0.635 | 0.672 | 20.1% | +0.013 | – |

- **BERTweet against the others:** its F1 is significantly higher than every model except Sentiment RoBERTa.
- **BERT-base:** it sends the most tweets to Gemini (55%) and still has a lower F1 than BERTweet, so more LLM calls do not make up for a weaker BERT.
- **One limit of this test:** the same band sends a different share of tweets for each model, because some models are sure more often. BERTweet's lead over the four models that send fewer tweets may partly come from its extra LLM calls.

### Same LLM budget for every model

To remove that limit, each model now sends the same share of tweets: the ones it is least sure about. BERTweet and Sentiment RoBERTa stay at the top.

![F1 and F2 of six BERT models combined with Gemini, by share of tweets sent to Gemini](part5b/bert_ablation.png)

| BERT model | BERT alone | 10% sent | 25% sent | 50% sent |
| --- | --- | --- | --- | --- |
| BERTweet | **0.529** | **0.556** | 0.587 | 0.628 |
| Sentiment RoBERTa | 0.525 | 0.553 | **0.592** | **0.629** |
| Irony RoBERTa | 0.513 | 0.542 | 0.583 | 0.617 |
| Twitter-RoBERTa | 0.500 | 0.527 | 0.567 | 0.610 |
| DeBERTa-v3 | 0.474 | 0.522 | 0.567 | 0.617 |
| BERT-base | 0.422 | 0.454 | 0.503 | 0.570 |

- **Compared with BERTweet:** BERT-base is significantly worse at every budget, and Twitter-RoBERTa at 10%. The other differences are not significant.
- **The gap closes as the LLM does more:** F1 ranges from 0.422 to 0.529 without the LLM, but only from 0.570 to 0.629 when half the tweets are sent.

Both tests use the training folds. Part 9 repeats them on the test set, with a different winner.

## 5c. Ablation: which tweets go to the LLM

Sending the tweets BERTweet is least sure about works clearly better than sending the same number at random. F1 is 0.622 against 0.579, so the gain comes from choosing the right tweets, not only from using Gemini.

Every row sends 44% of the tweets to Gemini. Only the choice of tweets changes. Bold differences are significant (95% interval excludes 0).

| Tweets sent to Gemini | Precision | Recall | F1 | F2 | Error rate | F1 vs our band (95% interval) |
| --- | --- | --- | --- | --- | --- | --- |
| **Least sure (our band)** | 0.617 | 0.631 | **0.622** | **0.627** | **19.2%** | – |
| Random | 0.561 | 0.603 | 0.579 | 0.593 | 21.9% | **−0.043** (−0.071 to −0.015) |
| Most sure | 0.509 | 0.559 | 0.532 | 0.548 | 24.6% | **−0.090** (−0.120 to −0.060) |

![F1 and F2 when Gemini gets the least sure, random or most sure tweets, by share of tweets sent](part5c/routing.png)

- **Random choice never caught up:** the random row is the mean of 2,000 random draws. The best of them reached an F1 of 0.609, still below our band.
- **Why it works:** our band sends Gemini 529 of BERTweet's errors, against 358 for a random choice. After counting the new errors Gemini adds, our band removes 145 errors and a random choice removes 51.
- **Sending the most sure tweets makes things worse:** Gemini then adds 43 more errors than it fixes.

## 5d. Ablation: who decides inside the band

Inside the band, trusting Gemini alone gives the best F1. A model trained to combine both answers made exactly the same decisions as Gemini, so BERTweet's answer adds nothing there.

The band, and so the LLM cost, is the same in every row. Outside the band BERTweet always decides. Bold differences are significant.

| Who decides inside the band | Precision | Recall | F1 | F2 | Error rate | F1 vs our rule | F2 vs our rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Gemini (our rule)** | 0.617 | 0.631 | **0.622** | 0.627 | **19.2%** | – | – |
| Logistic regression on both outputs | 0.617 | 0.631 | **0.622** | 0.627 | **19.2%** | 0.000 | 0.000 |
| Sarcastic if either says so | 0.537 | **0.701** | 0.606 | **0.659** | 22.9% | **−0.016** | **+0.032** |
| Sarcastic only if both say so | **0.663** | 0.456 | 0.534 | 0.483 | 19.7% | **−0.088** | **−0.144** |
| BERTweet (no LLM) | 0.539 | 0.526 | 0.529 | 0.526 | 23.4% | **−0.093** | **−0.101** |

- **Why Gemini wins:** the two disagree on 537 tweets in the band. When only Gemini says sarcastic, 53% of the tweets are sarcastic. When only BERTweet says so, 24% are, about the same as in the whole training set (25%).
- **What the logistic regression found:** it would overrule a "no" from Gemini only if BERTweet's probability were above about 0.96, which is already outside the band.
- **If missed sarcasm matters most:** flagging a tweet when either says so raises recall to 0.701, the same level as Gemini alone (0.699), for 44% of the calls. The price is more false alarms: the error rate rises to 22.9%, against 20.1% for Gemini alone. This gain did not hold on the test set (part 9).

The logistic regression takes BERTweet's probability and Gemini's answer as inputs. It is trained on four folds and applied to the fifth. Parts 5c and 5d use the training folds. Part 9 repeats both on the test set, where the results are weaker. The main system keeps the original rule.

## 6. Models used, and why BERTweet

We use BERTweet (`vinai/bertweet-base`) as the BERT and Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) as the LLM.

| Candidate | Precision | Recall | F1 (± std) | PR-AUC |
| --- | --- | --- | --- | --- |
| **BERTweet** | 0.539 | 0.526 | **0.529 ± 0.017** | **0.576** |
| Sentiment RoBERTa | 0.511 | **0.544** | 0.525 ± 0.036 | 0.567 |
| Irony RoBERTa | 0.531 | 0.503 | 0.513 ± 0.034 | 0.560 |
| Twitter-RoBERTa | **0.550** | 0.464 | 0.500 ± 0.054 | 0.546 |
| DeBERTa-v3 | 0.537 | 0.448 | 0.474 ± 0.060 | 0.551 |
| BERT-base | 0.391 | 0.461 | 0.422 ± 0.022 | 0.434 |

**Why BERTweet:**

- **Best scores, and the most stable:** it has the highest F1 and PR-AUC of six candidates, and the smallest F1 variation between folds.
- **Best or tied with the LLM:** it gives the best combined F1 in the fixed band and stays within 0.005 of the best at equal budgets (part 5b).
- **Made for tweets:** it has the same architecture as BERT-base but was pre-trained on English tweets ([Nguyen et al., 2020](https://arxiv.org/abs/2005.10200)).
- **The limit of this evidence:** only BERT-base is significantly worse after correcting for multiple tests. The other Twitter models are close, so BERTweet is a reasonable choice rather than a proven winner. On the test set, DeBERTa-v3 scores higher (part 9).

**How BERT was trained:** 4 epochs, learning rate 2e-5, batch size 32, class-weighted loss, one random seed.

**How the LLM was asked:** one tweet per call, without examples or fine-tuning. The prompt asks for the surface sentiment, the author's real intention and whether the two contradict, then a yes or no. We chose Flash-Lite because its free tier allowed about 500 calls a day, against 20 for Gemini 3.5 Flash.

## 7. BERT + LLM against the LLM alone: effect of the band

On the training folds, wide bands match the LLM's F1 with fewer calls, and searched bands significantly beat it on F2. Neither result holds on the test set (part 9). Narrow bands, and bands that start at 0.5, stay well below the LLM alone even in training.

### Fixed bands

| Band | Sent to the LLM | Recall | F1 | F2 | F1 difference from the LLM (95% interval) |
| --- | --- | --- | --- | --- | --- |
| Gemini alone | 100% | 0.699 | 0.635 | 0.672 | – |
| BERTweet alone | 0% | 0.526 | 0.529 | 0.526 | −0.106 (−0.137 to −0.072) |
| 0.4–0.6 | 5% | 0.536 | 0.542 | 0.538 | −0.093 (−0.124 to −0.062) |
| 0.3–0.7 | 10% | 0.542 | 0.552 | 0.545 | −0.083 (−0.114 to −0.052) |
| 0.2–0.8 | 16% | 0.557 | 0.568 | 0.561 | −0.067 (−0.096 to −0.039) |
| 0.1–0.9 | 27% | 0.585 | 0.595 | 0.588 | −0.040 (−0.064 to −0.016) |
| **0.05–0.95** | 44% | 0.631 | 0.622 | 0.627 | −0.013 (−0.033 to +0.008) |
| 0.5–0.6 | 2% | 0.513 | 0.529 | 0.519 | −0.106 (−0.137 to −0.072) |
| 0.5–0.7 | 4% | 0.496 | 0.526 | 0.507 | −0.109 (−0.139 to −0.074) |
| 0.5–0.8 | 7% | 0.482 | 0.524 | 0.497 | −0.111 (−0.141 to −0.076) |
| 0.5–0.9 | 10% | 0.467 | 0.530 | 0.489 | −0.105 (−0.133 to −0.071) |

- **Bands around 0.5:** every step wider improves recall, F1 and F2. Only 0.05–0.95 is not significantly below the LLM alone on F1; it is still below on F2 (−0.045, −0.068 to −0.020).
- **Bands starting at 0.5:** F1 stays at BERTweet's level and recall falls. Gemini only checks tweets BERTweet already called sarcastic, so it removes false alarms (precision rises from 0.539 to 0.629) but cannot recover missed sarcasm.

### Searching lo and hi in [0, 1]

We tried all 253 pairs from 23 values of lo and hi. The best pair on four folds was scored on the fifth, so the results below are not inflated by the search.

| Searched for | Bands chosen | Sent to the LLM | Recall | F1 | F2 | Difference from the LLM (95% interval) |
| --- | --- | --- | --- | --- | --- | --- |
| Best F1 | 0.02–0.95 in four folds, 0–0.95 in one | 85% | 0.734 | **0.639** | 0.692 | F1 +0.004 (−0.008 to +0.015), F2 +0.020 (+0.008 to +0.035) |
| Best F2 | 0–0.5 in all five folds | 75% | **0.814** | 0.624 | **0.726** | F1 −0.011 (−0.027 to +0.005), F2 +0.054 (+0.036 to +0.073) |

![F1, F2 and share of tweets sent to Gemini for every pair of lo and hi](part7/band_grid.png)

- **A low lo matters most:** BERTweet's misses sit at low probabilities, so the LLM has to see those tweets. That is also where most tweets are, which makes it expensive.
- **The best hi is below 1:** letting BERTweet keep the tweets it is most sure are sarcastic raises recall, because it catches sarcasm that Gemini misses.

The heatmaps show the mean over all five folds, so their best cells look slightly better than the tested results in the table.

### Why we use 0.05–0.95

The main band is the one that fits a simple budget: send at most half of the tweets to the LLM, starting with those BERTweet is least sure about. We first set it by hand. With a 50% limit, the widest band around 0.5 and the search for the best F1 then both chose 0.05–0.95 in all five folds.

| BERTweet's probability | Who decides | Training: BERTweet / Gemini error rate | Test: BERTweet / Gemini error rate |
| --- | --- | --- | --- |
| Below 0.05 | BERTweet | **10.4%** / 14.3% | **7.3%** / 15.1% |
| 0.05–0.95 | Gemini | 34.7% / **25.2%** | 35.7% / **27.3%** |
| Above 0.95 | BERTweet | 31.5% / **23.4%** | 45.8% / **33.5%** |

- **The lower limit, 0.05, is well supported for total errors:** below it BERTweet makes fewer errors than Gemini, and inside the band Gemini makes fewer. Both hold on the test set. It is not the best choice for recall, because BERTweet's errors below 0.05 are all missed sarcasm.
- **The upper limit, 0.95, is a cost choice:** above it Gemini makes fewer errors. In training, raising the limit to 1 would send 11% more tweets without improving F1 (0.616 against 0.622).
- **Why not the band with the best training score:** 0.02–0.95 and 0–0.5 were chosen because they beat Gemini on F2 in training, and both were significantly worse than Gemini on the test set (part 9). A budget rule uses only BERTweet's probabilities, so it cannot fit the scores by chance.

The band is therefore a way to trade recall for lower cost, not a way to beat the LLM. The test columns were added afterwards as a check and were not used to choose the band.

## 8. Time and token savings

With BERTweet deciding the tweets it is sure about, **we can reduce LLM time and token cost by 56%** with no significant loss of F1 on the training folds (0.622 against 0.635). On the test set the saving is 62%, but the F1 loss becomes significant (part 9).

![F1 and F2 of BERT + LLM by share of LLM time saved, compared with the LLM alone and BERT alone](part8/savings.png)

| Goal | Band | Time saved | Tokens saved | F1 | F1 difference (95% interval) | F2 difference (95% interval) |
| --- | --- | --- | --- | --- | --- | --- |
| Save the most without a significant F1 loss | 0.06–0.94 | 61% | 62% | 0.617 | −0.018 (−0.040 to +0.004) | −0.055 (−0.078 to −0.029) |
| **Main setting** | 0.05–0.95 | **56%** | **56%** | 0.622 | −0.013 (−0.033 to +0.008) | −0.045 (−0.068 to −0.020) |
| Stay close to the LLM's F1 | 0.04–0.96 | 48% | 49% | 0.630 | −0.005 (−0.024 to +0.013) | −0.030 (−0.052 to −0.008) |
| Beat the LLM on F2 | 0.02–0.95 | 15% | 15% | 0.639 | +0.004 (−0.008 to +0.015) | **+0.020 (+0.008 to +0.035)** |

- **Where BERT + LLM wins in training:** the same F1 level for about half the LLM cost, or a significantly better F2 for 15% less. The band chosen for F2 in part 7 (0–0.5) gains more F2 (+0.054) with 25% fewer calls.
- **Where it does not:** it never beats the LLM significantly on F1, and the settings that save about half lose F2. "Not significant" also does not prove the F1 scores are equal: the main setting could be up to 0.033 lower.
- **Why a share and not minutes:** Gemini's time per tweet doubled between runs (part 4), but the share of calls saved stays the same. BERTweet's own time is included and costs only 0.3 points.

Bands are chosen on four folds and scored on the fifth; the band shown is the one most folds chose. Tokens are estimated from tweet length, because the first calls were not logged.

## 9. Results on the test set

The savings from part 8 hold on the test set, but the F1 and F2 results do not. With every band, BERT + LLM is significantly below Gemini alone on both scores.

![F1 and F2 difference between BERT + LLM and Gemini alone for five bands, on the training folds and on the test set](part9/test_vs_train.png)

| System | Sent to the LLM | Precision | Recall | F1 | F2 | Error rate |
| --- | --- | --- | --- | --- | --- | --- |
| Gemini alone | 100% | 0.388 | 0.910 | **0.544** | **0.717** | 21.8% |
| BERTweet alone | 0% | 0.336 | 0.580 | 0.426 | 0.507 | 22.4% |
| Band 0.06–0.94 | 34% | 0.395 | 0.665 | 0.495 | 0.585 | 19.4% |
| **Band 0.05–0.95 (main)** | 38% | **0.401** | 0.685 | 0.506 | 0.600 | **19.1%** |
| Band 0.04–0.96 | 44% | 0.396 | 0.695 | 0.505 | 0.604 | 19.5% |
| Band 0.02–0.95 | 61% | 0.371 | 0.795 | 0.506 | 0.647 | 22.1% |
| Band 0–0.5 | 75% | 0.313 | **0.930** | 0.469 | 0.667 | 30.1% |

### Same result as part 8?

Differences from Gemini alone, with part 8's training result first. Bold means significant.

| Band | Time saved: training / test | F1: training / test | F2: training / test | Same conclusion? |
| --- | --- | --- | --- | --- |
| 0.06–0.94 | 61% / 66% | −0.018 / **−0.049** | **−0.055** / **−0.132** | Only F2 |
| 0.05–0.95 (main) | 56% / 62% | −0.013 / **−0.039** | **−0.045** / **−0.117** | Only F2 |
| 0.04–0.96 | 48% / 56% | −0.005 / **−0.040** | **−0.030** / **−0.113** | Only F2 |
| 0.02–0.95 | 15% / 39% | +0.004 / **−0.038** | **+0.020** / **−0.070** | No |
| 0–0.5 | 24% / 25% | −0.011 / **−0.076** | **+0.054** / **−0.050** | No |

- **What holds:** the main band saves 62% of LLM time and tokens. It also makes fewer errors in total than Gemini alone (19.1% against 21.8%, p = 0.006), because it raises fewer false alarms.
- **What does not hold:** F1 is no longer level with Gemini, and the two bands that beat it on F2 in training now lose on F2.
- **Why:** Gemini finds far more sarcasm in the test set (recall 0.91, against 0.70 in training). Below probability 0.05, where BERTweet decides alone, BERTweet misses 52 sarcastic tweets and Gemini would miss only 5. In training it was 164 against 66.

The bands were fixed on the training set and the test set was scored once, so no band was changed after seeing these results. BERTweet was retrained on all 3,467 training tweets. F1 is lower here than in training for every system, partly because only 14% of the 1,400 test tweets are sarcastic, against 25%.

### Do the ablations of parts 5c and 5d hold?

Partly. On the test set, our band still makes significantly fewer errors than a random choice, but its F1 lead is no longer significant. Inside the band, no other rule is significantly better than Gemini alone on F1.

Bold differences are significant (95% interval excludes 0).

**Which tweets go to the LLM** (38% sent in every row):

| Tweets sent to Gemini | Precision | Recall | F1 | Error rate | F1 vs our band (95% interval) | Error rate vs our band, in points (95% interval) |
| --- | --- | --- | --- | --- | --- | --- |
| **Least sure (our band)** | **0.401** | 0.685 | **0.506** | **19.1%** | – | – |
| Random | 0.359 | 0.706 | 0.476 | 22.2% | −0.029 (−0.071 to +0.016) | **+3.0** (+0.6 to +5.2) |
| Most sure | 0.345 | **0.710** | 0.464 | 23.4% | −0.041 (−0.085 to +0.004) | **+4.3** (+2.0 to +6.6) |

**Who decides inside the band:**

| Who decides | Precision | Recall | F1 | F2 | Error rate | F1 vs our rule | F2 vs our rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Gemini (our rule)** | 0.401 | 0.685 | 0.506 | **0.600** | 19.1% | – | – |
| Logistic regression on both outputs | 0.401 | 0.685 | 0.506 | **0.600** | 19.1% | 0.000 | 0.000 |
| Sarcastic if either says so | 0.313 | **0.695** | 0.432 | 0.559 | 26.1% | **−0.074** | **−0.041** |
| Sarcastic only if both say so | **0.469** | 0.570 | **0.515** | 0.547 | **15.4%** | +0.009 | **−0.053** |
| BERTweet (no LLM) | 0.336 | 0.580 | 0.426 | 0.507 | 22.4% | **−0.080** | **−0.093** |

- **Holds:** the band sends Gemini more of BERTweet's errors than a random choice does (190 against 119). It removes 45 errors overall, and a random choice only 2. The logistic regression again makes exactly the same decisions as Gemini.
- **Weaker:** Gemini misses little sarcasm in the test set, so even randomly sent tweets recover much of it. This is why the F1 gap shrinks.
- **Does not hold:** flagging a tweet when either says so no longer raises recall much (0.695 against 0.685) and adds many false alarms. When only BERTweet says sarcastic, just 2% of the tweets are.
- **New:** flagging only when both say so makes the fewest errors (15.4%), but it misses more sarcasm. This did not appear in training, so we do not adopt it.

The ablations were designed after the test results above were known. They are a check only, and the system was not changed.

### Does the BERT model ablation of part 5b hold?

No. BERTweet was the best BERT in training, but DeBERTa-v3 scores highest on the test set. With the same band, DeBERTa-v3 + Gemini reaches an F1 of 0.540, close to Gemini alone (0.544), with 32% of the LLM calls.

Only the BERT model changes. Each model was trained on all training tweets with the same settings, and the band stays 0.05–0.95. Bold differences are significant (95% interval excludes 0).

| BERT model | F1 of BERT alone | Sent to the LLM | Recall | F1 | F2 | Error rate | F1 vs BERTweet | F1 vs Gemini alone |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeBERTa-v3 | **0.472** | 32% | 0.680 | 0.540 | 0.616 | **16.6%** | +0.034 | −0.004 |
| BERT-base | 0.322 | 90% | 0.855 | 0.526 | 0.684 | 22.0% | +0.021 | **−0.018** |
| Sentiment RoBERTa | 0.414 | 31% | 0.710 | 0.511 | 0.614 | 19.4% | +0.005 | −0.033 |
| **BERTweet (our choice)** | 0.426 | 38% | 0.685 | 0.506 | 0.600 | 19.1% | – | **−0.039** |
| Irony RoBERTa | 0.394 | 36% | 0.735 | 0.452 | 0.588 | 25.5% | **−0.054** | **−0.092** |
| Twitter-RoBERTa | 0.372 | 34% | 0.655 | 0.450 | 0.554 | 22.9% | **−0.055** | **−0.094** |
| No BERT (Gemini alone) | – | 100% | **0.910** | **0.544** | **0.717** | 21.8% | **+0.039** | – |

With the same LLM budget for every model, the F1 scores are:

| BERT model | 10% sent | 25% sent | 50% sent |
| --- | --- | --- | --- |
| DeBERTa-v3 | **0.503** | **0.544** | **0.533** |
| Sentiment RoBERTa | 0.463 | 0.483 | 0.526 |
| BERTweet | 0.436 | 0.479 | 0.513 |
| Irony RoBERTa | 0.415 | 0.433 | 0.471 |
| Twitter-RoBERTa | 0.406 | 0.448 | 0.472 |
| BERT-base | 0.359 | 0.389 | 0.451 |

- **How strong DeBERTa-v3's lead is:** it makes significantly fewer errors than BERTweet with the same band (16.6% against 19.1%, p = 0.007). Its F1 is significantly higher when 10% or 25% of the tweets are sent, but not with the same band (+0.034, −0.007 to +0.077) or at 50%.
- **What still holds:** BERTweet is significantly better than Irony RoBERTa and Twitter-RoBERTa with the same band, and better than BERT-base at every equal budget.
- **BERT-base is a special case:** it is unsure about 90% of the test tweets, so that row is mostly Gemini's own answers.
- **Why we keep BERTweet:** it was chosen on the training folds, and switching now would mean choosing a model from test results. DeBERTa-v3 was also the least stable model in training (F1 0.474 ± 0.060), and each model was trained with only one random seed. Several seeds would be needed to tell which of the two is better.

## 10. Error analysis on the test set

BERTweet judges a tweet by its wording, while Gemini looks for a hidden meaning. This explains what each one misses. All counts and examples here are test tweets, with the main band 0.05–0.95.

| Outcome | Sarcastic | Not sarcastic |
| --- | --- | --- |
| Both right | 135 | 892 |
| Only BERT + LLM right | 2 | 103 |
| Only Gemini alone right | 47 | 21 |
| Both wrong | 16 | 184 |

### What one misses and the other gets

**BERT + LLM misses sarcasm written like a normal sentence; Gemini alone sees sarcasm in sincere sentences.**

| Who is wrong | Tweet (Id) | True label | BERTweet | Gemini |
| --- | --- | --- | --- | --- |
| BERT + LLM | Politicians are so honest it melts my heart (738) | Sarcastic | 0.01 | Sarcastic |
| BERT + LLM | I live for the great British weather! (723) | Sarcastic | 0.04 | Sarcastic |
| Gemini alone | I don't mind getting up at 5am for work. As long as customers are not stressed I quite enjoy it. (1271) | Not sarcastic | 0.02 | Sarcastic |
| Gemini alone | So looking forward to our training event today (1184) | Not sarcastic | 0.02 | Sarcastic |

The first two need knowledge of politicians and British weather, not a special word. BERTweet is sure they are sincere, so Gemini is never asked.

The counts support this. An obvious cue here means a "?" or an opening such as "oh", "wow", "ah" or "well":

| Error | With an obvious cue | Without | p |
| --- | --- | --- | --- |
| BERTweet misses sarcasm | 22% | 50% | < 0.001 |
| BERTweet raises a false alarm | 36% | 16% | < 0.001 |
| Gemini misses sarcasm | 7% | 10% | 0.60 |
| Gemini raises a false alarm | 29% | 23% | 0.08 |

Cues change BERTweet's answers strongly and Gemini's little. The training folds show the same pattern.

### What both get wrong

Of the 200 shared errors, 184 are false alarms. We looked at two causes.

| Cause | Tweet (Id) | True label | BERTweet | Gemini |
| --- | --- | --- | --- | --- |
| Misled by an obvious cue | That isn’t one of your shots is it mate!? (802) | Not sarcastic | 0.83 | Sarcastic |
| Misled by an obvious cue | Oh goodness we are a bit thin aren’t we 😳 (1130) | Not sarcastic | 0.98 | Sarcastic |
| Needs context: too short | good for her (61) | Not sarcastic | 0.51 | Sarcastic |
| Needs context: domain knowledge | I think I am going to stop watching football in North London! (1369) | Not sarcastic | 0.76 | Sarcastic |

How often a sincere tweet is flagged by both systems:

| Kind of tweet | This kind | All other tweets | p | Same in training? |
| --- | --- | --- | --- | --- |
| Contains "?" | 24.5% | 14.4% | 0.01 | Same direction, not significant |
| Opens with oh, wow, ah, well… | 29.5% | 14.6% | 0.003 | Yes |
| Football, politics or Covid | 22.3% | 13.9% | 0.003 | Same direction, not significant |
| At most 6 words | 16.9% | 15.2% | 0.59 | No, fewer false alarms |

- **Misled by an obvious cue:** this is the clearest shared weakness. Questions and openings such as "oh" can signal sarcasm, so both systems also flag sincere tweets that use them.
- **May need domain knowledge:** tweets about football, politics or Covid are flagged more often. Some refer to a match or news event that the tweet does not explain. We find these tweets by keywords, so the result is about the topic. It does not show that every such tweet needs outside knowledge.
- **Too short:** the test set does not confirm this one. Only 4 sarcastic test tweets have 6 words or fewer. In training, both systems missed short sarcasm more often (37% against 25%, p = 0.03).
- **Not explained:** 105 of the 200 shared errors fit none of these kinds.

A tweet counts as football, politics or Covid if it contains at least one word from a fixed list, such as "Chelsea", "penalty", "government", "Brexit", "booster" or "mask". The list is in `error_cases.py`. It matches 281 test tweets, 211 of them sincere. About 10 matches are clearly wrong, such as "match" in a tweet about hair colour. Without them the result is almost the same (22.7% against 13.8%, p = 0.003). Tweets on these topics that use none of the words are missed. The word lists were completed after reading test tweets, which is why each pattern was also checked on the training folds. P-values are not corrected for testing several patterns.

## Rerunning each part

Everything behind this report is in the project's `results` folder. Each part has its own script, and its tables and figures go into a folder with the same number. No script calls the LLM or trains a model.

| Part | Script | Output folder |
| --- | --- | --- |
| Prepare the input files | `prepare_inputs.py` | `inputs` |
| 1. Single models | `single_models.py` | `part1` |
| 2. Threshold tuning | `threshold.py` | `part2` |
| 3. Error rates | `error_rates.py` | `part3` |
| 4. Time cost | `time_cost.py` | `part4` |
| 5. Why combine | `why_combine.py` | `part5` |
| 5b. Different BERT models | `bert_ablation.py` | `part5b` |
| 5c. Which tweets go to the LLM | `routing_ablation.py` | `part5c` |
| 5d. Who decides inside the band | `decider_ablation.py` | `part5d` |
| 6. Model choice | `model_choice.py` | `part6` |
| 7. Bands | `bands.py` | `part7` |
| 8. Savings | `savings.py` | `part8` |
| 9. Test set | `test_set.py` | `part9` |
| 9. Ablations on the test set | `test_ablations.py` | `part9b` |
| 10. Error cases | `error_cases.py` | `part10` |

To run a part on other files, give it another input folder, output folder or BERT model:

```
python bands.py --inputs my_inputs --out my_results --base roberta
```

To retrain BERTweet on a new computer, first request access to `vinai/bertweet-base` on Hugging Face, which now restricts downloads. On a computer that already has the model, set `HF_HUB_OFFLINE=1` before running `roberta_baseline.py`. We did this for the test run.
