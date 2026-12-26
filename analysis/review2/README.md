# Supplementary checks for the BERTweet–Gemini cascade

These checks use the English Task A inputs at model commit `2722925`. The original experiment and the [team report](../../results/report.md) remain unchanged. No script prompts Gemini, fine-tunes an encoder or selects a model on the test set.

## Reproduce

From the repository root, run these commands in a Python environment with the packages listed below. The first two commands regenerate the eight CSV files here. The third checks the outputs, validates group separation, and checks the exact test against enumeration on a small example.

```shell
python -m analysis.review2.predictions
python -m analysis.review2.features
python -m unittest analysis.review2.test_review -v
```

Tested with Python 3.12.10, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0, Matplotlib 3.11.2 and vaderSentiment 3.3.2. The feature script verifies the original five-fold scores before running the supplementary checks. Solver or splitter versions can affect reproducibility.

## Prediction checks

- [Paired F1 comparisons](paired.csv) use the fixed interval [0.05, 0.95] and the 1,400 test labels. We reuse the team's 2,000 paired bootstrap resamples for the percentile intervals. The additional two-sided randomization test swaps each pair of predictions with probability 1/2. Only disagreements matter. Within each reference class, binomial counts give the number of swaps, and we count absolute F1 gaps at least as large as observed, including ties. Against Gemini, the exact p-value is 0.0500252 while the percentile interval narrowly excludes zero. The two procedures give different decisions at 5%. The original screening criterion uses the interval.
- [Duplicate sensitivity](duplicates.csv) re-scores the original five validation folds after excluding 18 rows in eight repeated-text groups spanning folds, then all 20 rows with repeated text. Group keys ignore case and normalize whitespace. This changes the scoring sample only. It cannot remove exposure during training or detect shared authors.
- [Extra calls](extra_calls_cv.csv) explores a follow-up on training predictions only. We retain the original 1,525 routed rows and spend 208 additional calls on tweets below 0.05, up to half of 3,467 tweets in aggregate. We rank by either BERTweet or sentiment-tuned RoBERTa, using existing out-of-fold scores and breaking ties by input order. The latter recovers 26 sarcastic tweets and creates 24 false alarms versus 14 and 30. This comparison excludes second-encoder cost and needs independent validation.
- [Repeat fit](same_seed.csv) uses the unedited-text column from the separate cue-removal run. Both fits share a seed. These observations cannot estimate variation across seeds.
- [Topics](topics.csv) decomposes the original post hoc keyword pattern into overlapping categories. There are 39 unique matched disagreements out of 173. Category counts cannot be added. These are descriptive comparisons.

## Feature checks

[Grouped nested validation](nested.csv) uses training data only. A, B and C use the original class-balanced logistic regression, candidate grid and positive-class F1 at 0.5. Five stratified outer folds hold out normalized text groups. Each four-fold inner search keeps the same grouping and maximizes mean average precision (AP). The vocabulary, scaling and chi-square ranking are fit only on the fitting partition. Mean outer AP is 0.351 for A, 0.354 for B and 0.373 for C. B picks 500 features three times and 1,000 twice. This check changes both the grouping and tuning protocol. It does not estimate the separate contribution of either change or validate encoder training.

[Odds ratios](effects.csv) use the original Set C fit with inverse regularization strength 0.3. Each of the 200 bootstrap refits uses its own maximum-absolute scaling factor to convert coefficients back to input units before taking percentiles. A step is one count or 0.1 for a share, rate or sentiment score. The [Pearson correlations](correlations.csv) cover all 24 engineered features. Holding correlated features fixed can give unrealistic contrasts, especially for sentiment components and their product. Interpret the coefficients as model associations.
