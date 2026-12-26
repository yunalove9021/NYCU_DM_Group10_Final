"""Small, offline regression tests for the supplementary checks."""

import itertools
import unittest
from fractions import Fraction

import numpy as np
import pandas as pd

from .features import HERE, grouped_splits
from .predictions import exact_swap, inputs


class ReviewTests(unittest.TestCase):
    def test_exact_swap_against_enumeration(self):
        # Enumerate individual swaps, independently of the binomial shortcut.
        y = np.array([0, 0, 0, 1, 1, 1, 1])
        a = np.array([1, 0, 0, 1, 0, 1, 1])
        b = np.array([0, 1, 0, 0, 0, 0, 1])

        def score(labels):
            return Fraction(int(2 * (y * labels).sum()), int(y.sum() + labels.sum()))

        reference = abs(score(a) - score(b))
        count = 0
        for mask in itertools.product([False, True], repeat=len(y)):
            gap = abs(score(np.where(mask, a, b)) - score(np.where(mask, b, a)))
            count += gap >= reference
        self.assertEqual(exact_swap(y, a, b), count / 2 ** len(y))
        self.assertEqual(exact_swap(y, a, b), exact_swap(y, b, a))
        self.assertEqual(exact_swap(y, a, a), 1.0)

    def test_saved_comparison(self):
        _, y, _, _, pred = inputs("test")
        stored = pd.read_csv(HERE / "paired.csv").set_index("reference")
        for name in ("BERTweet", "Gemini"):
            expected = exact_swap(y, pred["cascade"], pred[name])
            self.assertAlmostEqual(expected, stored.loc[name, "exact_p"], places=9)
        self.assertEqual((pred["cascade"] != pred["Gemini"]).sum(), 173)

    def test_group_separation_and_coverage(self):
        data, y, *_ = inputs("train")
        groups = data.tweet.str.casefold().str.split().str.join(" ").to_numpy()
        coverage = np.zeros(len(y), int)
        for tr, va in grouped_splits(y, groups, 5):
            self.assertTrue(set(groups[tr]).isdisjoint(groups[va]))
            coverage[va] += 1
            for train, valid in grouped_splits(y[tr], groups[tr], 4):
                self.assertTrue(set(groups[tr[train]]).isdisjoint(groups[tr[valid]]))
        np.testing.assert_array_equal(coverage, np.ones(len(y), int))

    def test_output_invariants(self):
        scores = pd.read_csv(HERE / "nested.csv")
        self.assertEqual(len(scores), 15)
        for _, group in scores.groupby("model"):
            self.assertEqual(group.n_valid.sum(), 3467)
        table = pd.read_csv(HERE / "effects.csv")
        self.assertEqual(table.feature.nunique(), 24)
        self.assertTrue((table.lo <= table.hi).all())
        extra = pd.read_csv(HERE / "extra_calls_cv.csv")
        self.assertTrue((extra.total_calls == 3467 // 2).all())
        self.assertTrue((extra.additional_calls == 208).all())
