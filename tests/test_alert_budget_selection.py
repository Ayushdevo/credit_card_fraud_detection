import unittest
import numpy as np
from alert_budget import alert_budget_threshold

class AlertBudgetTests(unittest.TestCase):
    def test_score_ties_not_split_and_smaller_budget_wins_recall_ties(self):
        labels = [0, 1, 1, 0, 0]
        scores = [.95, .9, .9, .8, .3]
        self.assertIsNone(alert_budget_threshold(labels, scores, .4)["threshold"])
        result = alert_budget_threshold(labels, scores, .8)
        self.assertEqual(result["threshold"], .9)
        self.assertEqual(result["alerts"], 3)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["recall"], 1)
        self.assertAlmostEqual(result["precision"], 2 / 3)
    def test_matches_brute_force_on_discrete_probabilities(self):
        rng = np.random.default_rng(32)
        labels = np.r_[0, 1, rng.integers(0, 2, 100)]
        scores = rng.integers(0, 11, size=len(labels)) / 10
        for rate in (0, .01, .1, .4, 1):
            candidates = [(0, 0)]
            for score in np.unique(scores):
                mask = scores >= score
                if mask.mean() <= rate:
                    candidates.append((int(labels[mask].sum()), -int(mask.sum())))
            hits, negative_alerts = max(candidates)
            result = alert_budget_threshold(labels, scores, rate)
            self.assertEqual((result["true_positives"], result["alerts"]), (hits, -negative_alerts))
    def test_invalid_inputs(self):
        for bad in (True, np.nan, -1, 2):
            with self.assertRaises(ValueError):
                alert_budget_threshold([0,1],[.1,.9],bad)
        for labels, scores in (([0,True],[.1,.9]), ([0,1],[.1,True]), ([0,1],[.1,np.inf]),
                              ([0,0],[.1,.9]), ([0,1],[.1])):
            with self.assertRaises(ValueError):
                alert_budget_threshold(labels,scores,.5)
