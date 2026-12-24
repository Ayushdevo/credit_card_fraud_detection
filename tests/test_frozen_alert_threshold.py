import unittest
from alert_budget import alert_budget_threshold,evaluate_alert_threshold

class FrozenAlertTests(unittest.TestCase):
    def test_holdout_budget_is_observed_not_reoptimized(self):
        selected=alert_budget_threshold([0,0,1,0],[.1,.2,.9,.3],.25)
        result=evaluate_alert_threshold([0,1,0,1],[.95,.91,.1,.9],selected["threshold"])
        self.assertEqual(result["threshold"],.9)
        self.assertEqual(result["alert_rate"],.75)
        self.assertEqual((result["true_positives"],result["false_positives"]),(2,1))
    def test_no_alerts_single_class_and_invalid_threshold(self):
        result=evaluate_alert_threshold([0,0],[.8,.9],None)
        self.assertEqual(result["alerts"],0)
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["precision"])
        for invalid in (True,float("nan"),1.2):
            with self.assertRaises(ValueError):
                evaluate_alert_threshold([0,1],[.1,.9],invalid)
