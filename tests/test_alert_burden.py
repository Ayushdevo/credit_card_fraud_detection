import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report

class AlertBurdenTests(unittest.TestCase):
    def test_false_positive_burden_and_alert_rate(self):
        cells = json.loads((Path(__file__).parents[1]/"credit_card_fraud_detection.ipynb").read_text())["cells"]
        cell = next("".join(c["source"]) for c in cells if "def evaluate_model(" in "".join(c["source"]))
        ns = dict(np=np, roc_auc_score=roc_auc_score, average_precision_score=average_precision_score,
                  f1_score=f1_score, precision_score=precision_score, recall_score=recall_score,
                  confusion_matrix=confusion_matrix, classification_report=classification_report)
        exec(cell,ns)
        model = SimpleNamespace(classes_=[0,1], predict_proba=lambda X: [[0.9,0.1],[0.2,0.8],[0.7,0.3],[0.1,0.9]])
        result=ns["evaluate_model"](model,[0,1,2,3],[0,0,1,1],"test")
        self.assertEqual(result["false_positive"],1)
        self.assertEqual(result["false_negative"],1)
        self.assertEqual(result["alert_rate"],0.5)
        self.assertEqual(result["false_positive_rate"],0.5)
