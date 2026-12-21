import ast
import json
import unittest
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

class ThresholdSweepContractTests(unittest.TestCase):
    def setUp(self):
        cells = json.loads((Path(__file__).parents[1]/"credit_card_fraud_detection.ipynb").read_text())["cells"]
        cell = next("".join(c["source"]) for c in cells if "def threshold_sweep(" in "".join(c["source"]))
        node = ast.parse(cell).body[0]
        ns = dict(np=np, f1_score=f1_score, precision_score=precision_score, recall_score=recall_score)
        exec(compile(ast.Module(body=[node],type_ignores=[]),"<notebook>","exec"),ns)
        self.sweep = ns["threshold_sweep"]

    def test_extremes_and_invalid_inputs(self):
        thresholds, f1, *_ = self.sweep([0,1],[0,1])
        self.assertEqual((thresholds[0], thresholds[-1]), (0,1))
        self.assertEqual(max(f1),1)
        for labels, scores in (([0,1],[0.5]), ([0,0],[0.1,0.2]), ([0,1],[0.1,float("nan")]), ([0,1],[-1,1])):
            with self.assertRaises(ValueError):
                self.sweep(labels,scores)
