import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

class ProbabilityMatrixTests(unittest.TestCase):
    def setUp(self):
        cells = json.loads((Path(__file__).parents[1]/"credit_card_fraud_detection.ipynb").read_text())["cells"]
        cell = next("".join(c["source"]) for c in cells if "def fraud_probabilities(" in "".join(c["source"]))
        node = next(n for n in ast.parse(cell).body if isinstance(n, ast.FunctionDef) and n.name == "fraud_probabilities")
        ns = {"np":np}
        exec(compile(ast.Module(body=[node],type_ignores=[]),"<notebook>","exec"),ns)
        self.probabilities = ns["fraud_probabilities"]

    def test_reversed_class_order_is_supported(self):
        model = SimpleNamespace(classes_=[1,0], predict_proba=lambda X: [[0.8,0.2]])
        np.testing.assert_allclose(self.probabilities(model,[1]),[0.8])

    def test_bad_probabilities_and_labels_rejected(self):
        for data, labels in (([[0.3,0.3]],[0,1]), ([[float("inf"),0]],[0,1]),
                             ([[0.4,0.6]],[False,True]), ([[0.4,0.6]],[0,2])):
            model = SimpleNamespace(classes_=labels,predict_proba=lambda X:data)
            with self.assertRaises(ValueError):
                self.probabilities(model,[1])
