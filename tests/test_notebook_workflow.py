"""Regression tests for the holdout protocol without downloading the Kaggle dataset."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

NOTEBOOK = Path(__file__).resolve().parents[1] / "credit_card_fraud_detection.ipynb"


def load_cells():
    return [cell for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
            if cell["cell_type"] == "code"]


def code_starting_with(prefix):
    return next("".join(cell["source"]) for cell in load_cells()
                if "".join(cell["source"]).startswith(prefix))


def test_preprocessing_statistics_come_only_from_training_rows():
    data = pd.DataFrame({"Amount": np.arange(200) * 2.0, "Class": [0, 0, 0, 1] * 50})
    context = {"df": data, "SEED": 42, "train_test_split": train_test_split,
               "RobustScaler": RobustScaler, "np": np}
    exec(code_starting_with("# Split raw rows"), context)
    exec(code_starting_with("# Fit scaling"), context)
    train, valid, test = (context[name] for name in ("X_train", "X_val", "X_test"))
    assert [len(train), len(valid), len(test)] == [120, 40, 40]
    assert not set(train.index) & set(valid.index)
    assert not set(train.index) & set(test.index)
    assert not set(test.index) & set(valid.index)
    assert context["robust_scaler"].center_[0] == data.loc[train.index, "Amount"].median()
    assert context["robust_scaler"].center_[0] != data["Amount"].median()
    assert train["Amount_Scaled"].median() == 0


def test_training_and_threshold_selection_do_not_use_test_rows():
    cells = [code_starting_with(prefix) for prefix in
             ("# ── Model 3:", "# Train Neural Network", "# Threshold selection")]
    for cell in cells[:2]:
        for node in ast.walk(ast.parse(cell)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "fit":
                assert not {"X_test", "y_test"} & {name.id for name in ast.walk(node) if isinstance(name, ast.Name)}
    threshold = ast.parse(cells[2])
    for node in ast.walk(threshold):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "threshold_sweep":
            assert node.args[0].id == "y_val"
    assert "fraud_probabilities(xgb, X_val)" in cells[2]
    assert "evaluate_model(xgb, X_test, y_test" in cells[2]
    context = {"np": np, "f1_score": f1_score, "precision_score": precision_score, "recall_score": recall_score}
    exec(compile(ast.Module(body=[threshold.body[0]], type_ignores=[]), "<notebook>", "exec"), context)
    thresholds, scores, *_ = context["threshold_sweep"]([0, 1], np.array([0.3, 0.8]))
    assert scores[int(np.argmax(scores))] == 1
    assert 0.3 < thresholds[int(np.argmax(scores))] <= 0.8


def test_corrected_notebook_contains_valid_python_and_no_stale_outputs():
    for cell in load_cells():
        compile("".join(cell["source"]), "<notebook>", "exec")
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
