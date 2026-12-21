'''Validate the public fraud benchmark CSV before any preprocessing or training.'''
import csv
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"Time", "Amount", "Class", *(f"V{i}" for i in range(1, 29))}


def read_fraud_data(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)) or set(header) != REQUIRED_COLUMNS:
            raise ValueError("Fraud CSV must contain exactly the unique benchmark columns")
        for row in reader:
            if not row:
                continue
            if len(row) != len(header) or any("\0" in cell for cell in row):
                raise ValueError(f"Invalid fraud CSV row at line {reader.line_num}")
        stream.seek(0)
        frame = pd.read_csv(stream)
    if frame.empty or any(not pd.api.types.is_numeric_dtype(frame[col]) or
                          pd.api.types.is_bool_dtype(frame[col]) for col in frame):
        raise ValueError("Fraud CSV must contain numeric benchmark observations")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Fraud data must contain finite numeric values")
    if set(frame["Class"]) != {0, 1}:
        raise ValueError("Fraud data must contain both binary target classes")
    if (frame[["Amount", "Time"]] < 0).any().any():
        raise ValueError("Amount and Time must be nonnegative")
    return frame
