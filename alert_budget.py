'''Offline evaluation of empirical alert budgets, not a production fraud policy.'''
from numbers import Real
import numpy as np


def alert_budget_threshold(labels, scores, max_alert_rate):
    '''Select a validation operating point with greatest recall within a row budget.

    Equal scores are alerted together; the no-alert point is always available.
    Ties in recall favor the smaller number of alerts. Threshold None means no alerts.
    '''
    if (isinstance(max_alert_rate, (bool, np.bool_)) or not isinstance(max_alert_rate, Real)
            or not np.isfinite(max_alert_rate) or not 0 <= max_alert_rate <= 1):
        raise ValueError("max_alert_rate must be a finite number from 0 to 1")
    values = []
    for name, value in (("labels", labels), ("scores", scores)):
        if np.ma.is_masked(value) or (isinstance(value, (list, tuple)) and any(
                isinstance(item, (bool, np.bool_)) for item in value)):
            raise ValueError(f"{name} must be unmasked numeric observations")
        array = np.asarray(value)
        if array.ndim != 1 or not array.size or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError(f"{name} must be a nonempty finite numeric vector")
        values.append(array)
    labels, scores = values
    if labels.shape != scores.shape or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Aligned scores and both binary target classes are required")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("scores must be probabilities from 0 to 1")

    order = np.argsort(-scores.astype(float), kind="stable")
    ordered = scores[order]
    cumulative = np.cumsum(labels[order] == 1)
    # Only evaluate complete tie groups, never split equal-scored observations.
    group_ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(ordered) - 1]
    valid_ends = group_ends[(group_ends + 1) / len(labels) <= max_alert_rate]
    best = None
    if valid_ends.size:
        maximum = cumulative[valid_ends].max()
        if maximum:
            best = valid_ends[np.flatnonzero(cumulative[valid_ends] == maximum)[0]]
    alerts = int(best + 1) if best is not None else 0
    hits = int(cumulative[best]) if best is not None else 0
    positives = int(np.count_nonzero(labels == 1))
    return {
        "threshold": float(ordered[best]) if best is not None else None,
        "rows": len(labels),
        "alerts": alerts,
        "true_positives": hits,
        "false_positives": alerts - hits,
        "false_negatives": positives - hits,
        "alert_rate": alerts / len(labels),
        "recall": hits / positives,
        "precision": hits / alerts if alerts else None,
    }


def evaluate_alert_threshold(labels, scores, threshold):
    """Report empirical held-out alert burden at a frozen validation threshold.

    None means no alerts, not an attempt to select a new threshold.
    """
    if threshold is not None and (isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, Real) or not np.isfinite(threshold)
            or not 0 <= threshold <= 1):
        raise ValueError("threshold must be None or a finite probability")
    arrays = []
    for name, value in (("labels", labels), ("scores", scores)):
        if np.ma.is_masked(value) or (isinstance(value, (list, tuple)) and any(
                isinstance(item, (bool, np.bool_)) for item in value)):
            raise ValueError(f"{name} must be unmasked numeric observations")
        array = np.asarray(value)
        if array.ndim != 1 or not array.size or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError(f"{name} must be a nonempty finite numeric vector")
        arrays.append(array)
    y, p = arrays
    if y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Aligned scores and binary labels are required")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("scores must be probabilities from 0 to 1")
    selected = np.zeros(len(y), dtype=bool) if threshold is None else p >= threshold
    alerts = int(selected.sum())
    hits = int((selected & (y == 1)).sum())
    positives = int((y == 1).sum())
    return {"threshold": None if threshold is None else float(threshold),
            "rows": len(y), "alerts": alerts, "true_positives": hits,
            "false_positives": alerts - hits, "false_negatives": positives - hits,
            "alert_rate": alerts / len(y), "recall": hits / positives if positives else None,
            "precision": hits / alerts if alerts else None}

