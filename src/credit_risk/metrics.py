"""Ranking, calibration and policy metrics for binary next-payment default."""

import numpy as np
import pandas as pd
from sklearn import metrics as m


def policy(y, p, threshold: float, costs: dict) -> dict:
    tn, fp, fn, tp = m.confusion_matrix(y, np.asarray(p) >= threshold, labels=[0, 1]).ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": (tn + tp) / len(y),
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "cost": sum(costs[k] * v for k, v in zip(("tn", "fp", "fn", "tp"), (tn, fp, fn, tp))),
    }


def metrics(y, p, threshold: float, cost: dict) -> dict:
    return {
        **policy(y, p, threshold, cost),
        "roc_auc": m.roc_auc_score(y, p),
        "average_precision": m.average_precision_score(y, p),
        "brier": m.brier_score_loss(y, p),
        "log_loss": m.log_loss(y, p, labels=[0, 1]),
    }


def thresholds(y, p, cfg: dict) -> tuple[pd.DataFrame, dict]:
    # Include the all-negative policy even when a calibrated probability is exactly one.
    grid = np.unique(np.r_[np.linspace(0, 1, 201), np.nextafter(1.0, 2.0)])
    table = pd.DataFrame([policy(y, p, t, cfg["cost"]) for t in grid])
    ids = {
        "default": table.index[table.threshold.eq(0.5)][0],
        "f1": table.f1.idxmax(),
        "minimum_recall": table[table.recall.ge(cfg["minimum_recall"])].precision.idxmax(),
        "cost": table.cost.idxmin(),
    }
    return table, {name: table.loc[idx].to_dict() for name, idx in ids.items()}
