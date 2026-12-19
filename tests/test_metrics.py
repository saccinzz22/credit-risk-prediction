import numpy as np
import pytest

from credit_risk.config import config
from credit_risk.metrics import metrics, thresholds
from credit_risk.monitor import distribution


def test_known_counts_and_costs():
    y, p = [0, 0, 1, 1], [0.2, 0.6, 0.4, 0.5]
    m = metrics(y, p, 0.5, {"fp": 1, "fn": 5, "tp": 2, "tn": -1})
    assert all(m[k] == 1 for k in ["tn", "fp", "fn", "tp"])
    assert m["cost"] == 7 and m["f1"] == 0.5
    assert m["roc_auc"] == 0.5 and m["brier"] == pytest.approx(0.2525)


def test_thresholds_and_ties():
    table, policies = thresholds([0, 1, 1], [0.2, 0.2, 1.0], config())
    assert policies["cost"]["cost"] == table.cost.min()
    assert policies["minimum_recall"]["recall"] >= 0.7
    assert table.iloc[-1].tp == 0


def test_drift_for_constant_reference():
    import pandas as pd

    x = pd.Series(np.ones(50))
    assert distribution(x, x) == (0, 0)
    assert distribution(x, x + 1)[1] == 1
