import joblib
import numpy as np
import pandas as pd
import pytest

from credit_risk.config import config, save_json
from credit_risk.data import BILLS, FINANCE, PAYS, STATUS, TARGET
from credit_risk.models import pipeline
from credit_risk.release import Bundle


@pytest.fixture
def source():
    rng = np.random.default_rng(15)
    n = 240
    df = pd.DataFrame(
        {
            "ID": np.arange(n),
            "LIMIT_BAL": rng.integers(1, 200, n) * 1000,
            "SEX": rng.integers(1, 3, n),
            "EDUCATION": rng.integers(1, 5, n),
            "MARRIAGE": rng.integers(1, 4, n),
            "AGE": rng.integers(22, 72, n),
        }
    )
    for c in STATUS:
        df[c] = rng.integers(-2, 4, n)
    for c in BILLS:
        df[c] = rng.integers(-200, 50000, n)
    for c in PAYS:
        df[c] = rng.integers(0, 9000, n)
    df[TARGET] = (df.PAY_0 + rng.normal(size=n) > 1.2).astype(int)
    return df


@pytest.fixture
def release(tmp_path, source):
    cfg = config()
    X = source[FINANCE]
    est = pipeline(cfg, "tree", True).fit(X, source[TARGET])
    info = {
        "version": "fixture",
        "model_type": "DecisionTreeClassifier",
        "feature_names": FINANCE,
        "method": "raw",
        "threshold": 0.3,
        "risk_edges": [0.2, 0.5, 0.75],
        "risk_labels": ["Low", "Moderate", "High", "Very high"],
        "validation": {},
    }
    bundle = Bundle(est, est, info)
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    joblib.dump(X.iloc[:32], tmp_path / "background.joblib")
    save_json(
        tmp_path / "evaluation" / "metrics.json",
        {
            "version": "fixture",
            "test_n": 0,
            "metrics": {},
            "confidence_95": {},
            "bootstrap_draws": 0,
            "explanation_units": "base default probability",
        },
    )
    return path
