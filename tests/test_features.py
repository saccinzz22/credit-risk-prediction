import joblib
import numpy as np
import pandas as pd
import pytest

from credit_risk.api.schemas import EXAMPLE
from credit_risk.config import config
from credit_risk.data import BILLS, FINANCE, PAYS, STATUS, TARGET
from credit_risk.features import FinancialFeatures
from credit_risk.models import pipeline


def test_known_history():
    row = dict(EXAMPLE)
    row.update(dict(zip(BILLS, [-100, 200, 0, -50, 100, 50])))
    row.update(dict(zip(PAYS, [40, 9, 8, 20, 5, 999])))
    row.update(dict(zip(STATUS, [2, 1, -1, 0, 2, -2])))
    out = FinancialFeatures().fit_transform(pd.DataFrame([row])).iloc[0]
    assert out.util_latest == -0.001
    assert out.delayed_months == 3 and out.recent_delay_streak == 2
    assert out.mean_positive_delay == pytest.approx(5 / 3)
    assert out.latest_payment_ratio == 0.2
    assert out.aggregate_payment_ratio == pytest.approx(65 / 350)


def test_unusable_balance_and_missing_history():
    row = dict(EXAMPLE, **dict.fromkeys(BILLS, 0))
    row.update(dict.fromkeys(STATUS, np.nan))
    out = FinancialFeatures().fit_transform(pd.DataFrame([row])).iloc[0]
    assert np.isnan(out.latest_payment_ratio) and np.isnan(out.aggregate_payment_ratio)
    assert np.isnan(out.delayed_months) and np.isnan(out.mean_positive_delay)


@pytest.mark.parametrize("model", ["logistic", "hist"])
def test_inference_never_refits(source, model, monkeypatch):
    train = source[FINANCE].copy()
    train.loc[0, "BILL_AMT1"] = np.nan
    pipe = pipeline(config(), model, True).fit(train, source[TARGET])
    prep = pipe.named_steps["preprocess"]
    before = joblib.hash(prep)
    monkeypatch.setattr(
        type(pipe.named_steps["features"]), "fit", lambda *a: pytest.fail("Inference called fit")
    )
    p = pipe.predict_proba(train.iloc[:4])
    assert p.shape == (4, 2)
    np.testing.assert_allclose(p, pipe.predict_proba(train.iloc[:4]))
    assert before == joblib.hash(prep)
