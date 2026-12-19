"""Causal-in-time financial summaries for the April–September observation window."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .data import BILLS, FINANCE, PAYS, STATUS


class FinancialFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, engineered: bool = True):
        self.engineered = engineered

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(FINANCE)
        self.names_ = self._build(X.iloc[:1]).columns.to_numpy()
        return self

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "names_")
        return self.names_

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "names_")
        return self._build(X)

    def _build(self, X: pd.DataFrame) -> pd.DataFrame:
        base = X.loc[:, FINANCE].astype(float)
        if not self.engineered:
            return base
        bills, payments, status = base[BILLS], base[PAYS], base[STATUS]
        util = bills.div(base.LIMIT_BAL.where(base.LIMIT_BAL > 0), axis=0)
        late = status.gt(0).where(status.notna())
        positive = status.clip(lower=0)
        # Five adjacent pairs: September payments against August statements, etc.
        previous = bills.iloc[:, 1:].set_axis(PAYS[:-1], axis=1)
        valid = previous.gt(0) & payments[PAYS[:-1]].notna()
        matched = payments[PAYS[:-1]].where(valid)
        debt = previous.where(valid)
        ratios = matched / debt
        # OLS slope in NT$/month, oldest to newest. Missing histories propagate to imputation.
        slope_weights = np.array([2.5, 1.5, 0.5, -0.5, -1.5, -2.5]) / 17.5
        features = {
            "util_latest": util.iloc[:, 0],
            "util_mean": util.mean(axis=1),
            "util_max": util.max(axis=1),
            "util_sd": util.std(axis=1, ddof=0),
            "delayed_months": late.sum(axis=1, min_count=1),
            "max_delay": positive.max(axis=1),
            "mean_positive_delay": positive.sum(axis=1, min_count=1)
            / late.sum(axis=1).clip(lower=1),
            "latest_delayed": late.iloc[:, 0],
            "recent_delay_streak": late.astype(float)
            .cumprod(axis=1, skipna=False)
            .sum(axis=1, min_count=1),
            "zero_pay_months": payments.eq(0).where(payments.notna()).sum(axis=1, min_count=1),
            "balance_mean": bills.mean(axis=1),
            "balance_max": bills.max(axis=1),
            "balance_sd": bills.std(axis=1, ddof=0),
            "balance_change": bills.iloc[:, 0] - bills.iloc[:, 1],
            "balance_trend": bills @ slope_weights,
            "payment_mean": payments.mean(axis=1),
            "payment_sd": payments.std(axis=1, ddof=0),
            "payment_trend": payments @ slope_weights,
            "latest_payment_ratio": ratios.iloc[:, 0],
            "mean_payment_ratio": ratios.mean(axis=1),
            "aggregate_payment_ratio": matched.sum(axis=1, min_count=1)
            / debt.sum(axis=1, min_count=1),
        }
        return pd.concat([base, pd.DataFrame(features, index=X.index).astype(float)], axis=1)
