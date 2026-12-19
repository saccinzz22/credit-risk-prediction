"""Explain the additive output of the base estimator in its native units."""

import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import DMatrix, XGBClassifier

from .models import design


class Explainer:
    def __init__(self, bundle, background):
        self.pipe = bundle.model
        self.est = self.pipe[-1]
        self.bg = design(self.pipe, background)
        self.probability = isinstance(self.est, (DecisionTreeClassifier, RandomForestClassifier))
        self.units = "base default probability" if self.probability else "base log odds of default"
        if isinstance(self.est, LogisticRegression):
            self.engine = shap.LinearExplainer(self.est, self.bg)
        elif isinstance(self.est, XGBClassifier):
            self.engine = None  # Native exact TreeSHAP avoids dependence on SHAP's booster parser.
        else:
            self.engine = shap.TreeExplainer(
                self.est, data=self.bg, model_output="raw", feature_perturbation="interventional"
            )

    def values(self, X) -> shap.Explanation:
        frame = design(self.pipe, X)
        if self.engine is None:
            parts = self.est.get_booster().predict(DMatrix(frame.to_numpy()), pred_contribs=True)
            result = shap.Explanation(
                values=parts[:, :-1],
                base_values=parts[:, -1],
                data=frame.to_numpy(),
                feature_names=list(frame),
            )
        else:
            result = self.engine(frame)
            if result.values.ndim == 3:
                result = result[:, :, 1]
        total = np.asarray(result.base_values).reshape(-1) + result.values.sum(axis=1)
        p = total if self.probability else 1 / (1 + np.exp(-total))
        np.testing.assert_allclose(p, self.pipe.predict_proba(X)[:, 1], atol=2e-5, rtol=2e-5)
        return result

    def local(self, X) -> dict:
        exp = self.values(X)[0]
        entries = sorted(
            (
                {"feature": k, "value": float(x), "contribution": float(v)}
                for k, x, v in zip(exp.feature_names, exp.data, exp.values)
            ),
            key=lambda d: -abs(d["contribution"]),
        )
        return {
            "units": self.units,
            "baseline": float(exp.base_values),
            "base_probability": float(self.pipe.predict_proba(X)[0, 1]),
            "increasing": [v for v in entries if v["contribution"] > 0][:5],
            "decreasing": [v for v in entries if v["contribution"] < 0][:5],
            "contributions": entries,
            "interpretation": "Contributions describe the fitted base model before any probability calibration.",
        }
