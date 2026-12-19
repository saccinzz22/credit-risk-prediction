"""Fold-local resampling, preprocessing and CPU estimator factories."""

import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .data import FINANCE, STATUS
from .features import FinancialFeatures


class WeightedXGB(XGBClassifier):
    """Compute the class ratio from the labels actually passed to this fit."""

    def fit(self, X, y, **kwargs):
        self.set_params(scale_pos_weight=float((y == 0).sum() / (y == 1).sum()))
        return super().fit(X, y, **kwargs)


class MixedSampler(BaseEstimator):
    """Standardise distances for continuous money fields before mixed-type SMOTE."""

    def __init__(self, seed):
        self.seed = seed

    def fit_resample(self, X, y):
        money = [c for c in FINANCE if c not in STATUS]
        working = X[FINANCE].copy().astype(float)
        working[money] = SimpleImputer().fit_transform(working[money])
        working[STATUS] = SimpleImputer(strategy="most_frequent").fit_transform(working[STATUS])
        scaler = StandardScaler()
        working[money] = scaler.fit_transform(working[money])
        mixed, labels = SMOTENC(
            categorical_features=STATUS, sampling_strategy=0.6, random_state=self.seed
        ).fit_resample(working, y)
        mixed[money] = scaler.inverse_transform(mixed[money])
        return mixed, labels


def pipeline(
    cfg: dict,
    name: str,
    engineered: bool = False,
    imbalance: str = "none",
    overrides: dict | None = None,
) -> Pipeline:
    seed, workers = cfg["seed"], cfg["workers"]
    base = {
        "dummy": DummyClassifier(),
        "logistic": LogisticRegression(random_state=seed),
        "tree": DecisionTreeClassifier(random_state=seed),
        "forest": RandomForestClassifier(random_state=seed, n_jobs=workers),
        "hist": HistGradientBoostingClassifier(random_state=seed),
        "xgb": XGBClassifier(random_state=seed, n_jobs=workers),
        "lgbm": LGBMClassifier(
            random_state=seed, n_jobs=workers, deterministic=True, force_col_wise=True
        ),
    }
    model = base[name].set_params(**(cfg["models"][name] | (overrides or {})))
    if imbalance == "balanced":
        model.set_params(class_weight="balanced")
    if imbalance == "scale_pos_weight":
        model = WeightedXGB(**model.get_params())
    sampler = {
        "over": RandomOverSampler(random_state=seed),
        "under": RandomUnderSampler(random_state=seed),
        "smotenc": MixedSampler(seed),
    }.get(imbalance, "passthrough")
    if name == "logistic":
        prep = ColumnTransformer(
            [
                (
                    "status",
                    make_pipeline(
                        SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                    STATUS,
                ),
                (
                    "money",
                    make_pipeline(
                        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
                    ),
                    make_column_selector(pattern=r"^(?!PAY_(?:0|[2-6])$).*"),
                ),
            ],
            verbose_feature_names_out=False,
        )
    else:
        prep = ColumnTransformer(
            [
                (
                    "numeric",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    make_column_selector(dtype_include="number"),
                )
            ],
            verbose_feature_names_out=False,
        )
    return Pipeline(
        [
            ("sampler", sampler),
            ("features", FinancialFeatures(engineered)),
            ("preprocess", prep),
            ("model", model),
        ]
    )


def design(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    features = pipe.named_steps["features"].transform(X)
    prep = pipe.named_steps["preprocess"]
    return pd.DataFrame(
        prep.transform(features), columns=prep.get_feature_names_out(), index=X.index
    )
