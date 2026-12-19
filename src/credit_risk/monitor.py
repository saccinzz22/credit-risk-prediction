"""Offline screening of an incoming distribution against historical training records."""

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .data import FINANCE, partition
from .release import model_path


def distribution(reference: pd.Series, incoming: pd.Series) -> tuple[float, float]:
    a, b = reference.dropna(), incoming.dropna()
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan
    interior = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
    # Include extremes as cutpoints, so a formerly constant field can drift.
    edges = np.r_[-np.inf, interior, np.inf]
    h1 = np.histogram(a, bins=edges)[0] + 0.5
    h2 = np.histogram(b, bins=edges)[0] + 0.5
    pr, pi = h1 / h1.sum(), h2 / h2.sum()
    return float(np.sum((pi - pr) * np.log(pi / pr))), float(ks_2samp(a, b).statistic)


def monitor(cfg, incoming=None):
    model = joblib.load(model_path(cfg))
    reference = partition(cfg, "train")[FINANCE].sample(n=2000, random_state=cfg["seed"])
    batch = pd.read_csv(incoming) if incoming else partition(cfg, "policy")[FINANCE]
    if set(batch) != set(FINANCE) or not len(batch):
        raise ValueError("Expected a nonempty batch with original financial columns")
    reference = reference.copy()
    batch = batch.copy()
    for frame in (reference, batch):
        frame["default_probability"] = model.probabilities(frame)
    rows = []
    for key in reference:
        psi, ks = distribution(reference[key], batch[key])
        rows.append(
            {
                "feature": key,
                "reference_missing": reference[key].isna().mean(),
                "incoming_missing": batch[key].isna().mean(),
                "psi": psi,
                "ks": ks,
                "flag": psi >= cfg["drift_psi"] or ks >= cfg["drift_ks"],
            }
        )
    path = cfg["reports"] / ("monitoring_incoming.csv" if incoming else "monitoring.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
