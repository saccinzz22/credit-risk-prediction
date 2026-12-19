"""Freeze the model and decision policy before any test evaluation."""

import hashlib
import os
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator

from .config import read_json, save_json
from .data import DIGEST, FINANCE, TARGET, partition
from .experiments import tracking, workdir
from .metrics import metrics, policy, thresholds


@dataclass
class Bundle:
    model: object
    calibrated: object
    info: dict

    def probabilities(self, X: pd.DataFrame) -> np.ndarray:
        supplied = set(X.columns)
        if supplied != set(FINANCE) or not X.columns.is_unique:
            raise ValueError("Expected exactly the 19 original financial attributes")
        return self.calibrated.predict_proba(X[FINANCE])[:, 1]

    def classify(self, p) -> np.ndarray:
        return (np.asarray(p) >= self.info["threshold"]).astype(int)

    def bands(self, p) -> np.ndarray:
        return np.array(self.info["risk_labels"])[
            np.searchsorted(self.info["risk_edges"], p, side="right")
        ]


def shortlist(cfg: dict, folder: Path, rows: list[dict]) -> dict:
    pool = [
        r for r in rows if r["cv_roc_auc_mean"] >= max(v["cv_roc_auc_mean"] for v in rows) - 0.002
    ]
    pool = [
        r
        for r in pool
        if r["cv_average_precision_mean"]
        >= max(v["cv_average_precision_mean"] for v in pool) - 0.005
    ]
    pool = [
        r
        for r in pool
        if r["validation"]["brier"] <= min(v["validation"]["brier"] for v in pool) + 0.002
    ]
    costs = cfg["cost"]
    saving = costs["fn"] - costs["tp"]
    expense = costs["fp"] - costs["tn"]
    fixed = expense / (expense + saving) if expense + saving > 0 else 0.5
    for r in pool:
        val = pd.read_parquet(folder / "candidates" / r["label"] / "validation.parquet")
        r["selection_cost_per_customer"] = policy(val.y, val.p, fixed, costs)["cost"] / len(val)
    pool = [
        r
        for r in pool
        if r["selection_cost_per_customer"]
        <= min(v["selection_cost_per_customer"] for v in pool) + 0.02
    ]
    order = ["dummy", "logistic", "tree", "hist", "lgbm", "xgb", "forest"]
    return min(pool, key=lambda r: (r["engineered"], order.index(r["model"]), r["single_ms"]))


def model_path(cfg: dict) -> Path:
    override = os.getenv("CREDIT_MODEL")
    if override:
        return Path(override)
    info = read_json(cfg["artifacts"] / "current.json")
    path = cfg["artifacts"] / "models" / info["version"] / "model.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("The current release checksum does not match its catalogue entry")
    return path


def study_design(cfg: dict, mode: str) -> dict:
    quality = read_json(cfg["reports"] / "data_quality.json")
    return {
        "cost": cfg["cost"],
        "folds": cfg["modes"][mode]["folds"],
        "split_sizes": quality["split_sizes"],
        "customers": quality["shape"][0],
        "inputs": len(FINANCE),
    }


def freeze(cfg: dict, mode: str) -> dict:
    folder = workdir(cfg, mode)
    rows = read_json(folder / "tuned.json")
    row = shortlist(cfg, folder, rows)
    base = joblib.load(folder / "candidates" / row["label"] / "pipeline.joblib")
    cal, sel, pol = [partition(cfg, k) for k in ("calibration", "selection", "policy")]
    methods, quality, curves = {}, {}, {}
    for method in cfg["calibration"]:
        est = (
            base
            if method == "raw"
            else CalibratedClassifierCV(FrozenEstimator(base), method=method).fit(
                cal[FINANCE], cal[TARGET]
            )
        )
        p = est.predict_proba(sel[FINANCE])[:, 1]
        quality[method] = metrics(sel[TARGET], p, 0.5, cfg["cost"])
        observed, predicted = calibration_curve(sel[TARGET], p, n_bins=10, strategy="quantile")
        curves[method] = {"observed": observed, "predicted": predicted}
        methods[method] = est
    chosen = min(quality, key=lambda k: quality[k]["brier"])
    scores = methods[chosen].predict_proba(pol[FINANCE])[:, 1]
    grid, policies = thresholds(pol[TARGET], scores, cfg)
    timestamp = datetime.now(UTC)
    release_id = timestamp.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    info = {
        "version": release_id,
        "trained_at": timestamp.isoformat(),
        "candidate": row["label"],
        "model_type": type(base[-1]).__name__,
        "feature_names": FINANCE,
        "method": chosen,
        "threshold": policies["cost"]["threshold"],
        "risk_edges": cfg["risk_edges"],
        "risk_labels": cfg["risk_labels"],
        "seed": cfg["seed"],
        "fingerprint": DIGEST,
        "mode": mode,
        "engineered": row["engineered"],
        "model_params": {k: str(v) for k, v in base[-1].get_params().items()},
        "validation": quality[chosen],
        "dependencies": {
            p: version(p)
            for p in [
                "scikit-learn",
                "pandas",
                "numpy",
                "lightgbm",
                "xgboost",
                "shap",
                "imbalanced-learn",
                "joblib",
                "mlflow",
            ]
        },
    }
    bundle = Bundle(base, methods[chosen], info)
    target = cfg["artifacts"] / "models" / release_id
    target.mkdir(parents=True)
    joblib.dump(bundle, target / "model.joblib", compress=3)
    joblib.dump(
        partition(cfg, "train")[FINANCE].sample(64, random_state=cfg["seed"]),
        target / "background.joblib",
    )
    reloaded = joblib.load(target / "model.joblib")
    np.testing.assert_allclose(reloaded.probabilities(pol[FINANCE]), scores, rtol=0, atol=1e-12)
    save_json(target / "metadata.json", info)
    save_json(target / "recipe.json", read_json(folder / "recipe.json"))
    save_json(
        target / "selection.json",
        {"calibration": quality, "curves": curves, "policies": policies, "candidate": row},
    )
    save_json(target / "study.json", study_design(cfg, mode))
    grid.to_csv(target / "thresholds.csv", index=False)
    tracking(cfg)
    with mlflow.start_run(run_name=f"{mode}-freeze-{release_id}"):
        mlflow.log_params(
            {
                "version": release_id,
                "source_run": row["run_id"],
                "calibration": chosen,
                "threshold": info["threshold"],
            }
        )
        mlflow.log_artifacts(str(target), "release")
    save_json(
        cfg["artifacts"] / "current.json",
        {
            "version": release_id,
            "sha256": hashlib.sha256((target / "model.joblib").read_bytes()).hexdigest(),
        },
    )
    return info
