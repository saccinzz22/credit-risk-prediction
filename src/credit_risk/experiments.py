"""Paired training-fold comparisons, held-out validation and local experiment tracking."""

import hashlib
import json
import logging
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from threadpoolctl import threadpool_limits

from .config import read_json, save_json
from .data import DIGEST, FINANCE, TARGET, partition
from .metrics import metrics
from .models import pipeline

LOG = logging.getLogger(__name__)


def workdir(cfg: dict, mode: str) -> Path:
    folder = cfg["artifacts"] / mode
    recipe = hashlib.sha256(json.dumps(cfg, default=str, sort_keys=True).encode()).hexdigest()
    home = folder / "recipe.json"
    if home.exists() and read_json(home)["recipe"] != recipe:
        folder = folder / recipe[:16]
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "recipe.json").exists():
        save_json(
            folder / "recipe.json", {"recipe": recipe, "configuration": cfg, "fingerprint": DIGEST}
        )
    return folder


def tracking(cfg: dict) -> None:
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    client = mlflow.MlflowClient()
    name = cfg["experiment"]
    if client.get_experiment_by_name(name) is None:
        client.create_experiment(
            name, artifact_location=(cfg["artifacts"] / "mlruns").resolve().as_uri()
        )
    mlflow.set_experiment(name)


def cv_split(cfg: dict, mode: str) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=cfg["modes"][mode]["folds"], shuffle=True, random_state=cfg["seed"]
    )


def signature(cfg: dict, mode: str) -> str:
    import importlib.metadata as md

    payload = [
        DIGEST,
        str(cfg),
        mode,
        [md.version(m) for m in ("scikit-learn", "xgboost", "lightgbm")],
    ]
    for name in ("experiments", "models", "features", "metrics", "data", "tuning"):
        payload.append(Path(__file__).with_name(name + ".py").read_text())
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def cached_stage(cfg: dict, mode: str, name: str) -> list[dict] | None:
    """Reuse a completed stage only when its implementation and fitted artifacts match."""
    folder = workdir(cfg, mode)
    path = folder / (name + ".json")
    if not path.exists():
        return None
    rows = read_json(path)
    recipe = signature(cfg, mode)
    for row in rows:
        candidate = folder / "candidates" / row["label"]
        if (
            row["signature"] != recipe
            or not (candidate / "pipeline.joblib").is_file()
            or not (candidate / "validation.parquet").is_file()
            or not (candidate / "result.json").is_file()
            or read_json(candidate / "result.json")["run_id"] != row["run_id"]
        ):
            return None
    return rows


def compare(cfg, mode, label, name, engineered=False, imbalance="none", overrides=None):
    folder = workdir(cfg, mode) / "candidates" / label
    folder.mkdir(parents=True, exist_ok=True)
    config_key = signature(cfg, mode)
    if all(
        (folder / name).is_file()
        for name in ("result.json", "validation.parquet", "pipeline.joblib")
    ):
        old = read_json(folder / "result.json")
        if old["signature"] == config_key and old["overrides"] == (overrides or {}):
            return old
    tr, va = partition(cfg, "train"), partition(cfg, "selection")
    X, y = tr[FINANCE], tr[TARGET]
    model = pipeline(cfg, name, engineered, imbalance, overrides)
    tracking(cfg)
    with (
        mlflow.start_run(run_name=f"{mode}-{label}") as run,
        threadpool_limits(limits=cfg["workers"]),
    ):
        start = time.perf_counter()
        cv = cross_validate(
            model,
            X,
            y,
            cv=cv_split(cfg, mode),
            scoring=["roc_auc", "average_precision"],
            n_jobs=1,
            error_score="raise",
        )
        cv_seconds = time.perf_counter() - start
        start = time.perf_counter()
        model.fit(X, y)
        fit_seconds = time.perf_counter() - start
        V = va[FINANCE]
        start = time.perf_counter()
        p = model.predict_proba(V)[:, 1]
        batch_ms = 1000 * (time.perf_counter() - start)
        times = []
        single = V.iloc[:1]
        for _ in range(9):
            start = time.perf_counter()
            model.predict_proba(single)
            times.append((time.perf_counter() - start) * 1000)
        joblib.dump(model, folder / "pipeline.joblib", compress=3)
        scores = metrics(va[TARGET], p, 0.5, cfg["cost"])
        vals = {
            f"cv_{key}_{fn}": float(getattr(np, fn)(cv["test_" + key]))
            for key in ("roc_auc", "average_precision")
            for fn in ("mean", "std")
        }
        measured = dict(
            **vals,
            fit_seconds=fit_seconds,
            cv_seconds=cv_seconds,
            batch_ms=batch_ms,
            single_ms=float(np.median(times)),
            size_bytes=(folder / "pipeline.joblib").stat().st_size,
        )
        entry = dict(
            label=label,
            model=name,
            engineered=engineered,
            imbalance=imbalance,
            overrides=overrides or {},
            run_id=run.info.run_id,
            signature=config_key,
            folds=cv["test_roc_auc"].tolist(),
            validation=scores,
            **measured,
        )
        pd.DataFrame({"y": va[TARGET], "p": p}).to_parquet(folder / "validation.parquet")
        mlflow.log_params(
            {
                "model": name,
                "mode": mode,
                "seed": cfg["seed"],
                "workers": cfg["workers"],
                "fingerprint": DIGEST,
                "engineered": engineered,
                "imbalance": imbalance,
                "folds": cv_split(cfg, mode).n_splits,
                "hyperparameters": str(model.named_steps["model"].get_params())[:5500],
            }
        )
        mlflow.log_dict({"financial_inputs": FINANCE, "pipeline": str(model)}, "recipe.json")
        mlflow.log_metrics(measured | {"val_" + k: float(v) for k, v in scores.items()})
        save_json(folder / "result.json", entry)
        mlflow.log_artifact(str(folder / "result.json"))
        LOG.info(
            "%s CV AUC %.4f AP %.4f fit %.3fs",
            label,
            vals["cv_roc_auc_mean"],
            vals["cv_average_precision_mean"],
            fit_seconds,
        )
        return entry


def baselines(cfg: dict, mode: str) -> list[dict]:
    rows = [
        compare(cfg, mode, f"raw_{n}", n)
        for n in ("dummy", "logistic", "forest", "xgb", "tree", "hist", "lgbm")
    ]
    save_json(workdir(cfg, mode) / "baselines.json", rows)
    return rows
