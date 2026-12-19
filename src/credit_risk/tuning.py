"""Bounded sequential Optuna studies on training folds only."""

import mlflow
import numpy as np
import optuna
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .config import save_json
from .data import FINANCE, TARGET, partition
from .experiments import baselines, cached_stage, compare, cv_split, tracking, workdir
from .models import pipeline


def space(trial: optuna.Trial, name: str) -> dict:
    if name in {"xgb", "lgbm", "hist"}:
        params = {"learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True)}
        rounds = "max_iter" if name == "hist" else "n_estimators"
        params[rounds] = trial.suggest_int(rounds, 60, 160, step=20)
        depth = {"hist": "max_leaf_nodes", "lgbm": "num_leaves", "xgb": "max_depth"}[name]
        params[depth] = (
            trial.suggest_int(depth, 2, 5) if name == "xgb" else trial.suggest_int(depth, 8, 31)
        )
        if name == "xgb":
            params["min_child_weight"] = trial.suggest_int("min_child_weight", 2, 20)
        return params
    if name in {"forest", "tree"}:
        return {
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 60),
        }
    return {"C": trial.suggest_float("C", 0.01, 10.0, log=True)}


def best_families(rows: list[dict]) -> list[dict]:
    leaders = {}
    for row in sorted(rows, key=lambda r: -r["cv_roc_auc_mean"]):
        if row["model"] != "dummy":
            leaders.setdefault(row["model"], row)
    return list(leaders.values())[:2]


def experiments(cfg: dict, mode: str) -> list[dict]:
    folder = workdir(cfg, mode)
    rows = cached_stage(cfg, mode, "baselines") or baselines(cfg, mode)
    for name in dict.fromkeys(["logistic", *[r["model"] for r in best_families(rows)]]):
        for eng in cfg["engineered"]:
            if eng:
                rows.append(compare(cfg, mode, f"features_{name}", name, True))
    for strategy in cfg["imbalance"]:
        if strategy == "none":
            continue
        name = "xgb" if strategy == "scale_pos_weight" else "logistic"
        rows.append(compare(cfg, mode, f"{strategy}_{name}", name, False, strategy))
    save_json(folder / "experiments.json", rows)
    return rows


def tune(cfg: dict, mode: str) -> list[dict]:
    folder = workdir(cfg, mode)
    rows = cached_stage(cfg, mode, "experiments") or experiments(cfg, mode)
    # Tune the best unweighted representation for two distinct model families.
    choices = best_families([r for r in rows if r["imbalance"] == "none"])
    train = partition(cfg, "train")
    X, y = train[FINANCE], train[TARGET]
    tracking(cfg)
    with threadpool_limits(limits=cfg["workers"]):
        for row in choices:
            name = row["model"]
            pipe = pipeline(cfg, name, row["engineered"])
            folds = []
            for a, b in cv_split(cfg, mode).split(X, y):
                prep = clone(pipe[:-1])
                folds.append(
                    (
                        prep.fit_transform(X.iloc[a], y.iloc[a]),
                        y.iloc[a],
                        prep.transform(X.iloc[b]),
                        y.iloc[b],
                    )
                )

            def objective(trial, name=name, folds=folds, pipe=pipe):
                params = space(trial, name)
                scores = []
                for A, ya, B, yb in folds:
                    est = clone(pipe[-1]).set_params(**params)
                    est.fit(A, ya)
                    scores.append(roc_auc_score(yb, est.predict_proba(B)[:, 1]))
                trial.set_user_attr("fold_auc", scores)
                return float(np.mean(scores))

            study = optuna.create_study(
                direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"])
            )
            budget = cfg["modes"][mode]
            study.optimize(
                objective, n_trials=budget["trials"], timeout=budget["timeout_seconds"], n_jobs=1
            )
            trials = study.trials_dataframe()
            trials.to_csv(folder / f"trials_{name}.csv", index=False)
            with mlflow.start_run(run_name=f"{mode}-study-{name}"):
                mlflow.log_params(
                    {
                        "parent_candidate": row["label"],
                        "seed": cfg["seed"],
                        "trial_budget": budget["trials"],
                    }
                )
                mlflow.log_artifact(str(folder / f"trials_{name}.csv"))
                mlflow.log_metric("best_cv_auc", study.best_value)
            rows.append(
                compare(
                    cfg, mode, f"tuned_{name}", name, row["engineered"], overrides=study.best_params
                )
            )
    save_json(folder / "tuned.json", rows)
    return rows
