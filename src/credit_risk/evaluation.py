"""Frozen test evaluation and diagnostic reports. Charts are derived from saved predictions."""

import shutil

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn import metrics as sm
from sklearn.inspection import permutation_importance

from .config import read_json, save_json
from .data import DEMOS, FINANCE, TARGET, partition
from .eda import save_fig
from .experiments import tracking, workdir
from .explain import Explainer
from .metrics import metrics
from .release import model_path


def fairness(frame: pd.DataFrame, p: np.ndarray, threshold: float, cost: dict) -> pd.DataFrame:
    rows = []
    for col in DEMOS:
        groups = (
            pd.cut(
                frame.AGE,
                [0, 29, 39, 49, 59, np.inf],
                labels=["≤29", "30–39", "40–49", "50–59", "60+"],
            )
            if col == "AGE"
            else frame[col]
        )
        for group, part in frame.groupby(groups, observed=True):
            pick = frame.index.get_indexer(part.index)
            y = part[TARGET]
            row = {
                "attribute": col,
                "group": str(group),
                "n": len(y),
                "defaults": int(y.sum()),
                "observed": float(y.mean()),
                "mean_probability": float(p[pick].mean()),
            }
            row["calibration_gap"] = row["mean_probability"] - row["observed"]
            if len(part) >= 50 and y.nunique() == 2:
                score = metrics(y, p[pick], threshold, cost)
                row.update(
                    {k: score[k] for k in ("roc_auc", "average_precision", "recall", "brier")}
                )
                row.update(fpr=1 - score["specificity"], fnr=1 - score["recall"])
            rows.append(row)
    return pd.DataFrame(rows)


def confidence(y, p, threshold, cost, seed, draws):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == v) for v in (0, 1)]
    samples = []
    for _ in range(draws):
        ix = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        samples.append(metrics(y[ix], p[ix], threshold, cost))
    return (
        pd.DataFrame(samples)[["roc_auc", "average_precision", "brier", "recall", "cost"]]
        .quantile([0.025, 0.975])
        .T.set_axis(["low", "high"], axis=1)
        .to_dict("index")
    )


def compare_plots(rows, folder, selection, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    table = []
    for row in rows:
        d = pd.read_parquet(folder / "candidates" / row["label"] / "validation.parquet")
        table.append(
            {
                k: v
                for k, v in row.items()
                if isinstance(v, (str, int, float, bool)) and k not in ("signature", "run_id")
            }
            | {"val_" + k: v for k, v in row["validation"].items()}
        )
        if row["label"].startswith("raw_") or row["label"] == selection["candidate"]["label"]:
            fpr, tpr, _ = sm.roc_curve(d.y, d.p)
            pre, rec, _ = sm.precision_recall_curve(d.y, d.p)
            axes[0].plot(fpr, tpr, label=row["label"])
            axes[1].plot(rec, pre, label=row["label"])
    axes[0].set(
        xlabel="False positive rate", ylabel="True positive rate", title="Selection cohort • ROC"
    )
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Selection cohort • precision–recall")
    axes[1].axhline(d.y.mean(), linestyle=":", color="gray")
    for ax in axes:
        ax.legend(fontsize=7)
    save_fig(fig, out / "ranking.png")
    results = pd.DataFrame(table)
    results.to_csv(out / "comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(results.cv_roc_auc_mean, results.label, xerr=results.cv_roc_auc_std, fmt="o")
    ax.set(xlabel="Mean ROC-AUC ± one fold SD", title="Paired stratified training folds")
    save_fig(fig, out / "cross_validation.png")
    fig, ax = plt.subplots(figsize=(6, 5))
    for method, c in selection["curves"].items():
        ax.plot(c["predicted"], c["observed"], marker="o", label=method)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(
        title="Selection cohort • probability reliability",
        xlabel="Mean predicted probability",
        ylabel="Observed default fraction",
    )
    ax.legend()
    save_fig(fig, out / "calibration.png")


def interpretations(cfg, bundle, train, test, p, out):
    background = train[FINANCE].sample(n=min(len(train), 64), random_state=cfg["seed"])
    joblib.dump(background, out.parent / "background.joblib")
    engine = Explainer(bundle, background)
    sample = test[FINANCE].sample(n=min(160, len(test)), random_state=cfg["seed"])
    vals = engine.values(sample)
    importance = pd.Series(np.abs(vals.values).mean(axis=0), index=vals.feature_names).sort_values(
        ascending=False
    )
    importance.rename_axis("feature").rename("mean_abs_shap").to_csv(out / "shap.csv")
    shap.plots.beeswarm(vals, max_display=12, show=False)
    plt.xlabel("SHAP contribution • " + engine.units)
    save_fig(plt.gcf(), out / "beeswarm.png")
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.head(12).sort_values().plot.barh(ax=ax)
    ax.set(xlabel="Mean absolute SHAP • " + engine.units, title="Global base-model contributions")
    save_fig(fig, out / "importance.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, importance.index[:2]):
        col = vals[:, key]
        ax.scatter(col.data, col.values, s=10, alpha=0.45)
        ax.set(xlabel=key, ylabel=engine.units, title="Dependence • " + key)
    save_fig(fig, out / "dependence.png")
    perm = permutation_importance(
        bundle.model,
        sample,
        test.loc[sample.index, TARGET],
        scoring="roc_auc",
        random_state=cfg["seed"],
        n_repeats=4,
        n_jobs=1,
    )
    pd.DataFrame(
        {"feature": FINANCE, "auc_drop": perm.importances_mean, "sd": perm.importances_std}
    ).sort_values("auc_drop", ascending=False).to_csv(out / "permutation.csv", index=False)
    pred = bundle.classify(p)
    truth = test[TARGET].to_numpy()
    examples = {}
    for name, mask in {
        "false_positive": (pred == 1) & (truth == 0),
        "false_negative": (pred == 0) & (truth == 1),
    }.items():
        ix = np.flatnonzero(mask)
        if len(ix):
            X = test.iloc[ix[:1]][FINANCE]
            examples[name] = engine.local(X) | {
                "served_probability": p[ix[0]],
                "risk_band": bundle.bands(p[ix[:1]])[0],
                "observed": int(truth[ix[0]]),
            }
            shap.plots.waterfall(engine.values(X)[0], max_display=10, show=False)
            plt.xlabel(engine.units)
            save_fig(plt.gcf(), out / f"{name}.png")
    save_json(out / "errors.json", examples)
    return engine.units


def evaluate(cfg: dict) -> dict:
    path = model_path(cfg)
    local = path.parent
    bundle = joblib.load(path)
    if bundle.info["mode"] != "full":
        raise ValueError(
            "Final evaluation uses the full five-fold release. Quick experiments use validation."
        )
    out = local / "evaluation"
    public = cfg["reports"] / "evaluation"
    if (out / "metrics.json").exists():
        shutil.copytree(out, public, dirs_exist_ok=True)
        return read_json(out / "metrics.json")
    if (
        read_json(local / "recipe.json")["recipe"]
        != read_json(workdir(cfg, bundle.info["mode"]) / "recipe.json")["recipe"]
    ):
        raise ValueError("Use the frozen release configuration to evaluate this model")
    out.mkdir(exist_ok=True)
    test, train = partition(cfg, "test"), partition(cfg, "train")
    score_path = local / "test_predictions.parquet"
    if score_path.exists():
        cached = pd.read_parquet(score_path)
        if not cached.index.equals(test.index):
            raise ValueError("Cached test customer ordering changed")
        p = cached.p.to_numpy()
    else:
        p = bundle.probabilities(test[FINANCE])
        pd.DataFrame({"p": p, "y": test[TARGET]}).to_parquet(score_path)
    threshold = bundle.info["threshold"]
    y = test[TARGET].to_numpy()
    score = metrics(y, p, threshold, cfg["cost"])
    ci = confidence(y, p, threshold, cfg["cost"], cfg["seed"], cfg["bootstrap_samples"])
    fairness(
        test.join(partition(cfg, "test_audit"), validate="one_to_one"), p, threshold, cfg["cost"]
    ).to_csv(out / "fairness.csv", index=False)
    grouped = pd.DataFrame(
        {
            "band": pd.Categorical(bundle.bands(p), categories=cfg["risk_labels"], ordered=True),
            "actual": y,
            "p": p,
        }
    )
    grouped.groupby("band", observed=False).agg(
        n=("p", "size"), observed=("actual", "mean"), mean_probability=("p", "mean")
    ).to_csv(out / "bands.csv")
    selection = read_json(local / "selection.json")
    folder = workdir(cfg, bundle.info["mode"])
    compare_plots(read_json(folder / "tuned.json"), folder, selection, out)
    shutil.copy(local / "study.json", out)
    shutil.copy(local / "selection.json", out)
    shutil.copy(local / "thresholds.csv", out)
    for trials in folder.glob("trials_*.csv"):
        shutil.copy(trials, out)
    fig, ax = plt.subplots(figsize=(5, 4))
    sm.ConfusionMatrixDisplay.from_predictions(
        y, bundle.classify(p), ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title("Frozen policy • held-out customers")
    save_fig(fig, out / "confusion.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    grid = pd.read_csv(local / "thresholds.csv")
    grid.plot(x="threshold", y=["precision", "recall", "f1"], ax=axes[0])
    grid.plot(x="threshold", y="cost", ax=axes[1], color="darkred")
    for ax in axes:
        ax.axvline(threshold, color="gray", linestyle=":")
        ax.set_title("Policy validation cohort")
    axes[0].set_ylabel("Score")
    axes[1].set_ylabel("Hypothetical cost units")
    save_fig(fig, out / "policy.png")
    units = interpretations(cfg, bundle, train, test, p, out)
    lr = joblib.load(folder / "candidates/raw_logistic/pipeline.joblib")
    pd.Series(
        lr[-1].coef_[0], index=lr.named_steps["preprocess"].get_feature_names_out()
    ).rename_axis("feature").rename("log_odds_coefficient").to_csv(
        out / "logistic_coefficients.csv"
    )
    result = {
        "version": bundle.info["version"],
        "test_n": len(y),
        "metrics": score,
        "confidence_95": ci,
        "bootstrap_draws": cfg["bootstrap_samples"],
        "explanation_units": units,
    }
    # Publish the completion marker only after all diagnostic outputs exist.
    tracking(cfg)
    with mlflow.start_run(run_name="held-out-" + bundle.info["version"]):
        mlflow.log_params(
            {
                "version": bundle.info["version"],
                "threshold": threshold,
                "calibration": bundle.info["method"],
            }
        )
        mlflow.log_metrics(score)
        mlflow.log_dict(result, "metrics.json")
        mlflow.log_artifacts(str(out), "diagnostics")
    save_json(out / "metrics.json", result)
    shutil.copytree(out, public, dirs_exist_ok=True)
    return result
