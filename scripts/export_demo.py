"""Package only the fitted pipeline. No rows or SHAP background leave the lab."""

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from credit_risk.config import config, read_json, save_json
from credit_risk.data import FINANCE, TARGET, download, partition
from credit_risk.metrics import metrics
from credit_risk.release import model_path

cfg = config()
download(cfg["raw"])
b = joblib.load(model_path(cfg))
assert b.info["method"] == "raw" and b.info["candidate"] == "features_hist"
folder = Path("release")
folder.mkdir(exist_ok=True)
model = folder / "pipeline.joblib"
joblib.dump(b.model, model, compress=3)
test = partition(cfg, "test")
p = b.probabilities(test[FINANCE])
np.testing.assert_array_equal(p, joblib.load(model).predict_proba(test[FINANCE])[:, 1])
report = read_json("reports/evaluation/metrics.json")
assert report["version"] == b.info["version"]
for k, v in metrics(test[TARGET], p, b.info["threshold"], cfg["cost"]).items():
    np.testing.assert_allclose(v, report["metrics"][k], atol=1e-12)
fp, tp, _ = roc_curve(test[TARGET], p)
idx = np.linspace(0, len(fp) - 1, 101, dtype=int)
table = pd.read_csv("reports/evaluation/comparison.csv")
save_json(
    "web/app/performance.json",
    dict(
        **report,
        curve=[{"x": fp[i], "y": tp[i]} for i in idx],
        comparison=table[["label", "cv_roc_auc_mean"]].to_dict("records"),
        importance=pd.read_csv("reports/evaluation/shap.csv").head().to_dict("records"),
    ),
)
save_json(
    folder / "manifest.json",
    {
        "version": b.info["version"],
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "edges": b.info["risk_edges"],
        "bands": b.info["risk_labels"],
    },
)
print("Exact probability parity and metrics verified", len(p))
