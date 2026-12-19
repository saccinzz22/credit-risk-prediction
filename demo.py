"""Small public entrypoint. The original lab API also supports custom releases."""

import hashlib
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import BackgroundTasks, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from credit_risk.api.schemas import Batch, Prediction, Record
from credit_risk.config import read_json
from service_limits import configure, count

app = FastAPI(title="Credit Risk • educational inference")
manifest = read_json("release/manifest.json")
scores = read_json("reports/evaluation/metrics.json")
model = Path("release/pipeline.joblib")
if (
    hashlib.sha256(model.read_bytes()).hexdigest() != manifest["sha256"]
    or manifest["version"] != scores["version"]
):
    raise RuntimeError("Model and report must match the release")
pipe = joblib.load(model)
engine = shap.TreeExplainer(pipe[-1], feature_perturbation="tree_path_dependent")


@app.exception_handler(RequestValidationError)
async def invalid(request, error):
    return JSONResponse({"detail": "Check all 19 financial fields and status codes."}, 422)


@app.get("/health")
def health():
    return {"ready": True, "model_version": manifest["version"]}


@app.get("/model-info")
@app.get("/model/info")
def information():
    return {
        **manifest,
        "threshold": scores["metrics"]["threshold"],
        "input": Record.model_json_schema(),
    }


@app.get("/metrics")
def metrics():
    return scores


def score(records):
    t = time.perf_counter()
    frame = pd.DataFrame([r.model_dump() for r in records])
    values = pipe[:-1].transform(frame)
    prob = pipe[-1].predict_proba(values)[:, 1]
    return values, [
        Prediction(
            probability=p,
            predicted_class=int(p >= scores["metrics"]["threshold"]),
            risk_band=manifest["bands"][np.searchsorted(manifest["edges"], p, side="right")],
            model_version=manifest["version"],
            timestamp=datetime.now(UTC),
            latency_ms=(time.perf_counter() - t) * 1000,
        )
        for p in prob
    ]


@app.post("/predict/batch")
def batch(data: Batch):
    return score(data.records)[1]


@app.post("/predict")
def predict(data: Record, tasks: BackgroundTasks):
    result = score([data])[1][0]
    tasks.add_task(count, result.risk_band)
    return result


@app.post("/explain")
def explain(data: Record, tasks: BackgroundTasks):
    values, results = score([data])
    exp = engine(values)[0]
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    parts = sorted(
        [
            {"feature": name, "value": float(v), "contribution": float(c)}
            for name, v, c in zip(names, values[0], exp.values)
        ],
        key=lambda x: -abs(x["contribution"]),
    )
    tasks.add_task(count, results[0].risk_band)
    return {
        "prediction": results[0],
        "baseline": float(exp.base_values),
        "units": "log odds",
        "contributions": parts,
    }


configure(app)
