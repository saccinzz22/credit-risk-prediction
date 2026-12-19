"""FastAPI lifespan owns one trusted model and explainer per process."""

import logging
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from shap.utils._exceptions import ExplainerError
from starlette.responses import JSONResponse
from threadpoolctl import threadpool_limits

from ..config import config, read_json
from ..explain import Explainer
from ..release import model_path
from .schemas import (
    MAX_BYTES,
    Batch,
    Evaluation,
    Explanation,
    Health,
    ModelInfo,
    Prediction,
    Record,
)

LOG = logging.getLogger("credit_risk.api")


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > MAX_BYTES:
                return await JSONResponse({"detail": "Request exceeds 512 KiB"}, 413)(
                    scope, receive, send
                )
            body.extend(chunk)
            if not event.get("more_body", False):
                break

        async def replay():
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def create_app(artifact: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        cfg = config()
        app.state.bundle = None
        app.state.engine = None
        app.state.evaluation = None
        with threadpool_limits(limits=cfg["workers"]):
            try:
                path = artifact or model_path(cfg)
                bundle = joblib.load(path)
                app.state.bundle = bundle
                if (path.parent / "background.joblib").exists():
                    app.state.engine = Explainer(
                        bundle, joblib.load(path.parent / "background.joblib")
                    )
                metrics_file = path.parent / "evaluation" / "metrics.json"
                if metrics_file.exists():
                    scores = read_json(metrics_file)
                    if scores["version"] != bundle.info["version"]:
                        raise ValueError("Evaluation/model version mismatch")
                    app.state.evaluation = scores
            except FileNotFoundError:
                LOG.warning("Model release unavailable at startup")
            yield

    app = FastAPI(
        title="Credit Risk Intelligence",
        version="1.0.0",
        lifespan=lifespan,
        description="Historical educational demonstration. Scores must not determine credit eligibility.",
    )
    app.add_middleware(BodyLimit)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        # Omit raw financial values and nonfinite floats from JSON error bodies.
        errors = [{key: error[key] for key in ("loc", "type", "msg")} for error in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    def loaded():
        if app.state.bundle is None:
            raise HTTPException(503, "Model unavailable. Build or mount a trusted release.")
        return app.state.bundle

    def score(records: list[Record]) -> list[Prediction]:
        bundle = loaded()
        start = time.perf_counter()
        X = pd.DataFrame([r.model_dump() for r in records])
        probs = bundle.probabilities(X)
        labels = bundle.classify(probs)
        bands = bundle.bands(probs)
        elapsed = (time.perf_counter() - start) * 1000
        stamp = datetime.now(UTC)
        LOG.info(
            "prediction model=%s records=%d latency_ms=%.3f",
            bundle.info["version"],
            len(records),
            elapsed,
        )
        return [
            Prediction(
                probability=p,
                predicted_class=c,
                risk_band=b,
                model_version=bundle.info["version"],
                timestamp=stamp,
                latency_ms=elapsed,
            )
            for p, c, b in zip(probs, labels, bands)
        ]

    @app.get("/health", response_model=Health)
    def health(response: Response):
        bundle = app.state.bundle
        if bundle is None:
            response.status_code = 503
        return {
            "ready": bundle is not None,
            "model_version": bundle.info["version"] if bundle else None,
        }

    @app.get("/model/info", response_model=ModelInfo)
    def info():
        return {
            **loaded().info,
            "evaluation": app.state.evaluation,
            "input_schema": Record.model_json_schema(),
        }

    @app.get("/metrics", response_model=Evaluation)
    def metrics():
        loaded()
        if app.state.evaluation is None:
            raise HTTPException(503, "Verified evaluation unavailable for this version")
        return app.state.evaluation

    @app.post("/predict", response_model=Prediction)
    def predict(record: Record):
        return score([record])[0]

    @app.post("/predict/batch", response_model=list[Prediction])
    def batch(data: Batch):
        return score(data.records)

    @app.post("/explain", response_model=Explanation)
    def explain(record: Record):
        prediction = score([record])[0]
        if app.state.engine is None:
            raise HTTPException(503, "Explanation background unavailable")
        try:
            local = app.state.engine.local(pd.DataFrame([record.model_dump()]))
        except (ValueError, AssertionError, RuntimeError, ExplainerError) as err:
            LOG.error("Explanation computation failed for model %s", prediction.model_version)
            raise HTTPException(503, "Explanation unavailable for this request") from err
        return dict(prediction=prediction, **local)

    return app


app = create_app()
