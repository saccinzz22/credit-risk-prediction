import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit_risk.api.main import create_app
from credit_risk.api.schemas import EXAMPLE, MAX_BATCH, MAX_BYTES


def test_package_and_endpoints(release):
    bundle = joblib.load(release)
    X = pd.DataFrame([EXAMPLE])
    p = bundle.probabilities(X)[0]
    assert 0 <= p <= 1
    np.testing.assert_array_equal(
        bundle.bands([0.199, 0.20, 0.50, 0.75]), ["Low", "Moderate", "High", "Very high"]
    )
    with pytest.raises(ValueError):
        bundle.probabilities(X.drop(columns="LIMIT_BAL"))
    with TestClient(create_app(release)) as client:
        assert client.get("/health").json()["ready"]
        assert client.get("/model/info").json()["evaluation"]["version"] == "fixture"
        assert client.get("/metrics").status_code == 200
        assert len(client.get("/openapi.json").json()["paths"]) == 6
        single = client.post("/predict", json=EXAMPLE).json()
        batch = client.post("/predict/batch", json={"records": [EXAMPLE] * 2}).json()
        assert single["probability"] == p and all(x["probability"] == p for x in batch)
        detail = client.post("/explain", json=EXAMPLE).json()
        assert detail["prediction"]["probability"] == p
        assert detail["baseline"] + sum(
            v["contribution"] for v in detail["contributions"]
        ) == pytest.approx(p, abs=1e-6)
        assert all(x["contribution"] > 0 for x in detail["increasing"])


def test_request_limits(release):
    with TestClient(create_app(release)) as client:
        for row in [
            dict(EXAMPLE, AGE=25),
            dict(EXAMPLE, PAY_0=-3),
            dict(EXAMPLE, LIMIT_BAL=0),
            dict(EXAMPLE, PAY_AMT2=-1),
            dict(EXAMPLE, PAY_0="2"),
            {},
        ]:
            assert client.post("/predict", json=row).status_code == 422
        for rows in [[], [EXAMPLE] * (MAX_BATCH + 1)]:
            assert client.post("/predict/batch", json={"records": rows}).status_code == 422
        assert client.post("/predict", content=b"x" * (MAX_BYTES + 1)).status_code == 413


def test_unready_service(tmp_path):
    with TestClient(create_app(tmp_path / "missing")) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=EXAMPLE).status_code == 503


def test_nonfinite_input_returns_field_error(release):
    import json

    with TestClient(create_app(release)) as client:
        reply = client.post(
            "/predict",
            content=json.dumps(EXAMPLE | {"LIMIT_BAL": float("nan")}),
            headers={"Content-Type": "application/json"},
        )
        assert reply.status_code == 422
        error = reply.json()["detail"][0]
        assert error["loc"][-1] == "LIMIT_BAL" and "input" not in error
