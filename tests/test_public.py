import numpy as np
import pytest
from fastapi.testclient import TestClient

from credit_risk.api.schemas import EXAMPLE
from credit_risk.data import STATUS
from demo import app


def test_public():
    with TestClient(app) as c:
        for a, b in [([0] * 6, "Low"), ([0, 2, 2, 0, 0, 0], "Moderate"), ([2] * 6, "High")]:
            r = EXAMPLE | dict(zip(STATUS, a))
            p = c.post("/predict", json=r).json()
            e = c.post("/explain", json=r).json()
            assert p["risk_band"] == b
            assert p["probability"] == e["prediction"]["probability"]
            z = e["baseline"] + sum(i["contribution"] for i in e["contributions"])
            assert 1 / (1 + np.exp(-z)) == pytest.approx(p["probability"])
        for path in ("health", "model-info", "metrics", "docs"):
            assert c.get("/" + path).is_success
        assert c.post("/predict", json={}).status_code == 422
        assert c.post("/predict", content=b"x" * 530000).status_code == 413
        for _ in range(31):
            r = c.post("/predict", json={})
        assert r.status_code == 429
