"""Compare the running HTTP service to the local trusted release, including its version."""

import json
import os
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd

from credit_risk.config import config
from credit_risk.release import model_path


def main():
    bundle = joblib.load(model_path(config()))
    row = json.loads(Path("examples/customer.json").read_text())
    base = os.getenv("CREDIT_API", "http://127.0.0.1:8000")
    with httpx.Client(base_url=base, timeout=20) as client:
        for route in ("/health", "/model/info", "/metrics", "/openapi.json"):
            client.get(route).raise_for_status()
        response = client.post("/predict", json=row)
        response.raise_for_status()
        pred = response.json()
        assert pred["model_version"] == bundle.info["version"]
        np.testing.assert_allclose(
            [pred["probability"]], bundle.probabilities(pd.DataFrame([row])), atol=1e-10
        )
        batch = client.post("/predict/batch", json={"records": [row, row]})
        batch.raise_for_status()
        np.testing.assert_allclose([r["probability"] for r in batch.json()], pred["probability"])
        explained = client.post("/explain", json=row)
        explained.raise_for_status()
        assert explained.json()["prediction"]["predicted_class"] == pred["predicted_class"]
        print(f"Verified service parity for {pred['model_version']}, p={pred['probability']:.8f}")


if __name__ == "__main__":
    main()
