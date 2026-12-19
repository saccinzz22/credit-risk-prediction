"""Configuration and atomic result files. Commands run from the repository root."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml


def config() -> dict:
    cfg = yaml.safe_load(Path(os.getenv("CREDIT_CONFIG", "configs/base.yaml")).read_text())
    for key in ("raw", "processed", "artifacts", "reports"):
        cfg[key] = Path(cfg[key])
        cfg[key].mkdir(parents=True, exist_ok=True)
    if not 0 < cfg["validation_fraction"] + cfg["test_fraction"] < 1:
        raise ValueError("Invalid split fractions")
    edges = cfg["risk_edges"]
    if not 0 < min(edges) <= max(edges) < 1 or sorted(set(edges)) != edges:
        raise ValueError("Risk edges must increase strictly inside (0, 1)")
    if len(cfg["risk_labels"]) != len(edges) + 1:
        raise ValueError("Supply one label per risk interval")
    return cfg


def save_json(path: str | Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)

    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(payload, tmp, indent=2, default=convert, allow_nan=False)
        tmp.write("\n")
    os.chmod(tmp.name, 0o644)
    os.replace(tmp.name, path)


def read_json(path):
    return json.loads(Path(path).read_text())
