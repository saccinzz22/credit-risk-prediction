"""Original input contract and versioned HTTP response types."""

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, create_model

from ..data import BILLS, FINANCE, PAYS, STATUS

MAX_BATCH = 256
MAX_BYTES = 512 * 1024
# Broad transport limits leave room beyond the historical cohort's observed range.
Money = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1e12, le=1e12)]
Payment = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=1e12)]
Limit = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0, le=1e12)]
Code = Annotated[int, Field(strict=True, ge=-2, le=9)]
EXAMPLE = dict(
    LIMIT_BAL=100000,
    **dict.fromkeys(STATUS, 0),
    **dict.fromkeys(BILLS, 25000),
    **dict.fromkeys(PAYS, 4000),
)
Record = create_model(
    "Record",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]}),
    **{
        c: (
            Limit if c == "LIMIT_BAL" else Code if c in STATUS else Payment if c in PAYS else Money,
            ...,
        )
        for c in FINANCE
    },
)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[Record] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    probability: float
    predicted_class: int
    risk_band: str
    model_version: str
    timestamp: datetime
    latency_ms: float


class Contribution(BaseModel):
    feature: str
    value: float
    contribution: float


class Explanation(BaseModel):
    prediction: Prediction
    units: str
    baseline: float
    base_probability: float
    increasing: list[Contribution]
    decreasing: list[Contribution]
    contributions: list[Contribution]
    interpretation: str


class Health(BaseModel):
    ready: bool
    model_version: str | None


class Evaluation(BaseModel):
    version: str
    test_n: int
    metrics: dict[str, float]
    confidence_95: dict[str, dict[str, float]]
    bootstrap_draws: int
    explanation_units: str


class ModelInfo(BaseModel):
    version: str
    model_type: str
    feature_names: list[str]
    input_schema: dict
    method: str
    threshold: float
    risk_edges: list[float]
    risk_labels: list[str]
    validation: dict[str, float]
    evaluation: Evaluation | None
