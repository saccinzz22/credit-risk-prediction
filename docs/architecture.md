# Architecture and operational boundaries

```mermaid
flowchart TD
  U[UCI XLS + SHA-256] --> V[Schema and ID validation]
  V --> T[Training customers]
  V --> S[Selection cohort]
  V --> C[Calibration cohort]
  V --> P[Policy cohort]
  V --> H[Sealed test cohort]
  T --> E[Fold-local sampler, features, preprocessing, model]
  E --> O[Optuna and baseline comparisons]
  O --> M[Selected fitted pipeline]
  S --> M
  M --> K[Compare base, sigmoid and isotonic]
  C --> K
  S --> K
  K --> D[Freeze package and threshold]
  P --> D
  D --> R[Versioned registry]
  H --> F[One final evaluation and diagnostics]
  R --> F
  R --> A[FastAPI lifespan]
  A --> UI[Streamlit]
  F --> UI
  E --> L[Local MLflow and SQLite]
  D --> L
  F --> L
```

The Python package owns the feature contract and prediction logic. Independent CLI stages produce auditable files. Only training and selection data are read by candidate comparison. The policy and calibration sets enter after candidate fitting. Every fold fits its own preprocessing. Optuna can reuse transformed arrays across trial estimators because the rows and preprocessing are fixed within each fold.

The registry consists of release directories and an atomically written current.json pointer. A release includes a compressed trusted joblib artifact, version, schema, learned preprocessing, calibration, policy, seed, dependency versions, threshold curve and the explanation background. Final metrics live inside that release. Model and evaluation versions are checked at service startup. Existing releases remain available when a new model is trained. The HTTP API loads its package once per process and returns its version with every score. Restart the API to serve a newly selected release.

The Streamlit process reads analytical outputs from reports and calls FastAPI for live scores. The threshold slider reads saved validation operating points. Batch input lives in memory, and logging records counts, timings and the model version. Local services bind to loopback. The Compose network routes the frontend through the api service name. The SQLite store and artifact directory remain on the host. This is a single-researcher local pipeline. Concurrent writes to one training workspace are outside its design.
