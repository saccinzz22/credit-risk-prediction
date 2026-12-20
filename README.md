# Credit Risk Intelligence

**[Live app](https://credit-risk-prediction-s22.vercel.app)** · [Render mirror](https://credit-risk-prediction-s22.onrender.com) · [API reference](https://credit-risk-prediction-s22.onrender.com/docs) · [Health](https://credit-risk-prediction-s22.onrender.com/health)

The Vercel dashboard loads independently. The first calculation or search after inactivity can take 60–90 seconds while the free Render API wakes up.

**Explainable default prediction and risk assessment on a historical Taiwanese card portfolio.** This project traces a probability estimate from an immutable UCI workbook through CPU experiments, model selection, a versioned release and a live prediction API.

On **4,500 held-out customers**, the frozen histogram gradient boosting model achieved **0.7835 ROC-AUC** (95% bootstrap interval 0.7665–0.7994), **0.5600 average precision** and **0.1343 Brier score**. Under the illustrative cost policy it caught **840 of 996 defaults**, with **1,676 false positives**. Those counts explain the practical consequence of the threshold better than a single accuracy figure.

![Running dashboard with held-out performance and observed default rates across risk bands](docs/dashboard.png)

## Question, data and intended use

Can the preceding six months of limit, statement, repayment-status and payment information estimate default on the next payment? The objectives are to compare classical models fairly, evaluate probability reliability, quantify the consequences of alternative thresholds, explain individual scores and expose reproducible inference.

The public UCI dataset covers 30,000 customers and 23 original predictors in Taiwan, April–September 2005. Default prevalence is 22.12%. The model receives 19 financial fields. Source ID is used for splitting, and age, sex, education and marital status are retained for audit. Historical coverage, sampling bias and demographic proxies limit generalisation. The dataset is unrepresentative of contemporary Indian borrowers. This educational prototype is unsuitable for actual lending decisions. [UCI dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [Data dictionary](docs/data_dictionary.md) · [Model card](docs/model_card.md)

## Workflow

```mermaid
flowchart LR
  A[Checksum-verified workbook] --> B[Customer-level partitions]
  B --> C[Training EDA and five-fold CV]
  C --> D[Feature and imbalance experiments]
  D --> E[Optuna and model selection]
  E --> F[Calibration and threshold validation]
  F --> G[Versioned joblib release]
  G --> H[Held-out evaluation and SHAP]
  G --> I[FastAPI]
  I --> J[Next.js or Streamlit]
  I --> L[Supabase daily band counts]
  H --> J
  D --> K[MLflow and SQLite]
  F --> K
```

A custom transformer computes utilisation, delays, delay streak, six-month balance/payment trends, variability and time-aligned repayment ratios. September's payment is paired with August's positive bill. The original signed bills and status codes are preserved. Fold-local preprocessing uses one-hot coding and standardisation for logistic regression and unscaled numeric inputs for tree models. Imbalanced-learn performs training-only resampling. [Architecture](docs/architecture.md) · [Feature code](src/credit_risk/features.py)

## Results

All comparisons used the same five stratified folds on 21,000 customers. Three disjoint validation subsets of 1,500 customers each supported selection, calibration fitting and threshold selection. Test customers were first scored after the model and policy were frozen.

| Raw-feature baseline | CV ROC-AUC | CV average precision | Fit, seconds |
|---|---:|---:|---:|
| Dummy | 0.5000 | 0.2212 | 0.024 |
| Logistic regression | 0.7688 | 0.5449 | 0.112 |
| Decision tree | 0.7579 | 0.5130 | 0.110 |
| Random forest | 0.7813 | 0.5568 | 1.119 |
| Histogram gradient boosting | 0.7831 | 0.5628 | 0.167 |
| XGBoost | 0.7798 | 0.5543 | 0.074 |
| LightGBM | 0.7827 | 0.5600 | 0.127 |

- **Features and tuning.** Adding 21 summaries moved histogram boosting from 0.7831 to 0.7866 CV ROC-AUC. Forty Optuna trials compared histogram boosting and LightGBM variants. The original engineered histogram configuration survived the ranking, calibration, cost and simplicity criteria.
- **Imbalance.** Random oversampling raised selection recall for logistic regression from 0.337 to 0.539 at a fixed 0.5 threshold. Its Brier score worsened from 0.139 to 0.182. The released estimator uses the original class distribution.
- **Calibration.** Raw, sigmoid and isotonic validation Brier scores were 0.136843, 0.136882 and 0.139066. Raw probabilities won by a small margin.
- **Policy.** With a missed default costing five hypothetical units and a false alarm one, policy-validation cost was 1,095 at threshold 0.5, 880 at the F1 optimum of 0.295, and 826 at the cost optimum of 0.135. The frozen test precision and recall were 0.3339 and 0.8434.
- **Explainability.** Delayed-month count, mean positive delay and September status had the largest mean absolute SHAP contributions on the 160-customer diagnostic sample. Local waterfalls explain base log odds. A separate permutation analysis measures changes in ranking when an original financial field is shuffled.

The comparison table includes training durations, warm single-record inference, full 1,500-row batch latency, size, fold deviations and validation metrics for all 17 candidate configurations. [Nine experiments](reports/experiment_report.md) · [Machine-readable comparison](reports/evaluation/comparison.csv) · [Held-out metrics](reports/evaluation/metrics.json)

## Launch the web demo

The public entry point uses the same fitted scikit-learn pipeline. The 100 KiB release contains no applicant rows. The checksum and report version are checked before loading. Only load trusted joblib files. The local explanations use path-dependent TreeSHAP so the background records stay private. The global study used interventional SHAP. The deployment export matched all 4,500 original test probabilities exactly.

```sh
# Python 3.12, uv and Node 22
(cd web && npm ci && npm run build)
uv venv .demo --python 3.12
uv pip install --python .demo/bin/python -r requirements-demo.txt
OMP_NUM_THREADS=1 .demo/bin/python -m uvicorn demo:app --port 8000
```

Open http://localhost:8000 or /docs. This version serves the Next.js static export, supports /model-info and returns all signed local contributions from /explain. Run scripts/export_demo.py with the research environment after a full refresh. Source lives in src/credit_risk, release/ contains the fitted pipeline, reports/ contains evaluation evidence and web/ contains the TypeScript dashboard.

For Render Free use render.yaml or run bash build.sh and the start command shown there. For Vercel Hobby import web/ with NEXT_PUBLIC_API_URL set to the API origin. Allow that exact frontend origin via ALLOWED_ORIGINS. Optional Supabase counts require supabase/001_counts.sql and the backend-only variables in .env.example. No financial values are persisted. The single process limits writes to 30 per address per minute, 120 total. A free instance can sleep between visits.

## Install and reproduce

Use Python 3.12 and uv. The recorded run used Python 3.12.3 on ARM64 macOS with two workers. No cloud account or GPU is required. From the repository root, run the following commands in order.

```sh
make setup
make data
make eda
make baseline
make experiments
make tune
make train
make evaluate
make monitor
make test
make lint
```

The first setup needs package-index access and the first ingestion needs UCI access. Training products, raw data, SQLite and the virtual environment are local and ignored by Git. Checked-in reports preserve the documented full run. The research API needs a local release. The web demo ships its fitted pipeline separately. To explore three-fold CV and five trials per model, use `make baseline MODE=quick` and `make tune MODE=quick`. Final test evaluation uses the full workflow. A new release gets its own version. Repeated evaluation of the same completed release reuses its saved result.

Use separate terminals for the services.

| Service | Start | Address |
|---|---|---|
| Prediction API and Swagger UI | `make api` | http://127.0.0.1:8000/docs |
| Seven-page dashboard | `make frontend` | http://127.0.0.1:8501 |
| Local MLflow UI | `make mlflow` | http://127.0.0.1:5001 |

The dashboard covers the project, training EDA, model comparison, individual assessment, CSV batches, validation thresholds and fairness/explainability. The individual form includes synthetic examples. Live scoring calls FastAPI, while analytical views use the version-labelled reports.

### Use uv without Make

`scripts/local` invokes `uv run --frozen`, bounds CPU parallelism and configures the Apple Silicon OpenMP library bundled with the scikit-learn wheel. It handles repository paths containing spaces.

```sh
uv sync --frozen --cache-dir .uv-cache
./scripts/local credit-risk data
./scripts/local credit-risk eda
./scripts/local credit-risk baseline --mode full
./scripts/local credit-risk experiments --mode full
./scripts/local credit-risk tune --mode full
./scripts/local credit-risk train --mode full
./scripts/local credit-risk evaluate
./scripts/local credit-risk monitor
./scripts/local uvicorn credit_risk.api.main:app --host 127.0.0.1 --port 8000
./scripts/local streamlit run frontend/app.py --server.address 127.0.0.1
./scripts/local mlflow ui --workers 1 --backend-store-uri sqlite:///artifacts/tracking.db --port 5001
./scripts/local pytest -q
./scripts/local ruff check .
./scripts/local ruff format --check .
```

Use `CREDIT_CONFIG` for another YAML recipe, `CREDIT_MODEL` for a specific trusted package, `CREDIT_API` for the frontend's API address and `CREDIT_REPORTS` for published analytics. The default cost matrix, split fractions, search budgets, risk bands, worker cap and paths are in configs/base.yaml. Rerun ingestion after changing split settings. A changed training recipe gets a distinct experimental cache. [Configuration](configs/base.yaml)

## API and demonstration

```sh
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/model/info
curl -s -H 'Content-Type: application/json' --data-binary @examples/customer.json http://127.0.0.1:8000/predict
curl -s -H 'Content-Type: application/json' --data-binary @examples/customer.json http://127.0.0.1:8000/explain
curl -s http://127.0.0.1:8000/metrics
./scripts/local python scripts/check_service.py
```

The included synthetic example returned probability **0.07346204**, class **0** and band **Low** with the recorded release. Responses include version, UTC timestamp and latency in milliseconds. POST /predict/batch accepts an object with a records array of 1–256 complete customers. The 512 KiB limit is checked before JSON parsing. Unexpected fields, omitted financial features, invalid status codes and nonfinite inputs produce validation errors. /explain returns signed contributions, input values, baseline and output units. /metrics serves only the verified evaluation of the loaded version. [Example payload](examples/customer.json) · [API schema and types](src/credit_risk/api/schemas.py)

## Docker and quality checks

The image builds a locked Python 3.12 environment, installs Linux OpenMP and runs the application as a non-root user. Start from a built local release. If native services are running, stop them before binding the same ports.

```sh
docker compose build
make docker-up
docker compose ps
docker compose logs api frontend
make docker-verify
make docker-down
```

For the optional tracking service, run `LOCAL_UID=$(id -u) LOCAL_GID=$(id -g) docker compose --profile tracking up -d` from the repository directory. Host bind mounts persist model and tracking data. The parity script compares the HTTP score and version with the host package. Verified on ARM64 Docker Desktop on December 14, 2026. Both services passed health checks, the frontend reached the API over Compose, and the example prediction matched the host model at 0.07346204.

## Limitations and future work

A stronger external assessment would use newer cohorts, forward-period testing, borrower-level identity verification, and cost estimates tied to a defined operational workflow. Delayed outcomes would enable labelled monitoring in addition to distribution checks. The current snapshot cannot measure these effects.

**Attribution.** I-Cheng Yeh, *Default of Credit Card Clients*, UCI Machine Learning Repository. The dataset is distributed under CC BY 4.0. Source data remain under that licence. The project code uses the MIT licence. [Dataset DOI](https://doi.org/10.24432/C55S3H) · [Code licence](LICENSE)
