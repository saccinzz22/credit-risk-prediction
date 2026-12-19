MODE ?= full
RUN = ./scripts/local
.PHONY: setup data eda baseline experiments tune train evaluate monitor api frontend mlflow test lint docker-up docker-down docker-verify
setup:
	uv sync --frozen --cache-dir .uv-cache
data eda baseline experiments tune train evaluate monitor:
	$(RUN) credit-risk $@ --mode $(MODE)
api:
	$(RUN) uvicorn credit_risk.api.main:app --host 127.0.0.1 --port 8000
frontend:
	$(RUN) streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
mlflow:
	$(RUN) mlflow ui --workers 1 --backend-store-uri sqlite:///artifacts/tracking.db --host 127.0.0.1 --port 5001
test:
	$(RUN) pytest -q
lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .
docker-up:
	docker compose up --build -d
docker-down:
	docker compose down
docker-verify:
	$(RUN) python scripts/check_service.py
