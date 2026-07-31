.PHONY: install dev install-dev lint format typecheck test test-coverage clean build run-api run-dashboard run-worker docker-up docker-down docker-logs demo all

install:
	pip install -e .

dev: install-dev

install-dev:
	pip install -e ".[dev]"

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

format-check:
	ruff format --check src/ tests/

typecheck:
	mypy src/

test:
	pytest

test-coverage:
	pytest --cov=src/costautopilot --cov-report=term-missing --cov-report=html

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache __pycache__ htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

# --- Run locally ---

run-api:
	uvicorn costautopilot.api.server:app --reload --host 0.0.0.0 --port 8000

run-dashboard:
	streamlit run src/costautopilot/dashboard/app.py

run-worker:
	python -m costautopilot.worker.tasks

# --- Demo mode (no API keys needed) ---

demo: demo-train demo-api

demo-train:
	@echo "→ Generating training data and training classifier..."
	python -m costautopilot.cli dataset -n 200
	python -m costautopilot.cli train
	@echo "✓ Classifier trained"

demo-api:
	@echo "→ Starting API in demo mode (mock responses, no API keys needed)..."
	AUTOPILOT_DEMO_MODE=true uvicorn costautopilot.api.server:app --host 0.0.0.0 --port 8000

demo-docker:
	AUTOPILOT_DEMO_MODE=true docker compose up --build

# --- Load test (requires running API) ---

load-test:
	python scripts/load_test.py --url http://localhost:8000 --parallel 10

# --- Docker ---

docker-up:
	docker compose up --build

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

# --- Build & Release ---

build:
	pip install build && python -m build

# --- Full CI pipeline ---

ci: lint format-check typecheck test

all: install-dev lint typecheck test
