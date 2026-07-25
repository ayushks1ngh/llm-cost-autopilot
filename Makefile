.PHONY: install dev install-dev lint format typecheck test clean build run-api run-dashboard run-worker docker-up

install:
	pip install -e .

dev: install-dev

install-dev:
	pip install -e ".[dev]"

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

typecheck:
	mypy src/

test:
	pytest

test-coverage:
	pytest --cov=src/costautopilot --cov-report=term-missing

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

run-api:
	uvicorn costautopilot.api.server:app --reload --host 0.0.0.0 --port 8000

run-dashboard:
	streamlit run src/costautopilot/dashboard/app.py

run-worker:
	python -m costautopilot.worker.tasks

docker-up:
	docker compose up --build

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

build:
	pip install build && python -m build

all: install-dev lint typecheck test
