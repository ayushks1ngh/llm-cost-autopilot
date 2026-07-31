# Contributing to LLM Cost Autopilot

Thanks for your interest in contributing! This guide will help you get started.

## Development Setup

```bash
# Clone and install
git clone https://github.com/ayushks1ngh/llm-cost-autopilot.git
cd llm-cost-autopilot
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Train the classifier
python -m costautopilot.cli dataset -n 200
python -m costautopilot.cli train

# Verify everything works
make ci
```

## Running Locally

```bash
# Demo mode (no API keys needed)
make demo

# With real API keys
cp .env.example .env
# Edit .env with your keys
make run-api
```

## Code Quality

We use:
- **ruff** for linting and formatting
- **mypy** for type checking
- **pytest** for testing

Run all checks:
```bash
make ci
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Add tests for new functionality
5. Run `make ci` to verify
6. Commit with a descriptive message
7. Push and open a PR

## Commit Messages

Use conventional commits:
- `feat:` new features
- `fix:` bug fixes
- `docs:` documentation changes
- `test:` adding or updating tests
- `chore:` maintenance tasks

## Architecture

See [docs/architecture.md](docs/architecture.md) for the system design.

Key directories:
- `src/costautopilot/core/` — Model registry, provider abstraction, routing
- `src/costautopilot/classifier/` — Complexity classification (sklearn)
- `src/costautopilot/quality/` — Async quality verification and escalation
- `src/costautopilot/api/` — FastAPI service layer
- `src/costautopilot/dashboard/` — Streamlit visualization

## Adding a New LLM Provider

1. Add model config to `configs/pricing.json`
2. Add provider call in `src/costautopilot/core/provider.py`
3. Update routing config in `configs/routing_config.yaml`
4. Add tests

## Adding New Features to the Classifier

1. Add feature extraction in `src/costautopilot/classifier/features.py`
2. Update the feature vector in `classifier/model.py`
3. Regenerate training data: `costautopilot dataset -n 200`
4. Retrain: `costautopilot train`
5. Evaluate: `costautopilot evaluate`

## Questions?

Open an issue — happy to help!
