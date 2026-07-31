# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-07-31

### Added
- **Core routing engine**: Complexity classifier routes prompts to cheapest capable model
- **Multi-provider support**: OpenAI, Anthropic, and Ollama (local) providers
- **Quality verification**: Async LLM-as-judge quality scoring with auto-escalation
- **FastAPI service**: REST API with structured logging and request tracing
- **Streamlit dashboard**: Real-time cost savings visualization
- **CLI**: Train, route, send, stats, dataset, and evaluate commands
- **Docker**: Multi-service orchestration (API, worker, dashboard)
- **CI/CD**: GitHub Actions with lint, typecheck, test, and Docker build
- **42 unit tests** covering classifier, routing, DB, API schemas, and features

### Production Features
- API key authentication (`X-API-Key` header)
- CORS middleware (configurable origins)
- Rate limiting (configurable per-IP sliding window)
- Daily cost budget with automatic local-model fallback
- Prometheus-compatible metrics endpoint (`/v1/metrics`)
- Demo mode (mock responses, no API keys needed)
- Docker healthchecks with dependency ordering
- Structured JSON logging with request IDs

### Architecture
- sklearn RandomForest classifier with 6 hand-crafted features
- 3-tier routing: simple→Haiku, moderate→GPT-4o-mini, complex→GPT-4o
- Background worker for weekly classifier retraining
- SQLite persistence with SQLAlchemy ORM
- Configurable routing via YAML (hot-reloadable via API)
