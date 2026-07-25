# LLM Cost Autopilot — Architecture

## System Overview

```
┌──────────────┐      POST /v1/completions     ┌──────────────────────────┐
│   Client      │ ──────────────────────────────→│   FastAPI Server         │
│  (curl, app)  │ ←─────────────────────────────│   (api/server.py)        │
└──────────────┘       Response + metadata      └──────────┬───────────────┘
                                                           │
                     ┌─────────────────────────────────────┤
                     │            Sync Path                │
                     ▼                                     ▼
               ┌──────────┐                       ┌───────────────┐
               │Classifier│                       │ LLM Provider  │
               │ predicts  │                       │ (send_request)│
               │ tier     │                       │               │
               └────┬─────┘                       └───────┬───────┘
                    │                                     │
                    ▼                                     ▼
               ┌──────────┐                       ┌───────────────┐
               │ Router   │                       │   Response    │
               │ selects  │──────────────────────→│   Returned    │
               │ model    │                       │   to Client   │
               └──────────┘                       └───────┬───────┘
                                                          │
                          ┌───────────────────────────────┘
                          │  Async Path (if verify_async=True)
                          ▼
                    ┌──────────────┐      ┌──────────────────┐
                    │  Background   │─────→│  DB (SQLite)     │
                    │  Verification │      │  RequestLog      │
                    │  (quality +   │      └──────────────────┘
                    │   escalation) │
                    └──────────────┘
```

## Component Details

### 1. Model Registry (`core/registry.py`)
- `ModelConfig` dataclass: provider, model_id, pricing, quality_tier
- `ModelRegistry`: in-memory store, loadable from `pricing.json`
- Supports hot-reload via API (`POST /v1/models/reload`)

### 2. Unified Provider (`core/provider.py`)
- Single `send_request(prompt, model_config)` interface
- Async SDK calls to OpenAI, Anthropic, Ollama
- Retry with exponential backoff (3 attempts)
- API key validation with clear error messages
- Configurable timeouts per provider

### 3. Complexity Classifier (`classifier/`)
- **features.py**: 6 features from prompt text (token count, keywords, constraints, context, output complexity)
- **model.py**: sklearn RandomForestClassifier (default) or LogisticRegression
- **dataset.py**: 200+ synthetic labeled prompts across 3 tiers
- Feedback loop: routing failures → new training examples → weekly retrain

### 4. Routing Engine (`core/router.py`)
- `RoutingMap`: YAML-defined tier→model mappings (hot-reloadable)
- `AutopilotRouter`: orchestrates classify → select → return model
- Tier 1 → cheapest (Haiku/Llama), Tier 2 → mid (GPT-4o-mini), Tier 3 → best (GPT-4o)

### 5. Quality Verification (`quality/`)
- **verifier.py**: LLM-as-judge (GPT-4o evaluates output quality 1-5)
- **escalator.py**: Auto-escalation to better model if quality < threshold
- **feedback.py**: Failure logging → retrain pipeline

### 6. Persistence (`db/`)
- **models.py**: SQLAlchemy `RequestLog` table with indexes
- **repository.py**: Full CRUD + aggregation queries (total cost, routing dist, quality dist, escalation rate)

### 7. API (`api/`)
- `POST /v1/completions`: Main endpoint — autopilot routes the request
- `GET /v1/models`: Available models + pricing
- `POST /v1/models/reload`: Hot-reload pricing
- `GET /v1/stats`: Cost savings summary
- `PUT /v1/routing-config`: Update tier mappings
- `GET /v1/health`: Health check

### 8. Dashboard (`dashboard/`)
- Streamlit app with Plotly charts
- Cost savings vs GPT-4o baseline
- Routing distribution (pie chart)
- Quality score distribution (histogram)
- Escalation rate

## Data Flow

1. Client sends prompt → FastAPI
2. Classifier predicts complexity tier (1/2/3)
3. Router selects cheapest model for that tier
4. `send_request()` calls provider, returns response
5. Response returned to client immediately
6. Background: verifier sends same prompt to GPT-4o, scores quality
7. If quality below threshold: escalation logged but response already sent
8. All data logged to SQLite

## Technology Choices

| Layer | Tool | Why |
|---|---|---|
| API | FastAPI | Async-native, auto-docs, production-grade |
| ML | scikit-learn | Lightweight, interpretable, good enough for routing |
| Persistence | SQLite | Zero-config, file-based, sufficient for audit trail |
| Dashboard | Streamlit | Fast to iterate, Python-native |
| LLM Clients | OpenAI + Anthropic SDKs | First-party, async support |
| Local LLM | Ollama HTTP | Free, private, good for dev/testing |
