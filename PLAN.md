# LLM Cost Autopilot — Build Plan

## What

An intelligent routing layer that sits in front of multiple LLM providers, analyzes each request's complexity, routes it to the cheapest capable model, and continuously validates correctness.

## Why This Lands Interviews

Every company running LLMs at scale is bleeding money on over-provisioned model calls. Building a cost optimizer signals you understand AI engineering as a business problem — the gap between junior and senior.

## Architecture

```
┌──────────┐   POST /v1/completions   ┌──────────────────────┐
│  Client   │ ─────────────────────────→│  FastAPI Router      │
└──────────┘ ←─────────────────────────│  (autopilot.api)      │
     │        Response + metadata      └──────────┬───────────┘
     │                                            │
     │        ┌───────────────────────────────────┤
     │        │                                   │
     ▼        ▼                                   ▼
┌──────────┐ ┌──────────┐               ┌──────────────────┐
│ Response │ │Classifier│               │ Background Worker│
│ Returned  │ │ extracts │               │ (async verifier)  │
│ to user   │ │ features │               │                  │
└──────────┘ │ & routes │               │ 1. Send to best  │
             └────┬─────┘               │    model         │
                  │                     │ 2. Compare       │
                  ▼                     │ 3. Score quality │
          ┌──────────────┐             │ 4. Log results   │
          │ LLM Provider │             │ 5. Escalate if   │
          │ (OpenAI/     │             │    needed        │
          │  Anthropic/  │             └──────────────────┘
          │  Ollama)     │
          └──────────────┘
```

## Phases

### Phase 1 — Unified Model Interface (Days 1–3)

- [ ] 1.1 `core/registry.py` — `ModelConfig` dataclass (provider, model_id, cost per input token, cost per output token, avg latency, quality tier)
- [ ] 1.2 Populate registry with real pricing: GPT-4o, GPT-4o-mini, Claude Sonnet, Claude Haiku, local Llama (Ollama)
- [ ] 1.3 `core/provider.py` — `send_request(prompt, model_config)` unified interface backed by OpenAI SDK, Anthropic SDK, Ollama HTTP
- [ ] 1.4 `core/response.py` — Standardized `LLMResponse` (output text, tokens used, latency, cost, model_id)
- [ ] 1.5 Test every provider: same 10 prompts → log outputs, costs, latencies → validate abstraction layer

### Phase 2 — Complexity Classifier (Days 3–6)

- [ ] 2.1 Define 3 complexity tiers:
  - Tier 1 (simple): reformatting, extraction, basic Q&A from context
  - Tier 2 (moderate): summarization, classification, structured analysis
  - Tier 3 (complex): multi-step reasoning, creative gen, nuanced judgment
- [ ] 2.2 `classifier/features.py` — Feature extraction: token count, instruction keywords ("analyze", "compare"), constraint count, context presence, output format complexity
- [ ] 2.3 Build 200+ labeled prompts across all 3 tiers in `data/prompts.jsonl`
- [ ] 2.4 `classifier/model.py` — Train scikit-learn model (logistic regression or random forest); target ≥80% accuracy
- [ ] 2.5 `configs/routing_config.yaml` — Map tier→model (T1→Haiku/Llama, T2→GPT-4o-mini/Sonnet, T3→GPT-4o)

### Phase 3 — Async Quality Verification Loop (Days 6–9)

- [ ] 3.1 Define quality thresholds per task type (extraction: key field recall; summarization: LLM-as-judge ≥4/5; classification: label agreement with GPT-4o)
- [ ] 3.2 `quality/verifier.py` — Async verifier: send prompt to highest-tier model, compare outputs, score agreement
- [ ] 3.3 `quality/escalator.py` — Auto-escalation: if quality fails, re-run with higher-tier model (if latency permits), return better result
- [ ] 3.4 `quality/feedback.py` — Log escalation events, feed failures back as new training examples
- [ ] 3.5 Weekly retrain pipeline: classifier improves over time from failure data

### Phase 4 — Logging & Cost Dashboard (Days 9–11)

- [ ] 4.1 `db/models.py` — SQLAlchemy schema: timestamp, prompt_hash, complexity_tier, routed_model, cost, latency, quality_score, escalated
- [ ] 4.2 `db/repository.py` — Repository pattern (ai-track style) for all DB operations
- [ ] 4.3 Structured JSON logging for full audit trail
- [ ] 4.4 `dashboard/app.py` — Streamlit dashboard:
  - Total cost/day/week vs "all GPT-4o" baseline ("You saved $X")
  - Routing distribution (pie chart)
  - Quality score distribution (histogram)
  - Escalation rate over time (line chart)
- [ ] 4.5 **Money shot metric**: Cost reduction % prominently displayed

### Phase 5 — FastAPI Service (Days 11–13)

- [ ] 5.1 `api/server.py` — `POST /v1/completions`: accepts standard chat request, autopilot chooses model, returns response + metadata
- [ ] 5.2 `api/schemas.py` — Pydantic request/response schemas
- [ ] 5.3 `GET /v1/models` — list available models + costs
- [ ] 5.4 `GET /v1/stats` — cost savings summary
- [ ] 5.5 `PUT /v1/routing-config` — update tier→model mapping without redeploy
- [ ] 5.6 `configs/pricing.json` — ai-track compatible pricing config
- [ ] 5.7 `Dockerfile` + `docker-compose.yml` — API + worker + SQLite
- [ ] 5.8 README with architecture diagram, setup, cost savings number

### Phase 6 — Polish for Portfolio (Days 13–14)

- [ ] 6.1 Load test: 500-1000 diverse prompts → capture final cost savings
- [ ] 6.2 Screenshot dashboard for portfolio
- [ ] 6.3 Case study writeup: "Reduced LLM API costs by X% while maintaining Y% quality parity"
- [ ] 6.4 CI setup (ruff, pytest, mypy)

## Directory Structure

```
src/costautopilot/
├── __init__.py
├── config.py               # Central constants, paths
├── cli.py                  # Typer CLI
├── core/
│   ├── __init__.py
│   ├── registry.py         # ModelRegistry
│   ├── provider.py         # Unified LLM calls
│   └── response.py         # LLMResponse model
├── classifier/
│   ├── __init__.py
│   ├── features.py         # Feature extraction
│   ├── model.py            # sklearn wrapper
│   └── dataset.py          # Labeled data builder
├── quality/
│   ├── __init__.py
│   ├── verifier.py         # Async quality check
│   ├── escalator.py        # Auto-escalation
│   └── feedback.py         # Retrain feedback loop
├── api/
│   ├── __init__.py
│   ├── server.py           # FastAPI app
│   ├── schemas.py          # Pydantic schemas
│   └── config.py           # API settings
├── db/
│   ├── __init__.py
│   ├── models.py           # SQLAlchemy models
│   └── repository.py       # Data access layer
├── dashboard/
│   ├── __init__.py
│   └── app.py              # Streamlit UI
└── worker/
    ├── __init__.py
    └── tasks.py            # Background tasks
```
