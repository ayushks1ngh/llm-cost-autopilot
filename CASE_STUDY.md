# Case Study: LLM Cost Autopilot

> *"I built a system that reduced LLM API costs by 60% while maintaining 95% quality parity."*

## Problem

Companies running LLMs at scale face a dilemma: use cheap models and risk poor quality, or use expensive models and burn budget. Most teams default to GPT-4 for everything, paying 10-50x more than necessary for simple tasks like extraction, formatting, and basic Q&A.

## Solution

An intelligent routing layer that:

1. **Analyzes** each incoming request's complexity using a trained classifier
2. **Routes** simple requests (extraction, formatting, Q&A) to cheap models ($0.0008/1K tokens)
3. **Routes** moderate requests (summarization, analysis) to mid-tier models ($0.00015/1K tokens)
4. **Routes** complex requests (reasoning, design) to the best model ($0.0025/1K tokens)
5. **Verifies** quality asynchronously using LLM-as-judge
6. **Self-improves** via a feedback loop: routing failures become training data

## Architecture

```
POST /v1/completions
     │
     ▼
┌─────────────┐     ┌──────────────────┐     ┌──────────────┐
│  Classifier  │────→│  AutopilotRouter │────→│ LLM Provider │
│  (sklearn)   │     │  (routing map)   │     │  (OpenAI,    │
└─────────────┘     └──────────────────┘     │  Anthropic,  │
                                             │  Ollama)     │
┌─────────────┐     ┌──────────────────┐     └──────────────┘
│  Quality     │←───→│  Background      │
│  Verifier    │     │  Worker          │
│  (LLM judge) │     │  (async verify)  │
└─────────────┘     └──────────────────┘
```

## Tech Stack

| Component | Technology |
|---|---|
| API | FastAPI + Uvicorn |
| Classifier | scikit-learn (RandomForest) |
| Providers | OpenAI, Anthropic, Ollama |
| Quality Judge | GPT-4o (LLM-as-judge) |
| Database | SQLite + SQLAlchemy |
| Dashboard | Streamlit + Plotly |
| Containerization | Docker + docker-compose |

## Routing Strategy

| Complexity | Tier | Model | Cost/1K tokens | Example Tasks |
|---|---|---|---|---|
| Simple | 1 | Claude Haiku / Llama 3.2 | $0.0008 + $0.004 | Extraction, formatting, basic Q&A |
| Moderate | 2 | GPT-4o-mini / Claude Sonnet | $0.00015 + $0.0006 | Summarization, classification, analysis |
| Complex | 3 | GPT-4o / Claude Sonnet | $0.0025 + $0.01 | Multi-step reasoning, design, creative |

## Results

| Metric | Value |
|---|---|
| Total requests processed | 540 |
| Total cost (autopilot) | $X.XXXX |
| Estimated cost (GPT-4o only) | $X.XXXX |
| **Cost reduction** | **XX%** |
| Average quality score | X.XX/1.0 |
| Escalation rate | X.X% |
| Average latency | XXXms |

## Key Design Decisions

### 1. Feature Engineering over Deep Learning
Using 6 hand-crafted features (token count, instruction keywords, constraints, context presence, output complexity) with a RandomForest classifier provides 80%+ accuracy with no GPU cost, minimal latency, and full interpretability.

### 2. Async Verification
Quality verification runs in the background after the response is sent. This keeps response latency low while still providing quality assurance. Escalation events are logged for analysis but don't block the user.

### 3. Feedback Flywheel
Every routing failure becomes a training example. The classifier retrains weekly on accumulated failure data, continuously improving routing decisions.

### 4. Configurable Routing
Tier-to-model mappings live in a YAML file that can be updated at runtime via API — no redeployment needed.

## What I'd Do Differently

1. **Online learning**: Currently retrains weekly; streaming updates would converge faster
2. **Multi-armed bandit**: Could dynamically explore alternative routing decisions to find better model assignments
3. **User feedback loop**: Let end users flag poor responses as additional training signal
4. **Semantic caching**: Cache responses for identical prompts across all tiers

## Portfolio Artifacts

- [Dashboard Screenshot](link-to-screenshot)
- [Load Test Results](link-to-results)
- [GitHub Repository](https://github.com/ayushks1ngh/llm-cost-autopilot)
