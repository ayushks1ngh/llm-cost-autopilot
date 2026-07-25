# LLM Cost Autopilot

An intelligent routing layer that sits in front of multiple LLM providers, analyzes each request's complexity, routes it to the cheapest capable model, and continuously validates correctness.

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

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Generate training data and train classifier
python -m costautopilot.cli dataset -n 200
python -m costautopilot.cli train

# Start API
uvicorn costautopilot.api.server:app --reload --port 8000

# Start dashboard (separate terminal)
streamlit run src/costautopilot/dashboard/app.py

# Or use Docker
docker compose up --build
```

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/v1/completions` | POST | Send prompt, autopilot chooses model |
| `/v1/models` | GET | List available models and costs |
| `/v1/stats` | GET | Cost savings and routing statistics |
| `/v1/routing-config` | PUT | Update tier→model mappings |
| `/v1/health` | GET | Health check |

## CLI

```bash
costautopilot train          # Train the complexity classifier
costautopilot route <prompt> # See routing decision for a prompt
costautopilot send <prompt>  # Send prompt to specific model
costautopilot stats          # Show cost and routing stats
costautopilot dataset        # Generate labeled prompts
costautopilot evaluate       # Evaluate classifier accuracy
```

## Routing Strategy

| Complexity | Tier | Model | Cost/1K tokens |
|---|---|---|---|
| Simple (extraction, Q&A) | 1 | Claude Haiku | $0.0008 + $0.004 |
| Moderate (summarization, analysis) | 2 | GPT-4o-mini | $0.00015 + $0.0006 |
| Complex (reasoning, creative) | 3 | GPT-4o | $0.0025 + $0.01 |

## License

MIT
