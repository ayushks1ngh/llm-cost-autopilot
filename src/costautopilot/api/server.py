import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import lru_cache

import yaml
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from costautopilot.api.config import settings
from costautopilot.api.metrics import metrics
from costautopilot.api.middleware import APIKeyMiddleware, BudgetMiddleware, RateLimitMiddleware
from costautopilot.api.schemas import (
    CompletionRequest,
    CompletionResponse,
    ErrorResponse,
    ModelInfo,
    ModelsResponse,
    RoutingInfo,
    StatsResponse,
    UpdateRoutingRequest,
)
from costautopilot.classifier.model import ComplexityClassifier
from costautopilot.core.provider import send_request
from costautopilot.core.registry import ModelConfig, ModelRegistry
from costautopilot.core.response import LLMResponse
from costautopilot.core.router import AutopilotRouter, RoutingMap
from costautopilot.db.models import RequestLog
from costautopilot.db.repository import RequestRepository
from costautopilot.quality.escalator import Escalator
from costautopilot.quality.verifier import QualityVerifier

logger = logging.getLogger(__name__)

_request_logger = logging.getLogger("costautopilot.request")


class StructuredFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        if settings.log_json:
            return json.dumps(
                {
                    "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
                    "level": record.levelname,
                    "name": record.name,
                    "msg": record.getMessage(),
                    "module": record.module,
                    "line": record.lineno,
                }
            )
        return super().format(record)


def _setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(StructuredFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(settings.log_level)


def _validate_env() -> None:
    if settings.demo_mode:
        logger.info("Running in DEMO MODE — mock provider responses, no API keys required")
        return
    if not os.environ.get("OPENAI_API_KEY") and not settings.openai_api_key:
        logger.warning("OPENAI_API_KEY not set — OpenAI models will fail at runtime")
    if not os.environ.get("ANTHROPIC_API_KEY") and not settings.anthropic_api_key:
        logger.warning("ANTHROPIC_API_KEY not set — Anthropic models will fail at runtime")
    if settings.openai_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)
    if settings.anthropic_api_key:
        os.environ.setdefault("ANTHROPIC_API_KEY", settings.anthropic_api_key)


_request_id_ctx: dict[str, str] = {}


def _request_id() -> str:
    return _request_id_ctx.get("id", "unknown")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _setup_logging()
    _validate_env()
    logger.info(
        "LLM Cost Autopilot starting — log_level=%s log_json=%s demo_mode=%s api_key_required=%s",
        settings.log_level,
        settings.log_json,
        settings.demo_mode,
        bool(settings.api_key),
    )
    yield
    logger.info("LLM Cost Autopilot shutting down")


app = FastAPI(
    title="LLM Cost Autopilot",
    description="Intelligent LLM routing layer — routes requests to the cheapest capable model with quality verification",
    version="0.1.0",
    lifespan=lifespan,
)

# ---------- Middleware Stack ----------
# Order matters: outermost middleware runs first

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-Id", "X-Request-Cost"],
)

# API Key auth
app.add_middleware(APIKeyMiddleware)

# Rate limiting
app.add_middleware(RateLimitMiddleware, rate_limit=settings.rate_limit)

# Cost budget
app.add_middleware(BudgetMiddleware)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    rid = request.headers.get("X-Request-Id", uuid.uuid4().hex[:12])
    _request_id_ctx["id"] = rid
    start = datetime.now(UTC)
    response = await call_next(request)
    elapsed = (datetime.now(UTC) - start).total_seconds() * 1000
    response.headers["X-Request-Id"] = rid
    _request_logger.info(
        "request_id=%s method=%s path=%s status=%d elapsed_ms=%.0f",
        rid,
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
    )
    return response


# ---------- Dependencies ----------


@lru_cache
def _get_registry() -> ModelRegistry:
    return ModelRegistry(settings.pricing_config)


@lru_cache
def _get_routing_map() -> RoutingMap:
    return RoutingMap(settings.routing_config)


@lru_cache
def _get_classifier() -> ComplexityClassifier:
    c = ComplexityClassifier()
    if settings.classifier_path and os.path.exists(settings.classifier_path):
        c.load(settings.classifier_path)
    return c


@lru_cache
def _get_repository() -> RequestRepository:
    return RequestRepository(str(settings.db_path))


def _get_router() -> AutopilotRouter:
    return AutopilotRouter(_get_classifier(), _get_registry(), _get_routing_map())


def _get_verifier() -> QualityVerifier:
    return QualityVerifier(_get_registry())


def _get_escalator() -> Escalator:
    return Escalator(_get_registry(), _get_routing_map().quality_threshold)


async def _run_verification(
    prompt: str,
    response: LLMResponse,
    model: ModelConfig,
    tier: int,
    repo: RequestRepository,
    log_entry_id: int,
) -> None:
    try:
        verifier = _get_verifier()
        escalator = _get_escalator()
        quality_result = await verifier.verify(prompt, response)
        escalation = await escalator.maybe_escalate(
            prompt, response, quality_result["quality_score"], model
        )
        if log_entry_id:
            from sqlalchemy import create_engine, update
            from sqlalchemy.orm import sessionmaker

            from costautopilot.db.models import RequestLog as RL

            engine = create_engine(f"sqlite:///{settings.db_path}")
            session_factory = sessionmaker(bind=engine)
            with session_factory() as session:
                stmt = (
                    update(RL)
                    .where(RL.id == log_entry_id)
                    .values(
                        quality_score=quality_result["quality_score"],
                        escalated=1 if escalation["escalated"] else 0,
                        escalation_model=escalation.get("escalated_model"),
                        escalation_cost_delta=escalation.get("cost_delta"),
                    )
                )
                session.execute(stmt)
                session.commit()
        if escalation["escalated"]:
            metrics.record_escalation()
            logger.info(
                "request_id=%s escalation triggered: %s → %s cost_delta=%s quality_gap=%s",
                _request_id(),
                escalation["original_model"],
                escalation["escalated_model"],
                escalation.get("cost_delta"),
                escalation.get("quality_gap"),
            )
    except Exception:
        metrics.record_error("verification_failure")
        logger.exception("request_id=%s background verification failed", _request_id())


# ---------- Endpoints ----------


@app.post("/v1/completions", response_model=CompletionResponse)
async def create_completion(
    req: CompletionRequest, request: Request, background_tasks: BackgroundTasks
) -> CompletionResponse:
    prompt = req.get_prompt()
    if not prompt:
        raise HTTPException(400, "No prompt or messages provided")

    router = _get_router()
    classifier = _get_classifier()

    if not classifier.is_trained:
        from costautopilot.classifier.dataset import load_or_build_dataset

        prompts_list, labels = load_or_build_dataset()
        if prompts_list:
            classifier.train(prompts_list, labels)
            classifier.save(settings.classifier_path)
            tier = router.classify(prompt)
        else:
            tier = 2
    else:
        tier = router.classify(prompt)

    # Record classifier confidence for drift detection
    try:
        proba = classifier.predict_proba(prompt)
        if proba:
            confidence = max(proba)  # Highest class probability = confidence
            metrics.record_classifier_confidence(confidence)
    except Exception:
        pass

    # Check if budget middleware forced local routing
    force_local = getattr(request.state, "force_local", False)
    prefer_local = settings.prefer_local or req.prefer_local or force_local

    model = router.select_model(tier, prefer_local=prefer_local)
    if not model:
        logger.error("request_id=%s no model available for tier=%d", _request_id(), tier)
        raise HTTPException(503, "No suitable model available for the request complexity tier")

    # Use mock provider in demo mode
    if settings.demo_mode:
        from costautopilot.core.mock_provider import mock_send_request

        response: LLMResponse = await mock_send_request(prompt, model)
    else:
        try:
            response = await send_request(prompt, model)
        except OSError as e:
            metrics.record_error("provider_auth")
            raise HTTPException(502, str(e)) from e
        except Exception as e:
            metrics.record_error("provider_failure")
            logger.exception(
                "request_id=%s provider call failed for %s/%s",
                _request_id(),
                model.provider,
                model.model_id,
            )
            raise HTTPException(502, f"Provider {model.provider} call failed: {e}") from e

    # Record metrics
    metrics.record_request(
        model=model.model_id,
        provider=model.provider,
        tier=tier,
        latency_ms=response.latency_ms,
        cost=response.cost,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
    )

    repo = _get_repository()
    log_entry = RequestLog(
        timestamp=datetime.now(UTC),
        prompt_hash=RequestRepository.hash_prompt(prompt),
        prompt_preview=prompt[:200],
        complexity_tier=tier,
        routed_provider=model.provider,
        routed_model=model.model_id,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        total_tokens=response.total_tokens,
        cost=response.cost,
        latency_ms=response.latency_ms,
    )
    log_entry_id = repo.log_request(log_entry)

    if settings.verify_async and not settings.demo_mode:
        background_tasks.add_task(
            _run_verification, prompt, response, model, tier, repo, log_entry_id
        )
        quality_score = None
        escalated = False
    elif not settings.demo_mode:
        try:
            verifier = _get_verifier()
            escalator = _get_escalator()
            quality_result = await verifier.verify(prompt, response)
            escalation = await escalator.maybe_escalate(
                prompt, response, quality_result["quality_score"], model
            )
            quality_score = quality_result["quality_score"]
            escalated = escalation["escalated"]
            if escalation["escalated"]:
                log_entry.quality_score = quality_score
                log_entry.escalated = 1
                log_entry.escalation_model = escalation.get("escalated_model")
                log_entry.escalation_cost_delta = escalation.get("cost_delta")
                from sqlalchemy import create_engine, update
                from sqlalchemy.orm import sessionmaker

                from costautopilot.db.models import RequestLog as RL

                engine = create_engine(f"sqlite:///{settings.db_path}")
                session_factory = sessionmaker(bind=engine)
                with session_factory() as session:
                    stmt = (
                        update(RL)
                        .where(RL.id == log_entry_id)
                        .values(
                            quality_score=quality_score,
                            escalated=1,
                            escalation_model=escalation.get("escalated_model"),
                            escalation_cost_delta=escalation.get("cost_delta"),
                        )
                    )
                    session.execute(stmt)
                    session.commit()
        except Exception:
            logger.exception("request_id=%s verification failed", _request_id())
            quality_score = None
            escalated = False
    else:
        # Demo mode: simulate quality score
        import random

        quality_score = round(random.uniform(0.75, 1.0), 3)
        escalated = False

    return CompletionResponse(
        output_text=response.output_text,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        total_tokens=response.total_tokens,
        latency_ms=response.latency_ms,
        cost=response.cost,
        routing=RoutingInfo(
            complexity_tier=tier,
            routed_model=model.model_id,
            routed_provider=model.provider,
            model_quality_tier=model.quality_tier.value,
            model_cost_per_1k_input=model.input_price_per_1k,
            model_cost_per_1k_output=model.output_price_per_1k,
        ),
        quality_score=quality_score,
        escalated=escalated,
    )


@app.get("/v1/models", response_model=ModelsResponse)
async def list_models() -> ModelsResponse:
    registry = _get_registry()
    return ModelsResponse(
        models=[
            ModelInfo(
                provider=m.provider,
                model_id=m.model_id,
                input_price_per_1k=m.input_price_per_1k,
                output_price_per_1k=m.output_price_per_1k,
                quality_tier=m.quality_tier.value,
            )
            for m in registry.list()
        ]
    )


@app.post("/v1/models/reload")
async def reload_models() -> dict:
    registry = _get_registry()
    registry.reload(settings.pricing_config)
    _get_registry.cache_clear()
    return {"status": "ok", "model_count": len(registry.list())}


@app.get("/v1/stats", response_model=StatsResponse)
async def get_stats(days: int = 7) -> StatsResponse:
    repo = _get_repository()
    summary = repo.cost_summary(days)
    total_cost = summary["total_cost"]

    total_tokens = summary["total_tokens"]
    gpt4o = _get_registry().get("openai", "gpt-4o")
    estimated_gpt4o_cost = 0.0
    if gpt4o and total_cost > 0:
        avg_input_ratio = 0.6
        avg_output_ratio = 0.4
        estimated_gpt4o_cost = (
            total_tokens * avg_input_ratio / 1000
        ) * gpt4o.input_price_per_1k + (
            total_tokens * avg_output_ratio / 1000
        ) * gpt4o.output_price_per_1k

    savings = max(0, estimated_gpt4o_cost - total_cost)
    reduction_pct = round(
        (savings / estimated_gpt4o_cost * 100) if estimated_gpt4o_cost > 0 else 0, 1
    )

    return StatsResponse(
        **summary,
        saved_vs_gpt4o=round(savings, 6),
        cost_reduction_pct=reduction_pct,
    )


@app.get("/v1/metrics")
async def get_metrics(format: str = "json"):
    """Prometheus-compatible metrics endpoint.

    Query params:
        format: "json" (default) or "prometheus"
    """
    if format == "prometheus":
        return PlainTextResponse(
            content=metrics.export_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )
    return metrics.export_json()


@app.put("/v1/routing-config")
async def update_routing(req: UpdateRoutingRequest) -> dict:
    path = settings.routing_config
    if not os.path.exists(path):
        raise HTTPException(500, f"Routing config not found: {path}")
    with open(path) as f:
        config = yaml.safe_load(f)

    tier_key = f"tier_{req.tier}"
    if tier_key not in config["routing"]:
        raise HTTPException(
            400,
            f"Tier {req.tier} not found in routing config (available: {list(config['routing'].keys())})",
        )

    config["routing"][tier_key]["primary"] = {
        "provider": req.provider,
        "model_id": req.model_id,
    }

    with open(path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    _get_routing_map.cache_clear()

    return {"status": "ok", "tier": req.tier, "provider": req.provider, "model": req.model_id}


@app.get("/v1/health")
async def health() -> dict:
    """Health check endpoint — always accessible (no auth required)."""
    return {
        "status": "ok",
        "version": "0.1.0",
        "demo_mode": settings.demo_mode,
        "classifier_loaded": _get_classifier().is_trained if settings.classifier_path else False,
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    metrics.record_error("unhandled_exception")
    logger.exception("request_id=%s unhandled exception: %s", _request_id(), exc)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(error="internal_error", detail=str(exc)).model_dump(),
    )
