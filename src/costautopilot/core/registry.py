from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import ClassVar

logger = logging.getLogger(__name__)


class QualityTier(str, Enum):  # noqa: UP042
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model_id: str
    input_price_per_1k: float
    output_price_per_1k: float
    cache_write_price_per_1k: float = 0.0
    cache_read_price_per_1k: float = 0.0
    avg_latency_ms: float = 0.0
    quality_tier: QualityTier = QualityTier.MEDIUM


_DEFAULT_PRICING: list[dict] = [
    {
        "provider": "openai",
        "model_id": "gpt-4o",
        "input_price_per_1k": 0.0025,
        "output_price_per_1k": 0.01,
        "avg_latency_ms": 1200,
        "quality_tier": "high",
    },
    {
        "provider": "openai",
        "model_id": "gpt-4o-mini",
        "input_price_per_1k": 0.00015,
        "output_price_per_1k": 0.0006,
        "avg_latency_ms": 800,
        "quality_tier": "medium",
    },
    {
        "provider": "anthropic",
        "model_id": "claude-sonnet-4-20250514",
        "input_price_per_1k": 0.003,
        "output_price_per_1k": 0.015,
        "cache_write_price_per_1k": 0.00375,
        "cache_read_price_per_1k": 0.0003,
        "avg_latency_ms": 1500,
        "quality_tier": "high",
    },
    {
        "provider": "anthropic",
        "model_id": "claude-haiku-3-5-20241022",
        "input_price_per_1k": 0.0008,
        "output_price_per_1k": 0.004,
        "cache_write_price_per_1k": 0.001,
        "cache_read_price_per_1k": 0.00008,
        "avg_latency_ms": 600,
        "quality_tier": "low",
    },
    {
        "provider": "ollama",
        "model_id": "llama3.2:3b",
        "input_price_per_1k": 0.0,
        "output_price_per_1k": 0.0,
        "avg_latency_ms": 2000,
        "quality_tier": "low",
    },
]


def _parse_config(d: dict) -> ModelConfig:
    q = d.get("quality_tier", "medium")
    if isinstance(q, str):
        q = QualityTier(q)
    return ModelConfig(
        provider=d["provider"],
        model_id=d["model_id"],
        input_price_per_1k=d.get("input_price_per_1k", 0),
        output_price_per_1k=d.get("output_price_per_1k", 0),
        cache_write_price_per_1k=d.get("cache_write_price_per_1k", 0),
        cache_read_price_per_1k=d.get("cache_read_price_per_1k", 0),
        avg_latency_ms=d.get("avg_latency_ms", 0),
        quality_tier=q,
    )


class ModelRegistry:
    _global_instance: ClassVar[ModelRegistry | None] = None

    def __init__(self, pricing_path: str | None = None) -> None:
        self._models: dict[str, ModelConfig] = {}
        self._pricing_path = pricing_path
        if pricing_path:
            self.reload(pricing_path)
        else:
            for d in _DEFAULT_PRICING:
                m = _parse_config(d)
                self._models[f"{m.provider}/{m.model_id}"] = m

    def reload(self, pricing_path: str | None = None) -> None:
        path = pricing_path or self._pricing_path
        if not path:
            logger.warning("No pricing path set, using defaults")
            return
        p = Path(path)
        if not p.exists():
            logger.warning("Pricing file not found: %s, using defaults", path)
            return
        with open(p) as f:
            data = json.load(f)
        raw_models: list[dict] = data.get("models", data if isinstance(data, list) else [])
        self._models.clear()
        for d in raw_models:
            m = _parse_config(d)
            self._models[f"{m.provider}/{m.model_id}"] = m
        logger.info("Loaded %d models from %s", len(self._models), path)

    def get(self, provider: str, model_id: str) -> ModelConfig | None:
        return self._models.get(f"{provider}/{model_id}")

    def list(self) -> list[ModelConfig]:
        return list(self._models.values())

    def by_quality(self, tier: QualityTier) -> list[ModelConfig]:
        return [m for m in self._models.values() if m.quality_tier == tier]

    def cheapest(self) -> ModelConfig | None:
        def cost_key(m: ModelConfig) -> float:
            return m.input_price_per_1k + m.output_price_per_1k

        return min(self._models.values(), key=cost_key) if self._models else None

    def add(self, model: ModelConfig) -> None:
        self._models[f"{model.provider}/{model.model_id}"] = model

    def remove(self, provider: str, model_id: str) -> None:
        self._models.pop(f"{provider}/{model_id}", None)
