import logging

import yaml

from costautopilot.classifier.model import ComplexityClassifier
from costautopilot.core.registry import ModelConfig, ModelRegistry

logger = logging.getLogger(__name__)


class RoutingMap:
    def __init__(self, config_path: str = "configs/routing_config.yaml") -> None:
        with open(config_path) as f:
            data = yaml.safe_load(f)
        self._tiers: dict[int, dict] = {}
        for key, val in data["routing"].items():
            tier_num = int(key.split("_")[1])
            self._tiers[tier_num] = val
        self._judge = data.get("verification", {})
        self._quality_threshold = self._judge.get("quality_threshold", 0.8)

    def get_route(self, tier: int) -> dict:
        return self._tiers.get(tier, self._tiers[2])

    def get_judge_config(self) -> dict:
        return self._judge.get("judge_model", {})

    @property
    def quality_threshold(self) -> float:
        return self._quality_threshold


class AutopilotRouter:
    def __init__(
        self,
        classifier: ComplexityClassifier,
        registry: ModelRegistry,
        routing_map: RoutingMap,
    ) -> None:
        self._classifier = classifier
        self._registry = registry
        self._routing_map = routing_map

    def classify(self, prompt: str) -> int:
        return self._classifier.predict(prompt)

    def select_model(self, tier: int, prefer_local: bool = False) -> ModelConfig | None:
        route = self._routing_map.get_route(tier)
        if prefer_local and "local" in route:
            local = route["local"]
            model = self._registry.get(local["provider"], local["model_id"])
            if model:
                return model
        primary = route["primary"]
        model = self._registry.get(primary["provider"], primary["model_id"])
        if model:
            return model
        fallback = route.get("fallback", route["primary"])
        return self._registry.get(fallback["provider"], fallback["model_id"])

    def get_routing_metadata(self, prompt: str, tier: int, model: ModelConfig) -> dict:
        return {
            "complexity_tier": tier,
            "routed_model": model.model_id,
            "routed_provider": model.provider,
            "model_quality_tier": model.quality_tier.value,
            "model_cost_per_1k_input": model.input_price_per_1k,
            "model_cost_per_1k_output": model.output_price_per_1k,
        }
