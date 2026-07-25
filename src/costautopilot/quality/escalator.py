import logging

from costautopilot.core.provider import send_request
from costautopilot.core.registry import ModelConfig, ModelRegistry
from costautopilot.core.response import LLMResponse

logger = logging.getLogger(__name__)


class Escalator:
    def __init__(self, registry: ModelRegistry, quality_threshold: float = 0.8) -> None:
        self._registry = registry
        self._quality_threshold = quality_threshold

    async def maybe_escalate(
        self,
        prompt: str,
        original_response: LLMResponse,
        quality_score: float,
        routed_model: ModelConfig,
    ) -> dict:
        """Escalate if quality is below threshold. Returns escalation details."""
        if quality_score >= self._quality_threshold:
            return {"escalated": False}

        high_models = self._registry.by_quality("high")
        if not high_models:
            logger.warning("No high-quality model available for escalation")
            return {"escalated": False}

        target = high_models[0]
        if target.provider == routed_model.provider and target.model_id == routed_model.model_id:
            return {"escalated": False}

        logger.info(
            "Escalating request — quality=%.2f below threshold=%.2f. %s/%s → %s/%s",
            quality_score,
            self._quality_threshold,
            routed_model.provider,
            routed_model.model_id,
            target.provider,
            target.model_id,
        )

        escalated = await send_request(prompt, target)
        cost_delta = round(escalated.cost - original_response.cost, 6)

        return {
            "escalated": True,
            "original_model": f"{routed_model.provider}/{routed_model.model_id}",
            "escalated_model": f"{target.provider}/{target.model_id}",
            "escalated_response": escalated,
            "cost_delta": cost_delta,
            "quality_gap": round(self._quality_threshold - quality_score, 3),
        }
