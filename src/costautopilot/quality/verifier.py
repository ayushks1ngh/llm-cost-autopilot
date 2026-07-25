import logging
import time

from costautopilot.core.provider import send_request
from costautopilot.core.registry import ModelConfig, ModelRegistry, QualityTier
from costautopilot.core.response import LLMResponse

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are evaluating the quality of an LLM response against a reference response.

Task: {task_description}

Original Response: {original_response}

Reference Response: {reference_response}

Score the original response on a scale of 1-5 where:
1 = Completely incorrect / missing the point
2 = Mostly incorrect with some relevant elements
3 = Adequate — gets the gist but misses details
4 = Good — accurate with minor omissions
5 = Excellent — matches or exceeds reference quality

Return only a single integer score (1-5)."""


class QualityVerifier:
    def __init__(self, registry: ModelRegistry, judge_model: ModelConfig | None = None) -> None:
        self._registry = registry
        self._judge_model = judge_model

    async def verify(
        self,
        original_prompt: str,
        original_response: LLMResponse,
        task_type: str = "general",
    ) -> dict:
        judge = self._judge_model
        if judge is None:
            high_models = self._registry.by_quality(QualityTier.HIGH)
            judge = high_models[0] if high_models else self._registry.list()[0]

        start = time.perf_counter()
        reference = await send_request(original_prompt, judge)
        judge_latency = (time.perf_counter() - start) * 1000

        score = await self._llm_as_judge(
            task_type, original_response.output_text, reference.output_text
        )

        return {
            "quality_score": score,
            "reference_model": judge.model_id,
            "reference_cost": reference.cost,
            "reference_latency_ms": round(judge_latency, 2),
            "reference_output": reference.output_text,
            "agreement": score >= 0.8,
        }

    async def _llm_as_judge(
        self, task_type: str, original: str, reference: str
    ) -> float:
        high_models = self._registry.by_quality(QualityTier.HIGH)
        judge = high_models[0] if high_models else self._registry.list()[0]
        prompt = JUDGE_PROMPT.format(
            task_description=task_type,
            original_response=original,
            reference_response=reference,
        )
        result = await send_request(prompt, judge)
        try:
            score = int(result.output_text.strip())
            return max(1.0, min(5.0, float(score))) / 5.0
        except (ValueError, TypeError):
            logger.warning("LLM judge returned non-numeric score: %s", result.output_text)
            return 0.5
