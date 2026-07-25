import json
import logging
from pathlib import Path

from costautopilot.classifier.features import extract_features
from costautopilot.classifier.model import ComplexityClassifier
from costautopilot.core.response import LLMResponse
from costautopilot.quality.verifier import QualityVerifier

logger = logging.getLogger(__name__)

FAILURE_LOG_PATH = Path("data/routing_failures.jsonl")


class FeedbackLoop:
    def __init__(
        self,
        classifier: ComplexityClassifier,
        verifier: QualityVerifier,
    ) -> None:
        self._classifier = classifier
        self._verifier = verifier

    async def record_failure(
        self,
        prompt: str,
        original_response: LLMResponse,
        quality_score: float,
        predicted_tier: int,
        correct_tier: int | None = None,
    ) -> None:
        features = extract_features(prompt)
        record = {
            "prompt": prompt,
            "features": features,
            "predicted_tier": predicted_tier,
            "correct_tier": correct_tier,
            "quality_score": quality_score,
            "model_used": original_response.model_id,
            "cost": original_response.cost,
        }
        FAILURE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(FAILURE_LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info("Recorded routing failure for tier=%d prediction", predicted_tier)

    def retrain(self) -> dict[str, float] | None:
        if not FAILURE_LOG_PATH.exists():
            logger.info("No failure data to retrain on")
            return None

        prompts: list[str] = []
        labels: list[int] = []
        with open(FAILURE_LOG_PATH) as f:
            for line in f:
                record = json.loads(line)
                if record.get("correct_tier") is not None:
                    prompts.append(record["prompt"])
                    labels.append(record["correct_tier"])

        if len(prompts) < 10:
            logger.info("Not enough failure data to retrain (%d examples)", len(prompts))
            return None

        logger.info("Retraining classifier on %d failure examples", len(prompts))
        metrics = self._classifier.train(prompts, labels)
        self._classifier.save()
        return metrics
