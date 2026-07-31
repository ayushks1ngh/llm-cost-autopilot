import asyncio
import logging
import time
from pathlib import Path

from costautopilot.classifier.model import ComplexityClassifier
from costautopilot.core.registry import ModelRegistry
from costautopilot.core.router import RoutingMap
from costautopilot.db.repository import RequestRepository
from costautopilot.quality.escalator import Escalator
from costautopilot.quality.feedback import FeedbackLoop
from costautopilot.quality.verifier import QualityVerifier

logger = logging.getLogger(__name__)

POLL_INTERVAL = 10
RETRAIN_INTERVAL = 3600 * 24 * 7


class BackgroundWorker:
    def __init__(self) -> None:
        self._registry = ModelRegistry()
        self._routing_map = RoutingMap()
        self._classifier = ComplexityClassifier()
        classifier_path = Path("data/classifier.pkl")
        if classifier_path.exists():
            self._classifier.load(classifier_path)
        self._repo = RequestRepository()
        self._verifier = QualityVerifier(self._registry)
        self._escalator = Escalator(self._registry, self._routing_map.quality_threshold)
        self._feedback = FeedbackLoop(self._classifier, self._verifier)
        self._last_retrain = 0.0

    async def run_forever(self) -> None:
        logger.info("Background worker started")
        while True:
            try:
                now = time.time()
                if now - self._last_retrain > RETRAIN_INTERVAL:
                    self._retrain_if_needed()
                    self._last_retrain = now
            except Exception:
                logger.exception("Error in worker loop")
            await asyncio.sleep(POLL_INTERVAL)

    def _retrain_if_needed(self) -> None:
        result = self._feedback.retrain()
        if result:
            logger.info("Weekly retrain complete — accuracy: %.3f", result.get("accuracy", 0))


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    worker = BackgroundWorker()
    await worker.run_forever()


if __name__ == "__main__":
    asyncio.run(main())
