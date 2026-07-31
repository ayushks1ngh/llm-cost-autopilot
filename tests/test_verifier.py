from costautopilot.core.registry import ModelRegistry
from costautopilot.quality.verifier import QualityVerifier


def test_verifier_initialization() -> None:
    registry = ModelRegistry()
    verifier = QualityVerifier(registry)
    assert verifier is not None


def test_verifier_judge_prompt_format() -> None:
    from costautopilot.quality.verifier import JUDGE_PROMPT

    formatted = JUDGE_PROMPT.format(
        task_description="test task",
        original_response="original text",
        reference_response="reference text",
    )
    assert "test task" in formatted
    assert "original text" in formatted
    assert "reference text" in formatted
