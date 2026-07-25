from costautopilot.core.response import LLMResponse


def test_response_total_tokens() -> None:
    response = LLMResponse(
        output_text="Hello world",
        input_tokens=10,
        output_tokens=20,
        latency_ms=100.0,
        cost=0.001,
        model_id="gpt-4o-mini",
        provider="openai",
    )
    assert response.total_tokens == 30


def test_response_zero_tokens() -> None:
    response = LLMResponse(
        output_text="",
        input_tokens=0,
        output_tokens=0,
        latency_ms=0.0,
        cost=0.0,
        model_id="test",
        provider="test",
    )
    assert response.total_tokens == 0
