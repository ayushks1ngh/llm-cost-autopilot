from costautopilot.api.schemas import (
    CompletionRequest,
    ModelInfo,
    RoutingInfo,
    StatsResponse,
)


def test_completion_request_get_prompt() -> None:
    req = CompletionRequest(prompt="Hello world")
    assert req.get_prompt() == "Hello world"


def test_completion_request_get_prompt_from_messages() -> None:
    from costautopilot.api.schemas import ChatMessage

    req = CompletionRequest(
        messages=[
            ChatMessage(role="user", content="Hello"),
            ChatMessage(role="assistant", content="Hi there"),
        ]
    )
    assert "Hello" in req.get_prompt()
    assert req.prompt is None


def test_completion_request_empty() -> None:
    req = CompletionRequest()
    assert req.get_prompt() == ""


def test_routing_info() -> None:
    info = RoutingInfo(
        complexity_tier=2,
        routed_model="gpt-4o-mini",
        routed_provider="openai",
        model_quality_tier="medium",
        model_cost_per_1k_input=0.00015,
        model_cost_per_1k_output=0.0006,
    )
    assert info.complexity_tier == 2
    assert info.routed_model == "gpt-4o-mini"


def test_model_info() -> None:
    info = ModelInfo(
        provider="openai",
        model_id="gpt-4o",
        input_price_per_1k=0.01,
        output_price_per_1k=0.03,
        quality_tier="high",
    )
    assert info.quality_tier == "high"


def test_stats_response() -> None:
    stats = StatsResponse(
        total_cost=1.234,
        total_requests=100,
        avg_latency_ms=500.0,
        avg_quality=0.85,
        total_escalations=5,
        total_tokens=50000,
        saved_vs_gpt4o=3.456,
        cost_reduction_pct=60.0,
    )
    assert stats.cost_reduction_pct == 60.0
    assert stats.saved_vs_gpt4o == 3.456
