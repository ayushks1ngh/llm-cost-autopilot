"""Tests for the mock provider (demo mode)."""

import asyncio

import pytest

from costautopilot.core.mock_provider import mock_send_request
from costautopilot.core.registry import ModelConfig, QualityTier


@pytest.fixture
def simple_model():
    return ModelConfig(
        provider="anthropic",
        model_id="claude-haiku-3-5-20241022",
        input_price_per_1k=0.0008,
        output_price_per_1k=0.004,
        quality_tier=QualityTier.LOW,
    )


@pytest.fixture
def complex_model():
    return ModelConfig(
        provider="openai",
        model_id="gpt-4o",
        input_price_per_1k=0.0025,
        output_price_per_1k=0.01,
        quality_tier=QualityTier.HIGH,
    )


class TestMockProvider:
    def test_returns_response(self, simple_model):
        response = asyncio.run(mock_send_request("What is 2+2?", simple_model))
        assert response.output_text
        assert response.input_tokens > 0
        assert response.output_tokens > 0
        assert response.latency_ms > 0
        assert response.cost >= 0
        assert response.model_id == "claude-haiku-3-5-20241022"
        assert response.provider == "anthropic"

    def test_deterministic_for_same_prompt(self, simple_model):
        r1 = asyncio.run(mock_send_request("What is 2+2?", simple_model))
        r2 = asyncio.run(mock_send_request("What is 2+2?", simple_model))
        assert r1.output_text == r2.output_text  # Same response for same prompt

    def test_different_prompts_may_differ(self, simple_model):
        r1 = asyncio.run(mock_send_request("What is 2+2?", simple_model))
        r2 = asyncio.run(mock_send_request("Explain quantum computing", simple_model))
        # Different prompts should produce different output (usually)
        # This isn't guaranteed due to limited templates, so just check both work
        assert r1.output_text
        assert r2.output_text

    def test_complex_model_longer_response(self, simple_model, complex_model):
        r_simple = asyncio.run(mock_send_request("Tell me about AI", simple_model))
        r_complex = asyncio.run(mock_send_request("Tell me about AI", complex_model))
        # Complex model should produce longer responses on average
        assert len(r_complex.output_text) > len(r_simple.output_text)

    def test_cost_calculation(self, simple_model):
        response = asyncio.run(mock_send_request("Hello", simple_model))
        expected_cost = (response.input_tokens / 1000) * simple_model.input_price_per_1k + (
            response.output_tokens / 1000
        ) * simple_model.output_price_per_1k
        assert abs(response.cost - round(expected_cost, 6)) < 0.0001
