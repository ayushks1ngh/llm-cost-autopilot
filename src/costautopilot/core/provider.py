import asyncio
import logging
import os
import time

import httpx

from costautopilot.core.registry import ModelConfig
from costautopilot.core.response import LLMResponse

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_BASE_TIMEOUT = 60
_OLLAMA_TIMEOUT = 120
_BACKOFF_FACTOR = 2.0


def _validate_api_keys(model: ModelConfig) -> None:
    missing = []
    if model.provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if model.provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        missing.append("ANTHROPIC_API_KEY")
    if missing:
        raise OSError(
            f"Missing API key(s) for {model.provider}: {', '.join(missing)}. "
            f"Set them in your environment or .env file."
        )


def _calculate_cost(model: ModelConfig, input_tokens: int, output_tokens: int) -> float:
    cost = (input_tokens / 1000) * model.input_price_per_1k + (
        output_tokens / 1000
    ) * model.output_price_per_1k
    return round(cost, 6)


async def _call_with_retries(coro_factory, model_id: str) -> object:
    last_error = None
    for attempt in range(_MAX_RETRIES):
        try:
            return await coro_factory()
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as e:
            last_error = e
            if attempt < _MAX_RETRIES - 1:
                wait = _BACKOFF_FACTOR**attempt
                logger.warning(
                    "Provider call failed for %s (attempt %d/%d): %s. Retrying in %.1fs",
                    model_id,
                    attempt + 1,
                    _MAX_RETRIES,
                    e,
                    wait,
                )
                await asyncio.sleep(wait)
            else:
                logger.error(
                    "Provider call failed for %s after %d attempts", model_id, _MAX_RETRIES
                )
    raise last_error  # type: ignore


async def _call_openai(prompt: str, model: ModelConfig) -> LLMResponse:
    _validate_api_keys(model)
    from openai import AsyncOpenAI

    async def _execute():
        client = AsyncOpenAI(timeout=_BASE_TIMEOUT)
        start = time.perf_counter()
        response = await client.chat.completions.create(
            model=model.model_id,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1000
        choice = response.choices[0]
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0
        return LLMResponse(
            output_text=choice.message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency_ms, 2),
            cost=_calculate_cost(model, input_tokens, output_tokens),
            model_id=model.model_id,
            provider=model.provider,
        )

    return await _call_with_retries(_execute, model.model_id)  # type: ignore


async def _call_anthropic(prompt: str, model: ModelConfig) -> LLMResponse:
    _validate_api_keys(model)
    from anthropic import AsyncAnthropic

    async def _execute():
        client = AsyncAnthropic()
        start = time.perf_counter()
        response = await client.messages.create(
            model=model.model_id,
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1000
        input_tokens = response.usage.input_tokens if response.usage else 0
        output_tokens = response.usage.output_tokens if response.usage else 0
        content_text = "".join(b.text for b in response.content if hasattr(b, "text"))
        return LLMResponse(
            output_text=content_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency_ms, 2),
            cost=_calculate_cost(model, input_tokens, output_tokens),
            model_id=model.model_id,
            provider=model.provider,
        )

    return await _call_with_retries(_execute, model.model_id)  # type: ignore


async def _call_ollama(prompt: str, model: ModelConfig) -> LLMResponse:
    base_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    async def _execute():
        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=_OLLAMA_TIMEOUT) as client:
            response = await client.post(
                f"{base_url}/api/chat",
                json={
                    "model": model.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                },
            )
            latency_ms = (time.perf_counter() - start) * 1000
            data = response.json()
        return LLMResponse(
            output_text=data.get("message", {}).get("content", ""),
            input_tokens=0,
            output_tokens=0,
            latency_ms=round(latency_ms, 2),
            cost=0.0,
            model_id=model.model_id,
            provider=model.provider,
        )

    return await _call_with_retries(_execute, model.model_id)  # type: ignore


async def send_request(prompt: str, model: ModelConfig) -> LLMResponse:
    if model.provider == "openai":
        return await _call_openai(prompt, model)
    elif model.provider == "anthropic":
        return await _call_anthropic(prompt, model)
    elif model.provider == "ollama":
        return await _call_ollama(prompt, model)
    else:
        raise ValueError(
            f"Unsupported provider: {model.provider}. Supported: openai, anthropic, ollama"
        )
