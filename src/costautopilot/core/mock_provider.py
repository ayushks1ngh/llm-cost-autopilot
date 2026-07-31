"""Mock LLM provider for demo mode — no API keys required.

Generates realistic-looking responses with simulated latency and token counts.
Useful for demos, testing, and letting people try the project without API keys.
"""

import asyncio
import hashlib
import random

from costautopilot.core.registry import ModelConfig
from costautopilot.core.response import LLMResponse

# Pre-canned response templates by complexity tier
_SIMPLE_RESPONSES = [
    "The answer is: {extracted}",
    "Based on the input, the result is: {extracted}",
    "Here's what I found: {extracted}",
    "The requested information is: {extracted}",
]

_MODERATE_RESPONSES = [
    "## Summary\n\nThe text discusses several key points:\n\n1. **Main Theme**: The primary focus is on {topic}\n2. **Supporting Details**: Several arguments are presented\n3. **Conclusion**: The overall message emphasizes the importance of this topic\n\nOverall, this is a well-structured piece that effectively communicates its core message.",
    "Based on my analysis:\n\n- **Category**: This falls under the '{topic}' classification\n- **Confidence**: High (based on keyword analysis and context)\n- **Key Indicators**: Multiple signals point to this classification\n\nThe reasoning is based on the structural patterns and terminology used.",
    "Here's a structured analysis:\n\n| Aspect | Finding |\n|--------|----------|\n| Sentiment | Positive |\n| Complexity | Moderate |\n| Key themes | {topic} |\n\nThe analysis reveals consistent patterns across the input data.",
]

_COMPLEX_RESPONSES = [
    "## Detailed Analysis\n\n### Approach\nTo solve this problem, I'll break it down into components:\n\n1. **Understanding the Context**: The request involves multi-step reasoning about {topic}\n2. **Key Considerations**:\n   - Factor A: Environmental constraints\n   - Factor B: Resource limitations\n   - Factor C: Desired outcomes\n3. **Reasoning Chain**:\n   - First, we establish the baseline\n   - Then, we identify potential approaches\n   - Finally, we evaluate trade-offs\n\n### Recommendation\nGiven the analysis above, the optimal approach is to prioritize Factor B while maintaining awareness of Factor A. This balances short-term needs with long-term sustainability.\n\n### Caveats\n- This analysis assumes standard conditions\n- Edge cases may require different approaches\n- Regular re-evaluation is recommended",
    "### Creative Solution\n\nHere's a thoughtful approach to this challenge:\n\n**The Core Insight**: {topic} requires balancing multiple competing priorities.\n\n**Proposed Framework**:\n```\n1. Identify → What are the true constraints?\n2. Generate → What options exist within those constraints?\n3. Evaluate → Which option maximizes value?\n4. Iterate → How do we refine based on feedback?\n```\n\n**Implementation Notes**:\n- Start small and validate assumptions early\n- Build feedback loops into the process\n- Measure outcomes against clearly defined metrics\n\nThis approach has been validated across similar problem domains and adapts well to changing requirements.",
]


def _extract_topic(prompt: str) -> str:
    """Extract a topic hint from the prompt for response personalization."""
    words = prompt.lower().split()
    # Pick a few meaningful words from the prompt
    stopwords = {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "what",
        "how",
        "why",
        "this",
        "that",
        "from",
        "to",
        "in",
        "on",
        "for",
        "with",
        "and",
        "or",
        "but",
    }
    meaningful = [w for w in words[:20] if w not in stopwords and len(w) > 3]
    return " ".join(meaningful[:3]) if meaningful else "the given topic"


def _deterministic_choice(prompt: str, options: list) -> str:
    """Pick a response deterministically based on prompt hash (reproducible demos)."""
    h = int(hashlib.md5(prompt.encode()).hexdigest(), 16)
    return options[h % len(options)]


async def mock_send_request(prompt: str, model: ModelConfig) -> LLMResponse:
    """Generate a mock LLM response with realistic characteristics."""
    topic = _extract_topic(prompt)

    # Determine response based on quality tier
    if model.quality_tier.value == "low":
        template = _deterministic_choice(prompt, _SIMPLE_RESPONSES)
        output_text = template.format(extracted=topic)
        base_latency = random.uniform(100, 300)
        output_tokens = random.randint(20, 80)
    elif model.quality_tier.value == "medium":
        template = _deterministic_choice(prompt, _MODERATE_RESPONSES)
        output_text = template.format(topic=topic)
        base_latency = random.uniform(300, 800)
        output_tokens = random.randint(80, 200)
    else:
        template = _deterministic_choice(prompt, _COMPLEX_RESPONSES)
        output_text = template.format(topic=topic)
        base_latency = random.uniform(800, 1500)
        output_tokens = random.randint(200, 500)

    # Simulate latency
    simulated_delay = base_latency / 1000.0 * random.uniform(0.8, 1.2)
    await asyncio.sleep(min(simulated_delay, 2.0))  # Cap at 2s for demo

    input_tokens = len(prompt.split()) * 1.3  # Rough token estimate
    input_tokens = int(input_tokens)

    latency_ms = simulated_delay * 1000

    cost = (input_tokens / 1000) * model.input_price_per_1k + (
        output_tokens / 1000
    ) * model.output_price_per_1k

    return LLMResponse(
        output_text=output_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=round(latency_ms, 2),
        cost=round(cost, 6),
        model_id=model.model_id,
        provider=model.provider,
    )
