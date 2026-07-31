from costautopilot.classifier.dataset import generate_synthetic_prompts


def test_generate_synthetic_prompts_default() -> None:
    prompts = generate_synthetic_prompts(30)
    assert len(prompts) == 30
    for prompt, label in prompts:
        assert isinstance(prompt, str)
        assert len(prompt) > 0
        assert label in (1, 2, 3)


def test_generate_synthetic_prompts_distribution() -> None:
    prompts = generate_synthetic_prompts(60)
    labels = [label for _, label in prompts]
    assert 1 in labels
    assert 2 in labels
    assert 3 in labels


def test_prompt_formatting() -> None:
    prompts = generate_synthetic_prompts(10)
    for prompt, label in prompts:
        assert "{text}" not in prompt, (
            f"Unformatted placeholder in tier {label} prompt: {prompt[:50]}"
        )
