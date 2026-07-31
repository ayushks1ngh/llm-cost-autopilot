from costautopilot.core.registry import ModelConfig, ModelRegistry, QualityTier


def test_registry_default_models() -> None:
    registry = ModelRegistry()
    models = registry.list()
    assert len(models) >= 5
    assert registry.get("openai", "gpt-4o") is not None
    assert registry.get("anthropic", "claude-haiku-3-5-20241022") is not None
    assert registry.get("ollama", "llama3.2:3b") is not None


def test_registry_get_nonexistent() -> None:
    registry = ModelRegistry()
    assert registry.get("openai", "nonexistent-model") is None


def test_registry_by_quality() -> None:
    registry = ModelRegistry()
    high = registry.by_quality(QualityTier.HIGH)
    low = registry.by_quality(QualityTier.LOW)
    assert len(high) >= 2
    assert len(low) >= 2
    for m in high:
        assert m.quality_tier == QualityTier.HIGH
    for m in low:
        assert m.quality_tier == QualityTier.LOW


def test_registry_cheapest() -> None:
    registry = ModelRegistry()
    cheapest = registry.cheapest()
    assert cheapest is not None
    assert cheapest.provider == "ollama"


def test_registry_add_remove() -> None:
    registry = ModelRegistry()
    custom = ModelConfig(
        provider="test",
        model_id="test-model",
        input_price_per_1k=0.0,
        output_price_per_1k=0.0,
        quality_tier=QualityTier.MEDIUM,
    )
    registry.add(custom)
    assert registry.get("test", "test-model") is custom
    registry.remove("test", "test-model")
    assert registry.get("test", "test-model") is None


def test_model_config_frozen() -> None:
    config = ModelConfig(
        provider="openai",
        model_id="gpt-4o",
        input_price_per_1k=0.01,
        output_price_per_1k=0.03,
    )
    assert config.provider == "openai"
    assert config.input_price_per_1k == 0.01
