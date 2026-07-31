from costautopilot.core.registry import ModelRegistry
from costautopilot.core.router import AutopilotRouter, RoutingMap


def test_routing_map_loads() -> None:
    routing = RoutingMap()
    route = routing.get_route(1)
    assert "primary" in route


def test_routing_map_quality_threshold() -> None:
    routing = RoutingMap()
    assert 0 < routing.quality_threshold <= 1.0


def test_router_selects_model() -> None:
    from costautopilot.classifier.model import ComplexityClassifier

    classifier = ComplexityClassifier()
    classifier.train(
        [
            "Simple question?",
            "What is 2+2?",
            "Summarize this article.",
            "Classify this text.",
            "Design a complex architecture.",
            "Security plan needed.",
        ],
        [1, 1, 2, 2, 3, 3],
    )
    registry = ModelRegistry()
    routing = RoutingMap()
    router = AutopilotRouter(classifier, registry, routing)

    model = router.select_model(1)
    assert model is not None
    # Tier 1 should route to cheapest capable model
    assert model.quality_tier.value in ("low", "medium")


def test_router_classify() -> None:
    from costautopilot.classifier.model import ComplexityClassifier

    classifier = ComplexityClassifier()
    classifier.train(
        [
            "Simple math question?",
            "What is 2+2?",
            "Summarize this text.",
            "Classify this review.",
            "Design a distributed system architecture.",
            "Security incident plan.",
        ],
        [1, 1, 2, 2, 3, 3],
    )
    registry = ModelRegistry()
    routing = RoutingMap()
    router = AutopilotRouter(classifier, registry, routing)

    tier = router.classify("What is 2+2?")
    assert 1 <= tier <= 3


def test_router_routing_metadata() -> None:
    from costautopilot.classifier.model import ComplexityClassifier

    classifier = ComplexityClassifier()
    classifier.train(["Simple test?", "Another simple one."], [1, 1])
    registry = ModelRegistry()
    routing = RoutingMap()
    router = AutopilotRouter(classifier, registry, routing)

    model = router.select_model(1)
    assert model is not None
    metadata = router.get_routing_metadata("test", 1, model)
    assert metadata["complexity_tier"] == 1
    assert metadata["routed_model"] == model.model_id
