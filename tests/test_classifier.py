from costautopilot.classifier.model import ComplexityClassifier


def test_classifier_train_and_predict() -> None:
    prompts = [
        "What is the capital of France?",
        "Extract the email from this text.",
        "What is 2+2?",
        "Summarize this article in 3 sentences: The economy grew 2% last quarter.",
        "Classify this review as positive or negative.",
        "Analyze the sentiment of this customer feedback.",
        "Design a complete microservices architecture for an e-commerce platform.",
        "Design a security incident response plan.",
        "Evaluate the trade-offs between event sourcing and CQRS.",
    ]
    labels = [1, 1, 1, 2, 2, 2, 3, 3, 3]

    classifier = ComplexityClassifier(model_type="logistic_regression")
    metrics = classifier.train(prompts, labels)

    assert "accuracy" in metrics
    assert classifier.is_trained

    pred = classifier.predict(prompts[0])
    assert isinstance(pred, int)


def test_classifier_predict_before_train() -> None:
    classifier = ComplexityClassifier()
    try:
        classifier.predict("test")
        raise AssertionError("Should have raised RuntimeError")
    except RuntimeError:
        pass


def test_classifier_save_load(tmp_path) -> None:
    prompts = [
        "Simple question?",
        "What is 2+2?",
        "Who is president?",
        "Summarize this.",
        "Classify this review.",
        "Analyze sentiment.",
        "Design complex system.",
        "Architecture design.",
        "Security plan.",
    ]
    labels = [1, 1, 1, 2, 2, 2, 3, 3, 3]

    classifier = ComplexityClassifier()
    classifier.train(prompts, labels)

    save_path = tmp_path / "test_model.pkl"
    classifier.save(save_path)

    loaded = ComplexityClassifier()
    loaded.load(save_path)
    assert loaded.is_trained

    for p in prompts:
        assert classifier.predict(p) == loaded.predict(p)


def test_classifier_predict_proba() -> None:
    prompts = [
        "Simple question?",
        "What is 2+2?",
        "Extract the email.",
        "Summarize this.",
        "Classify this review.",
        "Analyze sentiment.",
        "Design complex system.",
        "Architecture plan.",
        "Security strategy.",
    ]
    labels = [1, 1, 1, 2, 2, 2, 3, 3, 3]

    classifier = ComplexityClassifier()
    classifier.train(prompts, labels)

    probs = classifier.predict_proba(prompts[0])
    assert len(probs) == 3, f"Expected 3 classes, got {len(probs)}"
    assert abs(sum(probs) - 1.0) < 0.01


def test_feature_importance() -> None:
    prompts = [
        "What is 2+2?",
        "What is the capital?",
        "Summarize this: important text here.",
        "Classify this review.",
        "Design a complete architecture for a distributed system.",
        "Design a security plan.",
    ]
    labels = [1, 1, 2, 2, 3, 3]

    classifier = ComplexityClassifier()
    classifier.train(prompts, labels)

    importance = classifier.feature_importance
    assert importance is not None
    assert len(importance) >= 4
