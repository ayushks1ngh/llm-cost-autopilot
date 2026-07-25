from costautopilot.classifier.features import (
    extract_constraints,
    extract_features,
    extract_instruction_keywords,
    extract_output_complexity,
    feature_vector,
    has_provided_context,
)


def test_extract_token_count() -> None:
    feats = extract_features("Hello world")
    assert feats["token_count"] > 0


def test_extract_instruction_keywords() -> None:
    text = "Please analyze and compare these two options"
    assert extract_instruction_keywords(text) >= 2


def test_extract_constraints() -> None:
    text = "Must be under 100 words. Do not use jargon. Must be in JSON format."
    assert extract_constraints(text) >= 3


def test_has_provided_context() -> None:
    text = "Here's the context: This is the data we need to process"
    assert has_provided_context(text) == 1

    text_no_context = "What is the capital of France?"
    assert has_provided_context(text_no_context) == 0


def test_extract_output_complexity() -> None:
    text = "Return the result as JSON with a list of items"
    assert extract_output_complexity(text) >= 2


def test_feature_vector_length() -> None:
    text = "Analyze this data and return a table"
    vec = feature_vector(text)
    assert len(vec) == 6


def test_simple_prompt_low_complexity() -> None:
    text = "What is 2+2?"
    feats = extract_features(text)
    assert feats["instruction_keywords"] == 0
    assert feats["constraints"] == 0
    assert feats["output_complexity"] == 0


def test_complex_prompt_high_complexity() -> None:
    text = "Analyze the trade-offs between event sourcing and CQRS. Compare performance, consistency, and operational complexity. Provide a JSON table with recommendations."
    feats = extract_features(text)
    assert feats["instruction_keywords"] >= 2
    assert feats["output_complexity"] >= 1
