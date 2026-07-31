from datetime import UTC, datetime, timedelta

from costautopilot.db.models import RequestLog
from costautopilot.db.repository import RequestRepository


def test_log_and_query(tmp_path) -> None:
    db_path = str(tmp_path / "test.db")
    repo = RequestRepository(db_path)

    record = RequestLog(
        timestamp=datetime.now(UTC),
        prompt_hash="abc123",
        prompt_preview="test prompt",
        complexity_tier=2,
        routed_provider="openai",
        routed_model="gpt-4o-mini",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cost=0.001,
        latency_ms=500.0,
        quality_score=0.9,
    )
    record_id = repo.log_request(record)
    assert record_id > 0

    results = repo.query(limit=10)
    assert len(results) == 1
    assert results[0].prompt_hash == "abc123"


def test_cost_summary(tmp_path) -> None:
    db_path = str(tmp_path / "test.db")
    repo = RequestRepository(db_path)

    for i in range(5):
        repo.log_request(
            RequestLog(
                timestamp=datetime.now(UTC) - timedelta(hours=i),
                prompt_hash=f"hash{i}",
                complexity_tier=2,
                routed_provider="openai",
                routed_model="gpt-4o-mini",
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
                cost=0.001 * (i + 1),
                latency_ms=500.0,
            )
        )

    summary = repo.cost_summary()
    assert summary["total_requests"] == 5
    assert summary["total_cost"] > 0


def test_routing_distribution(tmp_path) -> None:
    db_path = str(tmp_path / "test.db")
    repo = RequestRepository(db_path)

    repo.log_request(
        RequestLog(
            timestamp=datetime.now(UTC),
            prompt_hash="h1",
            complexity_tier=1,
            routed_provider="anthropic",
            routed_model="claude-haiku",
            cost=0.0005,
        )
    )
    repo.log_request(
        RequestLog(
            timestamp=datetime.now(UTC),
            prompt_hash="h2",
            complexity_tier=2,
            routed_provider="openai",
            routed_model="gpt-4o-mini",
            cost=0.001,
        )
    )

    dist = repo.routing_distribution()
    assert len(dist) == 2


def test_escalation_rate(tmp_path) -> None:
    db_path = str(tmp_path / "test.db")
    repo = RequestRepository(db_path)

    for i in range(10):
        repo.log_request(
            RequestLog(
                timestamp=datetime.now(UTC),
                prompt_hash=f"h{i}",
                complexity_tier=2,
                routed_provider="openai",
                routed_model="gpt-4o-mini",
                escalated=1 if i < 2 else 0,
            )
        )

    rate = repo.escalation_rate()
    assert rate == 0.2


def test_hash_prompt() -> None:
    h1 = RequestRepository.hash_prompt("Hello world")
    h2 = RequestRepository.hash_prompt("Hello world")
    h3 = RequestRepository.hash_prompt("Different")
    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 64
