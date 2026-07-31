"""Tests for the metrics collector."""

from costautopilot.api.metrics import MetricsCollector


class TestMetricsCollector:
    def test_record_request(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o-mini",
            provider="openai",
            tier=2,
            latency_ms=500.0,
            cost=0.001,
            input_tokens=100,
            output_tokens=50,
        )
        data = m.export_json()
        assert data["total_requests"] == 1
        assert data["total_cost_usd"] == 0.001
        assert "openai/gpt-4o-mini" in data["requests_by_model"]
        assert data["routing_distribution"]["tier_2"] == 1

    def test_record_escalation(self):
        m = MetricsCollector()
        m.record_escalation()
        m.record_escalation()
        data = m.export_json()
        assert data["escalations"] == 2

    def test_record_error(self):
        m = MetricsCollector()
        m.record_error("provider_failure")
        m.record_error("provider_failure")
        m.record_error("timeout")
        data = m.export_json()
        assert data["errors"]["provider_failure"] == 2
        assert data["errors"]["timeout"] == 1

    def test_classifier_confidence(self):
        m = MetricsCollector()
        m.record_classifier_confidence(0.95)
        m.record_classifier_confidence(0.85)
        m.record_classifier_confidence(0.90)
        data = m.export_json()
        assert data["classifier_avg_confidence"] == 0.9
        assert data["classifier_samples"] == 3

    def test_prometheus_export(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o-mini",
            provider="openai",
            tier=2,
            latency_ms=500.0,
            cost=0.001,
            input_tokens=100,
            output_tokens=50,
        )
        text = m.export_prometheus()
        assert "autopilot_requests_total" in text
        assert "autopilot_cost_usd_total" in text
        assert "openai" in text
        assert "gpt-4o-mini" in text

    def test_empty_export(self):
        m = MetricsCollector()
        data = m.export_json()
        assert data["total_requests"] == 0
        assert data["total_cost_usd"] == 0
        assert data["classifier_avg_confidence"] is None
