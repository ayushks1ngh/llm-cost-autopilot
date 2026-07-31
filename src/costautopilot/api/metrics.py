"""Prometheus-compatible metrics endpoint.

Tracks request counts, latency histograms, cost counters, and routing decisions.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class MetricsCollector:
    """Thread-safe in-memory metrics collector with Prometheus text format export."""

    _lock: Lock = field(default_factory=Lock)
    _request_count: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _request_latency_sum: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    _request_latency_count: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _latency_buckets: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    _cost_total: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    _tokens_total: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _routing_decisions: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _escalations: int = 0
    _errors: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _classifier_confidence: list[float] = field(default_factory=list)

    # Histogram bucket boundaries (ms)
    LATENCY_BOUNDARIES = [50, 100, 250, 500, 1000, 2500, 5000, 10000]

    def record_request(
        self,
        model: str,
        provider: str,
        tier: int,
        latency_ms: float,
        cost: float,
        input_tokens: int,
        output_tokens: int,
        status: str = "success",
    ) -> None:
        with self._lock:
            key = f"{provider}/{model}"
            self._request_count[key] += 1
            self._request_latency_sum[key] += latency_ms
            self._request_latency_count[key] += 1
            self._latency_buckets[key].append(latency_ms)
            self._cost_total[key] += cost
            self._tokens_total[f"{key}/input"] += input_tokens
            self._tokens_total[f"{key}/output"] += output_tokens
            self._routing_decisions[f"tier_{tier}"] += 1

    def record_escalation(self) -> None:
        with self._lock:
            self._escalations += 1

    def record_error(self, error_type: str) -> None:
        with self._lock:
            self._errors[error_type] += 1

    def record_classifier_confidence(self, confidence: float) -> None:
        with self._lock:
            self._classifier_confidence.append(confidence)
            # Keep only last 1000 samples
            if len(self._classifier_confidence) > 1000:
                self._classifier_confidence = self._classifier_confidence[-1000:]

    def export_prometheus(self) -> str:
        """Export metrics in Prometheus text exposition format."""
        lines = []
        lines.append("# HELP autopilot_requests_total Total requests by model")
        lines.append("# TYPE autopilot_requests_total counter")
        with self._lock:
            for key, count in self._request_count.items():
                provider, model = key.split("/", 1)
                lines.append(
                    f'autopilot_requests_total{{provider="{provider}",model="{model}"}} {count}'
                )

            lines.append("")
            lines.append("# HELP autopilot_latency_ms_sum Total latency sum by model (ms)")
            lines.append("# TYPE autopilot_latency_ms_sum counter")
            for key, total in self._request_latency_sum.items():
                provider, model = key.split("/", 1)
                lines.append(
                    f'autopilot_latency_ms_sum{{provider="{provider}",model="{model}"}} {total:.2f}'
                )

            lines.append("")
            lines.append("# HELP autopilot_cost_usd_total Total cost by model (USD)")
            lines.append("# TYPE autopilot_cost_usd_total counter")
            for key, cost in self._cost_total.items():
                provider, model = key.split("/", 1)
                lines.append(
                    f'autopilot_cost_usd_total{{provider="{provider}",model="{model}"}} {cost:.6f}'
                )

            lines.append("")
            lines.append("# HELP autopilot_tokens_total Total tokens processed")
            lines.append("# TYPE autopilot_tokens_total counter")
            for key, tokens in self._tokens_total.items():
                parts = key.rsplit("/", 1)
                if len(parts) == 2:
                    model_key, direction = parts[0], parts[1]
                    if "/" in model_key:
                        provider, model = model_key.split("/", 1)
                    else:
                        provider, model = "unknown", model_key
                    lines.append(
                        f'autopilot_tokens_total{{provider="{provider}",model="{model}",direction="{direction}"}} {tokens}'
                    )

            lines.append("")
            lines.append("# HELP autopilot_routing_decisions_total Routing decisions by tier")
            lines.append("# TYPE autopilot_routing_decisions_total counter")
            for tier_key, count in self._routing_decisions.items():
                lines.append(f'autopilot_routing_decisions_total{{tier="{tier_key}"}} {count}')

            lines.append("")
            lines.append("# HELP autopilot_escalations_total Total quality escalations")
            lines.append("# TYPE autopilot_escalations_total counter")
            lines.append(f"autopilot_escalations_total {self._escalations}")

            lines.append("")
            lines.append("# HELP autopilot_errors_total Errors by type")
            lines.append("# TYPE autopilot_errors_total counter")
            for error_type, count in self._errors.items():
                lines.append(f'autopilot_errors_total{{type="{error_type}"}} {count}')

            # Classifier drift detection
            if self._classifier_confidence:
                avg_conf = sum(self._classifier_confidence) / len(self._classifier_confidence)
                min_conf = min(self._classifier_confidence)
                lines.append("")
                lines.append(
                    "# HELP autopilot_classifier_confidence_avg Average classifier confidence"
                )
                lines.append("# TYPE autopilot_classifier_confidence_avg gauge")
                lines.append(f"autopilot_classifier_confidence_avg {avg_conf:.4f}")
                lines.append(
                    "# HELP autopilot_classifier_confidence_min Minimum classifier confidence (drift signal)"
                )
                lines.append("# TYPE autopilot_classifier_confidence_min gauge")
                lines.append(f"autopilot_classifier_confidence_min {min_conf:.4f}")

        lines.append("")
        return "\n".join(lines)

    def export_json(self) -> dict:
        """Export metrics as JSON for the /v1/metrics endpoint."""
        with self._lock:
            total_requests = sum(self._request_count.values())
            total_cost = sum(self._cost_total.values())
            avg_confidence = (
                sum(self._classifier_confidence) / len(self._classifier_confidence)
                if self._classifier_confidence
                else None
            )

            return {
                "total_requests": total_requests,
                "total_cost_usd": round(total_cost, 6),
                "escalations": self._escalations,
                "errors": dict(self._errors),
                "requests_by_model": dict(self._request_count),
                "cost_by_model": {k: round(v, 6) for k, v in self._cost_total.items()},
                "routing_distribution": dict(self._routing_decisions),
                "classifier_avg_confidence": round(avg_confidence, 4) if avg_confidence else None,
                "classifier_samples": len(self._classifier_confidence),
            }


# Global singleton
metrics = MetricsCollector()
