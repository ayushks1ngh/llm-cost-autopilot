"""Tests for production middleware (auth, rate limiting, budget)."""

from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from costautopilot.api.middleware import APIKeyMiddleware, RateLimitMiddleware


@pytest.fixture
def simple_app():
    """Create a minimal FastAPI app for middleware testing."""
    app = FastAPI()

    @app.get("/test")
    async def test_endpoint():
        return {"status": "ok"}

    @app.get("/v1/health")
    async def health():
        return {"status": "ok"}

    return app


class TestAPIKeyMiddleware:
    def test_no_key_configured_allows_all(self, simple_app):
        simple_app.add_middleware(APIKeyMiddleware)
        with patch("costautopilot.api.middleware.settings") as mock_settings:
            mock_settings.api_key = ""
            client = TestClient(simple_app)
            response = client.get("/test")
            assert response.status_code == 200

    def test_key_required_rejects_missing(self, simple_app):
        simple_app.add_middleware(APIKeyMiddleware)
        with patch("costautopilot.api.middleware.settings") as mock_settings:
            mock_settings.api_key = "test-secret"
            client = TestClient(simple_app)
            response = client.get("/test")
            assert response.status_code == 401
            assert response.json()["error"] == "unauthorized"

    def test_key_required_accepts_valid(self, simple_app):
        simple_app.add_middleware(APIKeyMiddleware)
        with patch("costautopilot.api.middleware.settings") as mock_settings:
            mock_settings.api_key = "test-secret"
            client = TestClient(simple_app)
            response = client.get("/test", headers={"X-API-Key": "test-secret"})
            assert response.status_code == 200

    def test_health_exempt(self, simple_app):
        simple_app.add_middleware(APIKeyMiddleware)
        with patch("costautopilot.api.middleware.settings") as mock_settings:
            mock_settings.api_key = "test-secret"
            client = TestClient(simple_app)
            response = client.get("/v1/health")
            assert response.status_code == 200


class TestRateLimitMiddleware:
    def test_parse_rate_minute(self):
        from costautopilot.api.middleware import RateLimitMiddleware

        count, window = RateLimitMiddleware._parse_rate("60/minute")
        assert count == 60
        assert window == 60

    def test_parse_rate_second(self):
        from costautopilot.api.middleware import RateLimitMiddleware

        count, window = RateLimitMiddleware._parse_rate("10/second")
        assert count == 10
        assert window == 1

    def test_parse_rate_hour(self):
        from costautopilot.api.middleware import RateLimitMiddleware

        count, window = RateLimitMiddleware._parse_rate("1000/hour")
        assert count == 1000
        assert window == 3600

    def test_rate_limit_blocks_excess(self, simple_app):
        simple_app.add_middleware(RateLimitMiddleware, rate_limit="3/minute")
        with patch("costautopilot.api.middleware.settings") as mock_settings:
            mock_settings.rate_limit_enabled = True
            client = TestClient(simple_app)
            for _ in range(3):
                resp = client.get("/test")
                assert resp.status_code == 200
            # 4th request should be blocked
            resp = client.get("/test")
            assert resp.status_code == 429
            assert "rate_limit_exceeded" in resp.json()["error"]
