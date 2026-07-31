"""Production middleware: API key auth, rate limiting, CORS, cost budget."""

import logging
import time
from collections import defaultdict
from datetime import UTC, datetime

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from costautopilot.api.config import settings

logger = logging.getLogger(__name__)


# ---------- API Key Authentication ----------


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Require X-API-Key header if AUTOPILOT_API_KEY is configured."""

    EXEMPT_PATHS = {"/v1/health", "/docs", "/openapi.json", "/redoc"}

    async def dispatch(self, request: Request, call_next) -> Response:
        if not settings.api_key:
            return await call_next(request)

        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        provided_key = request.headers.get("X-API-Key", "")
        if provided_key != settings.api_key:
            logger.warning(
                "Unauthorized request to %s from %s",
                request.url.path,
                request.client.host if request.client else "unknown",
            )
            return JSONResponse(
                status_code=401,
                content={"error": "unauthorized", "detail": "Invalid or missing X-API-Key header"},
            )

        return await call_next(request)


# ---------- Rate Limiting ----------


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple in-memory sliding window rate limiter per client IP."""

    def __init__(self, app, rate_limit: str = "60/minute"):
        super().__init__(app)
        self._requests: dict[str, list[float]] = defaultdict(list)
        self._max_requests, self._window_seconds = self._parse_rate(rate_limit)

    @staticmethod
    def _parse_rate(rate_str: str) -> tuple[int, int]:
        parts = rate_str.split("/")
        count = int(parts[0])
        unit = parts[1] if len(parts) > 1 else "minute"
        windows = {"second": 1, "minute": 60, "hour": 3600}
        return count, windows.get(unit, 60)

    async def dispatch(self, request: Request, call_next) -> Response:
        if not settings.rate_limit_enabled:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        cutoff = now - self._window_seconds

        # Clean old entries
        self._requests[client_ip] = [t for t in self._requests[client_ip] if t > cutoff]

        if len(self._requests[client_ip]) >= self._max_requests:
            retry_after = int(self._window_seconds - (now - self._requests[client_ip][0]))
            return JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limit_exceeded",
                    "detail": f"Rate limit: {self._max_requests} requests per {self._window_seconds}s",
                },
                headers={"Retry-After": str(max(1, retry_after))},
            )

        self._requests[client_ip].append(now)
        return await call_next(request)


# ---------- Cost Budget ----------


class BudgetMiddleware(BaseHTTPMiddleware):
    """Reject paid API calls if daily budget is exceeded."""

    def __init__(self, app):
        super().__init__(app)
        self._daily_cost: float = 0.0
        self._reset_date: str = ""

    async def dispatch(self, request: Request, call_next) -> Response:
        if settings.daily_budget <= 0:
            return await call_next(request)

        today = datetime.now(UTC).strftime("%Y-%m-%d")
        if today != self._reset_date:
            self._daily_cost = 0.0
            self._reset_date = today

        # Only check on completion requests
        if request.url.path == "/v1/completions" and self._daily_cost >= settings.daily_budget:
            if settings.budget_fallback_local:
                # Signal to router to use local model
                request.state.force_local = True
            else:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "budget_exceeded",
                        "detail": f"Daily budget of ${settings.daily_budget:.4f} exceeded. "
                        f"Current spend: ${self._daily_cost:.4f}",
                    },
                )

        response = await call_next(request)

        # Track cost from response header (set by completion endpoint)
        cost_header = response.headers.get("X-Request-Cost")
        if cost_header:
            try:
                self._daily_cost += float(cost_header)
            except ValueError:
                pass

        return response
