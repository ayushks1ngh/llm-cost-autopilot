from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "AUTOPILOT_", "env_file": ".env", "env_file_encoding": "utf-8"}

    host: str = "0.0.0.0"
    port: int = 8000
    db_path: str = "data/usage.db"
    routing_config: str = "configs/routing_config.yaml"
    pricing_config: str = "configs/pricing.json"
    classifier_path: str = "data/classifier.pkl"
    prefer_local: bool = False
    log_level: str = "INFO"
    log_json: bool = False
    verify_async: bool = True
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Security
    api_key: str = ""  # If set, require X-API-Key header on all requests
    cors_origins: str = "*"  # Comma-separated allowed origins

    # Rate limiting
    rate_limit: str = "60/minute"  # Requests per time window
    rate_limit_enabled: bool = True

    # Cost budget
    daily_budget: float = 0.0  # Daily spend cap in USD. 0 = no limit
    budget_fallback_local: bool = True  # If budget exceeded, route to local models

    # Demo mode — mock provider responses (no API keys needed)
    demo_mode: bool = False


settings = Settings()
