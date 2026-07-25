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


settings = Settings()
