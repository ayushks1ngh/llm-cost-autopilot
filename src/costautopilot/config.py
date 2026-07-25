from pathlib import Path

APP_NAME = "costautopilot"
CONFIG_DIR = Path.home() / ".config" / APP_NAME
DATA_DIR = Path.home() / ".local" / "share" / APP_NAME
LOG_DIR = DATA_DIR / "log"
DB_PATH = DATA_DIR / "usage.db"
PRICING_PATH = CONFIG_DIR / "pricing.json"
ROUTING_CONFIG_PATH = Path("configs/routing_config.yaml")
DEFAULT_PRICING_PATH = Path("configs/pricing.json")
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
