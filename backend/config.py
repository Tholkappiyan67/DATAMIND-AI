"""Central configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # Reads the .env file in the project root, if it exists

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Immutable application settings. Frozen prevents accidental changes at runtime."""

    app_env: str
    max_upload_mb: int
    ollama_base_url: str
    ollama_model: str
    max_tool_calls: int
    query_timeout_seconds: int
    log_level: str
    uploads_dir: Path


def load_settings() -> Settings:
    """Read settings from environment variables, applying safe defaults."""
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "20")),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
        max_tool_calls=int(os.getenv("MAX_TOOL_CALLS", "5")),
        query_timeout_seconds=int(os.getenv("QUERY_TIMEOUT_SECONDS", "10")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        uploads_dir=PROJECT_ROOT / "data" / "uploads",
    )


settings = load_settings()