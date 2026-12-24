"""Smoke tests confirming Phase 1 setup works."""

from backend.config import PROJECT_ROOT, settings
from backend.utils.logger import get_logger


def test_settings_have_safe_defaults():
    assert settings.max_upload_mb == 20
    assert settings.ollama_model == "llama3.2:1b"
    assert settings.max_tool_calls > 0


def test_project_root_contains_backend_folder():
    assert (PROJECT_ROOT / "backend").is_dir()


def test_logger_returns_logger():
    logger = get_logger("datamind.test")
    assert logger.name == "datamind.test"