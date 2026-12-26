"""Client for the local Ollama server. Sends chat requests with tool schemas."""

from typing import Any

import requests

from backend.config import settings
from backend.utils.exceptions import LLMUnavailableError
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# CPU inference on an 8 GB machine can be slow, so the chat timeout is generous
CHAT_TIMEOUT_SECONDS = 120
HEALTH_TIMEOUT_SECONDS = 3


class OllamaClient:
    """Thin wrapper around Ollama's HTTP API. The session is injectable for tests."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        session: Any = None,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self._session = session or requests

    def is_available(self) -> bool:
        """Return True if the Ollama server answers its model-list endpoint."""
        try:
            response = self._session.get(
                f"{self.base_url}/api/tags", timeout=HEALTH_TIMEOUT_SECONDS
            )
        except requests.RequestException:
            return False
        return response.status_code == 200

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Send one chat turn and return Ollama's parsed JSON response.

        Raises:
            LLMUnavailableError: If the server is down, slow, or returns an error.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0},
        }
        try:
            response = self._session.post(
                f"{self.base_url}/api/chat", json=payload, timeout=CHAT_TIMEOUT_SECONDS
            )
        except requests.RequestException as exc:
            raise LLMUnavailableError(
                f"Could not reach Ollama at {self.base_url}. Is it running?"
            ) from exc

        if response.status_code != 200:
            raise LLMUnavailableError(
                f"Ollama returned HTTP {response.status_code}: {response.text[:200]}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise LLMUnavailableError("Ollama returned a response that is not valid JSON.") from exc