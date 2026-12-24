"""Tests for the Ollama client (Phase 6). The fake session means no server is needed."""

import pytest
import requests

from backend.services.llm_service import OllamaClient
from backend.utils.exceptions import LLMUnavailableError


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


class FakeSession:
    def __init__(self, response: FakeResponse | None = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.sent_payload: dict | None = None

    def post(self, url, json=None, timeout=None):
        self.sent_payload = json
        if self.error:
            raise self.error
        return self.response

    def get(self, url, timeout=None):
        if self.error:
            raise self.error
        return self.response


def test_chat_sends_tools_with_deterministic_options():
    session = FakeSession(response=FakeResponse(payload={"message": {"content": "ok"}}))
    client = OllamaClient(model="llama3.2:1b", session=session)
    tools = [{"type": "function", "function": {"name": "get_dataset_info"}}]

    result = client.chat([{"role": "user", "content": "hi"}], tools)

    assert result["message"]["content"] == "ok"
    assert session.sent_payload["tools"] == tools
    assert session.sent_payload["stream"] is False
    assert session.sent_payload["options"]["temperature"] == 0


def test_connection_error_becomes_llm_unavailable():
    session = FakeSession(error=requests.ConnectionError("refused"))
    client = OllamaClient(session=session)
    with pytest.raises(LLMUnavailableError, match="Is it running"):
        client.chat([], [])


def test_http_error_becomes_llm_unavailable():
    session = FakeSession(response=FakeResponse(status_code=500, text="model not found"))
    client = OllamaClient(session=session)
    with pytest.raises(LLMUnavailableError, match="500"):
        client.chat([], [])


def test_is_available_returns_false_when_unreachable():
    client = OllamaClient(session=FakeSession(error=requests.ConnectionError("refused")))
    assert client.is_available() is False


def test_base_url_trailing_slash_is_removed():
    client = OllamaClient(base_url="http://localhost:11434/", session=FakeSession())
    assert client.base_url == "http://localhost:11434"


def _ollama_running() -> bool:
    return OllamaClient().is_available()


@pytest.mark.skipif(not _ollama_running(), reason="Ollama is not running locally")
def test_real_ollama_answers_a_plain_message():
    client = OllamaClient()
    response = client.chat([{"role": "user", "content": "Reply with the word ready."}], tools=[])
    assert "message" in response