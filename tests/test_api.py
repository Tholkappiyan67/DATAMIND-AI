"""API tests (Phase 8). A fake LLM replaces Ollama, so no server is needed."""

import uuid

import pytest
from fastapi.testclient import TestClient

from backend.dependencies import get_llm
from backend.main import create_app
from backend.services.dataset_manager import DatasetManager

SESSION_A = uuid.uuid4().hex
SESSION_B = uuid.uuid4().hex
CSV_BYTES = b"product,sales\nA,10\nB,20\nA,30\n"


class FakeLLM:
    """Returns scripted responses in order. Once the script runs out, it answers with no tool calls."""

    def __init__(self, responses: list | None = None) -> None:
        self._responses = list(responses or [])

    def chat(self, messages, tools):
        if self._responses:
            return self._responses.pop(0)
        return {"message": {"role": "assistant", "content": "done", "tool_calls": []}}

    def is_available(self) -> bool:
        return False


def _tool_call(name: str, **arguments) -> dict:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
        }
    }


@pytest.fixture
def client() -> TestClient:
    app = create_app(DatasetManager())
    app.dependency_overrides[get_llm] = lambda: FakeLLM()
    return TestClient(app)


def _headers(session: str = SESSION_A) -> dict:
    return {"X-Session-ID": session}


def _upload(client, content=CSV_BYTES, filename="sales.csv", session=SESSION_A):
    return client.post(
        "/datasets",
        headers=_headers(session),
        files={"file": (filename, content, "text/csv")},
    )


def _upload_id(client, session=SESSION_A) -> str:
    return _upload(client, session=session).json()["dataset_id"]


def test_health_reports_ollama_status(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "ollama_available": False}


def test_upload_csv_returns_metadata(client):
    response = _upload(client)
    assert response.status_code == 201
    body = response.json()
    assert body["row_count"] == 3
    assert body["column_count"] == 2
    assert body["source_format"] == "csv"


def test_rejects_unsupported_file_type(client):
    assert _upload(client, content=b"{}", filename="data.json").status_code == 415


def test_rejects_path_traversal_filename(client):
    assert _upload(client, filename="../evil.csv").status_code == 400


def test_rejects_oversized_upload(client):
    big = b"a,b\n" + b"1,2\n" * (7 * 1024 * 1024)  # roughly 28 MB, above the 20 MB limit
    assert _upload(client, content=big).status_code == 413


def test_duplicate_upload_in_same_session_is_rejected(client):
    assert _upload(client).status_code == 201
    assert _upload(client).status_code == 409


def test_list_only_shows_datasets_from_own_session(client):
    _upload(client, session=SESSION_A)
    assert client.get("/datasets", headers=_headers(SESSION_B)).json() == []
    assert len(client.get("/datasets", headers=_headers(SESSION_A)).json()) == 1


def test_other_session_cannot_read_dataset(client):
    dataset_id = _upload_id(client, session=SESSION_A)
    response = client.get(f"/datasets/{dataset_id}", headers=_headers(SESSION_B))
    assert response.status_code == 404


def test_missing_session_header_is_rejected(client):
    assert client.get("/datasets").status_code == 400


def test_malformed_session_header_is_rejected(client):
    response = client.get("/datasets", headers={"X-Session-ID": "not-a-uuid"})
    assert response.status_code == 400


def test_preview_and_profile_work_for_owner(client):
    dataset_id = _upload_id(client)
    preview = client.get(f"/datasets/{dataset_id}/preview?n_rows=2", headers=_headers()).json()
    assert preview["returned_rows"] == 2
    assert preview["total_rows"] == 3

    profile = client.get(f"/datasets/{dataset_id}/profile", headers=_headers()).json()
    assert profile["row_count"] == 3
    assert profile["duplicate_row_count"] == 0


def test_delete_removes_dataset(client):
    dataset_id = _upload_id(client)
    assert client.delete(f"/datasets/{dataset_id}", headers=_headers()).status_code == 204
    assert client.get(f"/datasets/{dataset_id}", headers=_headers()).status_code == 404


def test_chat_answers_using_tool_output(client):
    client.app.dependency_overrides[get_llm] = lambda: FakeLLM(
        [_tool_call("calculate_statistics", column="sales")]
    )
    dataset_id = _upload_id(client)
    response = client.post(
        "/chat",
        headers=_headers(),
        json={"dataset_id": dataset_id, "question": "What is the mean sales?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["steps"][0]["tool_name"] == "calculate_statistics"
    assert body["steps"][0]["data"]["mean"] == 20.0
    assert body["fallback_used"] is False


def test_chat_unknown_dataset_returns_404(client):
    response = client.post(
        "/chat",
        headers=_headers(),
        json={"dataset_id": "0" * 32, "question": "How many rows?"},
    )
    assert response.status_code == 404


def test_chat_cannot_use_another_sessions_dataset(client):
    dataset_id = _upload_id(client, session=SESSION_A)
    response = client.post(
        "/chat",
        headers=_headers(SESSION_B),
        json={"dataset_id": dataset_id, "question": "How many rows?"},
    )
    assert response.status_code == 404