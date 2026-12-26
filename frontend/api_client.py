"""HTTP client for the DataMind API. The UI talks to the backend only through this class."""

import uuid
from typing import Any

import requests

# The agent may call the local model several times, so chat needs a long timeout
CHAT_TIMEOUT_SECONDS = 600
DEFAULT_TIMEOUT_SECONDS = 60


class ApiError(Exception):
    """A readable message for the user when a request fails."""


def new_session_id() -> str:
    return uuid.uuid4().hex


class ApiClient:
    def __init__(self, base_url: str, session_id: str, http: Any = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"X-Session-ID": session_id}
        self._http = http or requests.Session()

    def _request(
        self, method: str, path: str, timeout: int = DEFAULT_TIMEOUT_SECONDS, **kwargs: Any
    ) -> Any:
        try:
            response = self._http.request(
                method, self.base_url + path, headers=self.headers, timeout=timeout, **kwargs
            )
        except requests.RequestException as exc:
            raise ApiError("Cannot reach the backend. Start it with uvicorn, then retry.") from exc

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            raise ApiError(str(detail or f"Request failed (HTTP {response.status_code})."))
        return None if response.status_code == 204 else response.json()

    def upload(self, filename: str, content: bytes, sheet_name: str | None = None) -> dict:
        return self._request(
            "POST",
            "/datasets",
            files={"file": (filename, content)},
            data={"sheet_name": sheet_name} if sheet_name else {},
        )

    def list_datasets(self) -> list[dict]:
        return self._request("GET", "/datasets")

    def preview(self, dataset_id: str, n_rows: int) -> dict:
        return self._request("GET", f"/datasets/{dataset_id}/preview", params={"n_rows": n_rows})

    def profile(self, dataset_id: str) -> dict:
        return self._request("GET", f"/datasets/{dataset_id}/profile")

    def delete(self, dataset_id: str) -> None:
        self._request("DELETE", f"/datasets/{dataset_id}")

    def chat(self, dataset_id: str, question: str) -> dict:
        return self._request(
            "POST",
            "/chat",
            timeout=CHAT_TIMEOUT_SECONDS,
            json={"dataset_id": dataset_id, "question": question},
        )
