"""Tests for the frontend's non-visual logic (Phase 9)."""

import pytest
import requests

from frontend.api_client import ApiClient, ApiError
from frontend.formatting import step_tables


class FakeResponse:
    def __init__(self, status_code: int, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class FakeHttp:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.headers = None

    def request(self, method, url, headers=None, timeout=None, **kwargs):
        self.headers = headers
        if self.error:
            raise self.error
        return self.response


def test_every_request_sends_the_session_header():
    http = FakeHttp(FakeResponse(200, []))
    ApiClient("http://test", "a" * 32, http).list_datasets()
    assert http.headers == {"X-Session-ID": "a" * 32}


def test_backend_error_detail_reaches_the_user():
    http = FakeHttp(FakeResponse(409, {"detail": "Already uploaded."}))
    with pytest.raises(ApiError, match="Already uploaded"):
        ApiClient("http://test", "a" * 32, http).upload("a.csv", b"x")


def test_unreachable_backend_gives_readable_message():
    http = FakeHttp(error=requests.ConnectionError())
    with pytest.raises(ApiError, match="Cannot reach the backend"):
        ApiClient("http://test", "a" * 32, http).list_datasets()


def test_delete_handles_empty_response():
    http = FakeHttp(FakeResponse(204))
    assert ApiClient("http://test", "a" * 32, http).delete("abc") is None


def test_sql_result_becomes_a_table_with_column_names():
    data = {"columns": ["product", "total"], "rows": [["A", 40.0]], "truncated": False}
    tables = step_tables(data)
    assert list(tables[-1].columns) == ["product", "total"]
    assert tables[-1].iloc[0]["total"] == 40.0
