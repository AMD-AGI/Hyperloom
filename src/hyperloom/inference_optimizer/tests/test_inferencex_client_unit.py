# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the InferenceX HTTP client (env resolvers and transport)."""

from __future__ import annotations

import gzip
import json
import socket
from urllib.error import HTTPError, URLError

import pytest

from hyperloom.inference_optimizer.baseline_comparison import inferencex_client as ix


def test_timeout_sec_variants(monkeypatch):
    monkeypatch.delenv("INFERENCEX_TIMEOUT_SEC", raising=False)
    assert ix._timeout_sec() == ix.DEFAULT_TIMEOUT_SEC
    monkeypatch.setenv("INFERENCEX_TIMEOUT_SEC", "0.1")  # clamped to 0.5 floor
    assert ix._timeout_sec() == 0.5
    monkeypatch.setenv("INFERENCEX_TIMEOUT_SEC", "not-a-float")
    assert ix._timeout_sec() == ix.DEFAULT_TIMEOUT_SEC


def test_max_attempts_variants(monkeypatch):
    monkeypatch.delenv("INFERENCEX_MAX_ATTEMPTS", raising=False)
    assert ix._max_attempts() == ix.DEFAULT_MAX_ATTEMPTS
    monkeypatch.setenv("INFERENCEX_MAX_ATTEMPTS", "0")  # clamped to >=1
    assert ix._max_attempts() == 1
    monkeypatch.setenv("INFERENCEX_MAX_ATTEMPTS", "bad")
    assert ix._max_attempts() == ix.DEFAULT_MAX_ATTEMPTS


# ---- _fetch_raw -----------------------------------------------------------
class _FakeResp:
    def __init__(self, *, code=200, body=b"[]", encoding=""):
        self._code = code
        self._body = body
        self.headers = {"Content-Encoding": encoding}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def getcode(self):
        return self._code

    def read(self):
        return self._body


def test_fetch_raw_gzip_200(monkeypatch):
    import gzip

    payload = gzip.compress(b"[2]")
    monkeypatch.setattr(
        ix.urllib.request,
        "urlopen",
        lambda req, timeout=None, context=None: _FakeResp(body=payload, encoding="gzip"),
    )
    assert ix._fetch_raw("http://x") == b"[2]"


def test_fetch_raw_non_200_raises(monkeypatch):
    monkeypatch.setattr(ix.urllib.request, "urlopen", lambda req, timeout=None, context=None: _FakeResp(code=404))
    with pytest.raises(ix.InferenceXFetchError):
        ix._fetch_raw("http://x")


@pytest.mark.parametrize(
    "failure",
    [HTTPError("http://x", 500, "boom", {}, None), URLError("down"), socket.timeout(), OSError("reset")],
    ids=["http-error", "url-error", "timeout", "transport-error"],
)
def test_fetch_raw_maps_transport_failures_to_a_fetch_error(monkeypatch, failure):
    def _raise(req, timeout=None, context=None):
        raise failure

    monkeypatch.setattr(ix.urllib.request, "urlopen", _raise)
    with pytest.raises(ix.InferenceXFetchError):
        ix._fetch_raw("http://x")


def test_fetch_rows_empty_name_returns_none():
    assert ix.fetch_rows("") is None
    assert ix.fetch_rows("   ") is None


def test_fetch_rows_gzip_body(monkeypatch):
    import gzip
    import json

    gz = gzip.compress(json.dumps([{"hardware": "b300"}]).encode("utf-8"))
    monkeypatch.setattr(ix, "_fetch_raw", lambda _url: gz)
    assert ix.fetch_rows("MiniMax-M2.5") == [{"hardware": "b300"}]


def test_fetch_rows_structured_error_returns_empty(monkeypatch):
    import json

    monkeypatch.setattr(ix, "_fetch_raw", lambda _url: json.dumps({"error": "bad model"}).encode("utf-8"))
    assert ix.fetch_rows("MiniMax-M2.5") == []


def test_fetch_rows_wrapped_list_key(monkeypatch):
    import json

    monkeypatch.setattr(ix, "_fetch_raw", lambda _url: json.dumps({"data": [{"hardware": "h200"}]}).encode("utf-8"))
    assert ix.fetch_rows("MiniMax-M2.5") == [{"hardware": "h200"}]


def test_fetch_rows_unexpected_dict_returns_empty(monkeypatch):
    import json

    monkeypatch.setattr(ix, "_fetch_raw", lambda _url: json.dumps({"unexpected": 1}).encode("utf-8"))
    assert ix.fetch_rows("MiniMax-M2.5") == []


def test_fetch_rows_bad_json_returns_none(monkeypatch):
    monkeypatch.setattr(ix, "_fetch_raw", lambda _url: b"not-json{")
    assert ix.fetch_rows("MiniMax-M2.5") is None


def test_fetch_rows_retries_then_none(monkeypatch):
    calls = {"n": 0}

    def _boom(_url):
        calls["n"] += 1
        raise ix.InferenceXFetchError("HTTP 503")

    monkeypatch.setenv("INFERENCEX_MAX_ATTEMPTS", "3")
    monkeypatch.setattr(ix, "_fetch_raw", _boom)
    assert ix.fetch_rows("MiniMax-M2.5") is None
    assert calls["n"] == 3


@pytest.mark.parametrize("invalid", [None, 0, -1, True, "12.0", float("nan"), float("inf")])
def test_agentic_interactivity_keeps_unavailable_values_missing(monkeypatch, invalid):
    payload = {"1": {"id": 1, "p90_e2e_norm_intvty": invalid, "p90_intvty": 100, "mean_tpot": 0.01}}
    monkeypatch.setattr(ix, "_fetch_raw", lambda url: json.dumps(payload).encode())

    assert ix.fetch_agentic_interactivity([1, 2]) == {"1": None}


@pytest.mark.parametrize("value", [True, False, None, b"1", 0, -1, 1.0, 1.5, "1.0", "1,2", "", "abc", "\u0661\u0662"])
def test_agentic_interactivity_rejects_invalid_request_ids(monkeypatch, value):
    monkeypatch.setattr(ix, "_fetch_raw", lambda url: pytest.fail("invalid IDs must not request the API"))
    with pytest.raises(ValueError, match="benchmark ID"):
        ix.fetch_agentic_interactivity([value])


def test_agentic_interactivity_retries_transport_then_parses_gzip(monkeypatch):
    calls = []
    monkeypatch.setenv("INFERENCEX_MAX_ATTEMPTS", "2")

    def fetch(url):
        calls.append(url)
        if len(calls) == 1:
            raise ix.InferenceXFetchError("HTTP 503")
        return gzip.compress(json.dumps({"1": {"id": 1, "p90_e2e_norm_intvty": 8.0}}).encode())

    monkeypatch.setattr(ix, "_fetch_raw", fetch)
    assert ix.fetch_agentic_interactivity([1]) == {"1": 8.0}
    assert len(calls) == 2


@pytest.mark.parametrize(
    "body",
    [
        b"not-json",
        b"[]",
        b'{"error":"unavailable"}',
        b'{"1":{"id":2,"p90_e2e_norm_intvty":8}}',
        b'{"1":8}',
    ],
)
def test_agentic_interactivity_distinguishes_invalid_response_from_no_data(monkeypatch, body):
    monkeypatch.setattr(ix, "_fetch_raw", lambda url: body)
    assert ix.fetch_agentic_interactivity([1]) is None


@pytest.mark.parametrize("encoding", ["", "gzip"])
def test_agentic_interactivity_rejects_truncated_gzip_response(monkeypatch, encoding):
    body = gzip.compress(b'{"1":{"id":1,"p90_e2e_norm_intvty":8.0}}')[:-8]
    monkeypatch.setattr(ix.urllib.request, "urlopen", lambda req, **kwargs: _FakeResp(body=body, encoding=encoding))
    assert ix.fetch_agentic_interactivity([1]) is None


def test_agentic_interactivity_rejects_non_http_base_url(monkeypatch):
    monkeypatch.setenv("INFERENCEX_BASE_URL", "file:///reference")
    monkeypatch.setattr(ix.urllib.request, "urlopen", lambda *args, **kwargs: pytest.fail("unsafe URL opened"))
    assert ix.fetch_agentic_interactivity([1]) is None
