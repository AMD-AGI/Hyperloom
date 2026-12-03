# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``upstream_pr_search`` on the toolbox the real local factory builds, over real HTTP (CPU only).

The PR search runs against a GitHub that answers from a fixture; a failure of that GitHub (no network, no quota, a refused
token) is the job's failure, not an empty list.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import urllib.error
import urllib.request
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.toolbox.local_hosted import LocalOptions, LocalSession, _runner_template
from hyperloom_multibranch.toolbox.tests.test_analysis_route import _Analysis
from hyperloom_multibranch.toolbox.tests.test_local_analysis import Local, serve
from hyperloom_multibranch.toolbox.tools import JobStatus

SGLANG = "https://github.com/sgl-project/sglang"
GITHUB_API = "https://api.github.com/"
_REAL_URLOPEN = urllib.request.urlopen
HOST_TOKEN = "ghp_host_token_not_for_the_result"


class _Response:
    def __init__(self, body: dict[str, Any]) -> None:
        self._body = json.dumps(body).encode()

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._body


class Github:
    """The search endpoint of GitHub; ``failing`` is the error it raises, ``answer`` what it returns instead of the items,
    ``matched`` the pull requests it says matched when that is more than the items.

    Every request is kept, with the process and thread that made it and the ``Authorization`` it carried. A request to
    anything else (the test's own calls to the MCP server) goes through.
    """

    def __init__(
        self,
        items: list[dict[str, Any]] | None = None,
        *,
        failing: Exception | None = None,
        answer: Any = None,
        matched: int | None = None,
    ) -> None:
        self.items, self.failing, self.answer = items or [], failing, answer
        self.matched = len(self.items) if matched is None else matched
        self.requests: list[tuple[str, str | None, int, str]] = []

    def __call__(self, request: urllib.request.Request, timeout: float | None = None) -> Any:
        url = request.full_url
        if not url.startswith(GITHUB_API):
            return _REAL_URLOPEN(request, timeout=timeout)
        self.requests.append((url, request.get_header("Authorization"), os.getpid(), threading.current_thread().name))
        if self.failing is not None:
            raise self.failing
        return _Response(self.answer if self.answer is not None else {"total_count": self.matched, "items": self.items})


def _http_error(code: int, **headers: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.github.com/x", code, "refused", headers, None)  # type: ignore[arg-type]


def _pr(number: int, title: str) -> dict[str, Any]:
    return {"number": number, "title": title, "html_url": f"{SGLANG}/pull/{number}"}


@pytest.fixture(autouse=True)
def _host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A host that holds a GitHub token."""
    monkeypatch.setenv("GITHUB_TOKEN", HOST_TOKEN)
    monkeypatch.delenv("GH_TOKEN", raising=False)


def _serve(tmp_path: Path, **options: Any) -> AsyncIterator[Local]:
    return serve(tmp_path, "pr-search", _Analysis("trace"), **options)


@pytest.fixture
async def served(tmp_path: Path) -> AsyncIterator[Local]:
    """The toolbox the factory builds with its default tools."""
    async for local in _serve(tmp_path):
        yield local


async def _finish(local: Local, reply: dict[str, Any]) -> tuple[JobStatus, dict[str, Any]]:
    """The status of the job a started analysis names, and the record it left."""
    assert reply["result"]["isError"] is False, reply
    job = json.loads(reply["result"]["content"][0]["text"])["job_id"]
    status = await local.toolbox._tools.wait(job)  # type: ignore[union-attr]
    return status, json.loads((local.session / "tool-results" / job / "result.json").read_text(encoding="utf-8"))


async def _search(local: Local, **params: Any) -> tuple[JobStatus, dict[str, Any]]:
    return await _finish(
        local, await local.stack.start(tool="upstream_pr_search", params={"repo_url": SGLANG, **params})
    )


def _install(monkeypatch: pytest.MonkeyPatch, github: Github) -> Github:
    monkeypatch.setattr(urllib.request, "urlopen", github)
    return github


# --- what is advertised is what is served -------------------------------------------------------------------------


async def test_the_default_local_toolbox_serves_and_advertises_each_analysis_tool(served: Local) -> None:
    entry = served.stack.advertised()
    assert served.toolbox.analysis_tools == ("trace", "upstream_pr_search")
    assert entry["inputSchema"]["properties"]["tool"]["enum"] == list(served.toolbox.analysis_tools)
    assert "upstream_pr_search" in entry["description"] and "sgl-project/sglang" in entry["description"]
    assert "required for trace" in json.dumps(entry["inputSchema"])


async def test_the_search_is_listed_only_when_the_toolbox_serves_it(tmp_path: Path) -> None:
    name = "upstream_pr_search"
    async for local in _serve(tmp_path, tools=[_Analysis("trace")]):
        entry = local.stack.advertised()
        assert entry["inputSchema"]["properties"]["tool"]["enum"] == ["trace"]
        assert name not in entry["description"] and name not in json.dumps(entry["inputSchema"])
        assert "must be one of ['trace']" in await local.stack.refused(tool=name)
        with pytest.raises(RequestRejected) as stale:
            await local.toolbox.submit_analysis("b1", name, {}, "p1")
        assert stale.value.code == "tool_unavailable_on_backend"


async def test_a_served_stand_in_is_listed_by_its_name(tmp_path: Path) -> None:
    name = "upstream_pr_search"
    async for local in _serve(tmp_path, tools=[_Analysis(name)]):
        assert local.toolbox.analysis_tools == (name,)
        assert local.stack.advertised()["inputSchema"]["properties"]["tool"]["enum"] == [name]


# --- upstream PR search ---------------------------------------------------------------------------------------------


async def test_a_specialist_gets_the_pull_requests_a_search_finds(
    served: Local, monkeypatch: pytest.MonkeyPatch
) -> None:
    github = _install(monkeypatch, Github([_pr(42, "Faster MoE decode"), _pr(7, "Fix gemm tuning")], matched=45))
    status, record = await _search(served, keywords=["moe"], limit=2)
    assert status is JobStatus.SUCCEEDED
    assert [(c["ref"], c["title"]) for c in record["result"]["candidates"]] == [
        ("PR:42", "Faster MoE decode"),
        ("PR:7", "Fix gemm tuning"),
    ]
    assert (record["result"]["matched_prs"], record["result"]["not_shown"]) == (45, 43)
    assert record["summary"] == f"2 of 45 upstream PR candidate(s) in {SGLANG}; top: PR:42 Faster MoE decode"
    ((url, *_),) = github.requests
    assert "repo%3Asgl-project%2Fsglang" in url and "moe" in url and "per_page=2" in url


async def test_a_search_that_names_no_limit_asks_for_ten_candidates(
    served: Local, monkeypatch: pytest.MonkeyPatch
) -> None:
    github = _install(monkeypatch, Github([_pr(number, "Faster MoE decode") for number in range(1, 13)]))
    _, record = await _search(served, keywords=["moe"])
    assert (len(record["result"]["candidates"]), record["result"]["not_shown"]) == (10, 2)
    ((url, *_),) = github.requests
    assert "per_page=10" in url


async def test_the_search_is_made_by_the_toolbox_process_with_its_token_and_the_token_is_not_in_the_result(
    served: Local, monkeypatch: pytest.MonkeyPatch
) -> None:
    github = _install(monkeypatch, Github([_pr(1, "x")]))
    _, record = await _search(served)
    ((_, authorization, pid, thread),) = github.requests
    assert authorization == f"Bearer {HOST_TOKEN}" and pid == os.getpid()
    assert thread != threading.main_thread().name  # a worker thread: the reactor stays free
    assert HOST_TOKEN not in json.dumps(record)


@pytest.mark.parametrize(
    ("token", "level", "said"),
    [
        (HOST_TOKEN, logging.INFO, "upstream PR search asks GitHub with this host's token"),
        ("", logging.WARNING, "upstream PR search has no GitHub token: neither GITHUB_TOKEN nor GH_TOKEN is set"),
    ],
    ids=["token", "anonymous"],
)
async def test_a_toolbox_that_searches_logs_once_whether_it_asks_github_with_a_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, token: str, level: int, said: str
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", token)
    with caplog.at_level(logging.INFO):
        async for _ in _serve(tmp_path):
            pass
    (line,) = [record for record in caplog.records if "upstream PR search" in record.getMessage()]
    assert line.levelno == level and line.getMessage().startswith(said)
    assert HOST_TOKEN not in caplog.text


def test_a_sandbox_is_not_given_the_hosts_github_token(tmp_path: Path) -> None:
    template = _runner_template(LocalSession(tmp_path / "session", "run-1", [0]), LocalOptions(), {})
    assert not {"GITHUB_TOKEN", "GH_TOKEN"} & set(template.envs)


async def test_no_match_on_a_github_that_answers_is_a_success_with_no_candidates(
    served: Local, monkeypatch: pytest.MonkeyPatch
) -> None:
    github = _install(monkeypatch, Github([]))
    status, record = await _search(served, keywords=["nothing-matches-this"])
    assert status is JobStatus.SUCCEEDED and record["result"]["candidates"] == []
    assert (record["result"]["matched_prs"], record["result"]["not_shown"]) == (0, 0)
    assert len(github.requests) == 1


@pytest.mark.parametrize(
    ("github", "reason"),
    [
        (Github(failing=urllib.error.URLError("unreachable")), "cannot be reached from this host (URLError)"),
        (Github(failing=_http_error(403)), "does not allow this host's token the search (HTTP 403); asking again"),
        (Github(failing=_http_error(429, **{"Retry-After": "40"})), "is spent (HTTP 429): ask again in 40 s"),
        (Github(failing=ValueError(f"Invalid header value b'Bearer {HOST_TOKEN}'")), "holds a line break"),
        (Github(failing=_http_error(401)), "rejected the token"),
        (Github(failing=_http_error(422)), "answered the search with HTTP 422"),
        (Github(failing=TimeoutError("slow")), "(TimeoutError)"),
        (Github(answer={"message": "API rate limit exceeded"}), "not a search result"),
    ],
    ids=[
        "no-network",
        "token-not-allowed",
        "rate-limited",
        "token-no-header",
        "token-rejected",
        "bad-query",
        "timeout",
        "not-a-result",
    ],
)
async def test_a_github_that_cannot_search_fails_the_job_with_why_it_is_not_an_empty_list(
    served: Local, monkeypatch: pytest.MonkeyPatch, github: Github, reason: str
) -> None:
    _install(monkeypatch, github)
    status, record = await _search(served)
    assert status is JobStatus.FAILED and record["result"] is None
    assert record["error"].startswith("upstream PR search cannot use GitHub: ") and reason in record["error"]
    assert HOST_TOKEN not in json.dumps(record)


async def test_without_a_token_the_failure_says_the_host_has_none(
    served: Local, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_TOKEN")
    _install(monkeypatch, Github(failing=_http_error(403, **{"Retry-After": "40"})))
    _, record = await _search(served)
    assert "ask again in 40 s; the host has no GITHUB_TOKEN or GH_TOKEN" in record["error"]


async def test_a_search_with_a_token_does_not_tell_the_host_to_get_one(
    served: Local, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, Github(failing=_http_error(403)))
    _, record = await _search(served)
    assert "GITHUB_TOKEN" not in record["error"]


@pytest.mark.parametrize(
    ("params", "text"),
    [
        ({"repo_url": "https://github.com/someone/private-repo"}, "someone/private-repo is not an upstream repository"),
        ({"repo_url": "not a url"}, "not a GitHub repository URL"),
        ({"repo_url": SGLANG, "limit": 99}, "between 1 and 20"),
    ],
)
async def test_a_search_that_can_never_run_is_refused_before_it_starts(
    served: Local, monkeypatch: pytest.MonkeyPatch, params: dict[str, Any], text: str
) -> None:
    github = _install(monkeypatch, Github())
    assert text in await served.stack.refused(tool="upstream_pr_search", params=params)
    assert github.requests == []


async def test_a_search_names_no_profile_test(served: Local) -> None:
    profile = await served.profile_test()
    text = await served.stack.refused(
        tool="upstream_pr_search", params={"repo_url": SGLANG}, profile_request_id=profile
    )
    assert "reads no profile test" in text
