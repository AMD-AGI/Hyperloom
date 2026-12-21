# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hyperloom.inspector import artifacts
from hyperloom.inspector.tests.conftest import FAKE_KEY, copy_of
from hyperloom.session.layout import SessionLayout


@pytest.fixture
def session_dir(tmp_path: Path) -> Path:
    root = tmp_path / "MB-session"
    root.mkdir()
    (root / "doc.json").write_text(json.dumps({"metric": "output_tps", "api_key": FAKE_KEY}), encoding="utf-8")
    (root / ".env").write_text(f"ANTHROPIC_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("rank0.pt.trace.json.gz", "trace"),
        ("session.db", "binary"),
        ("transcript.jsonl", "jsonl"),
        ("MB-manifest.json", "json"),
        ("server.log", "log"),
        ("prompt.md", "text"),
        ("baseline_config.with_envs.yaml", "config"),
        ("README", "other"),
    ],
)
def test_classify(name, kind):
    assert artifacts.classify(name) == kind


def test_index_never_lists_env_files(session_dir):
    (session_dir / ".env").write_text("A=1", encoding="utf-8")
    (session_dir / "MB-logs").mkdir()
    (session_dir / "MB-logs" / ".env.local").write_text("A=1", encoding="utf-8")
    env_dir = session_dir / ".envs"
    env_dir.mkdir()
    (env_dir / "x.txt").write_text("A=1", encoding="utf-8")
    paths = [r["path"] for r in artifacts.index(session_dir)]
    assert paths and not any(".env" in p for p in paths)


def test_view_modes(session_dir):
    j = artifacts.view(session_dir, "doc.json")
    assert j["mode"] == "json" and j["data"]["api_key"] == "<redacted>"
    (session_dir / "big.log").write_text("x" * 10 + f"\n{FAKE_KEY}\n", encoding="utf-8")
    t = artifacts.view(session_dir, "big.log")
    assert t["mode"] == "text" and FAKE_KEY not in t["text"] and not t["truncated"]
    (session_dir / "r.pt.trace.json.gz").write_bytes(b"\x1f\x8b")
    assert artifacts.view(session_dir, "r.pt.trace.json.gz")["mode"] == "meta"
    (session_dir / "bad.json").write_text("{nope", encoding="utf-8")
    assert artifacts.view(session_dir, "bad.json")["mode"] == "text"


def test_view_jsonl_pages_and_redacts(session_dir):
    lines = [f'{{"n": {i}, "api_key": "k{i}"}}' for i in range(7)] + ["torn"]
    (session_dir / "t.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    page = artifacts.view(session_dir, "t.jsonl", offset=5, limit=10)
    assert page["total"] == 8 and page["offset"] == 5
    assert [r.get("n") for r in page["rows"]] == [5, 6, None]
    assert page["rows"][0]["api_key"] == "<redacted>"
    assert "_unparsed" in page["rows"][2]


def test_view_refuses_escape_and_missing(session_dir):
    with pytest.raises(PermissionError):
        artifacts.view(session_dir, "../x")
    with pytest.raises(FileNotFoundError):
        artifacts.view(session_dir, "nope.txt")


def test_diff_rows_and_identical(session_dir):
    (session_dir / "a.yaml").write_text("tp: 4\nenv:\n  A: '1'\n", encoding="utf-8")
    (session_dir / "b.yaml").write_text("tp: 4\nenv:\n  A: '2'\n  B: x\n", encoding="utf-8")
    out = artifacts.diff(session_dir, "a.yaml", "b.yaml")
    tags = [r[0] for r in out["rows"]]
    assert tags[0] == "hunk" and "replace" in tags and not out["identical"]
    assert ["replace", 3, "  A: '1'", 3, "  A: '2'"] in out["rows"]
    assert any(r[0] == "replace" and r[1] is None and r[4] == "  B: x" for r in out["rows"])
    assert artifacts.diff(session_dir, "a.yaml", "a.yaml")["identical"]


def test_diff_refuses_binary_and_env(session_dir):
    (session_dir / "x.db").write_bytes(b"\0")
    with pytest.raises(ValueError):
        artifacts.diff(session_dir, "x.db", "doc.json")
    with pytest.raises(PermissionError):
        artifacts.diff(session_dir, ".env", "doc.json")


def test_index_marks_large_subtrees_as_bulk(session_dir, monkeypatch):
    monkeypatch.setattr(artifacts, "BULK_MIN_FILES", 3)
    for i in range(5):
        (session_dir / "MB-toolbox" / "tests" / "r1").mkdir(parents=True, exist_ok=True)
        (session_dir / "MB-toolbox" / "tests" / "r1" / f"round{i}.json").write_text("{}")
    (session_dir / "MB-toolbox" / "stack-identity.json").write_text("{}")
    by_path = {a["path"]: a for a in artifacts.index(session_dir)}
    # The first segment is never the root, so MB-toolbox/tests (not MB-toolbox) is the tree.
    assert by_path["MB-toolbox/tests/r1/round0.json"]["bulk"] == "MB-toolbox/tests"
    assert "bulk" not in by_path["MB-toolbox/stack-identity.json"]


def test_a_bare_repository_and_a_checkout_are_each_one_entry_and_are_not_walked_so_the_report_stays_listed(
    ran_session, tmp_path, monkeypatch
):
    session = copy_of(ran_session, tmp_path)
    layout = SessionLayout(session)
    worktree = layout.branch_dir("b99") / "worktree"
    (worktree / "src").mkdir(parents=True)
    (worktree / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    for i in range(50):
        (worktree / "src" / f"m{i}.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(artifacts, "MAX_FILES", len(artifacts.index(ran_session)) + 10)

    listed = artifacts.index(session)

    repositories = sorted(a["path"] for a in listed if a["type"] == "repository")
    assert repositories == sorted(p.relative_to(session).as_posix() for p in (layout.repo, worktree))
    assert not any(a["path"].startswith(f"{repo}/") for repo in repositories for a in listed)
    assert layout.report.relative_to(session).as_posix() in {a["path"] for a in listed} and not listed.truncated


def test_index_says_when_it_stops_at_the_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "MAX_FILES", 3)
    session = tmp_path / "session"
    session.mkdir()
    for i in range(3):
        (session / f"f{i}.txt").write_text("x", encoding="utf-8")
    full = artifacts.index(session)
    assert len(full) == 3 and not full.truncated
    (session / "f3.txt").write_text("x", encoding="utf-8")
    cut = artifacts.index(session)
    assert [a["path"] for a in cut] == ["f0.txt", "f1.txt", "f2.txt"] and cut.truncated


def test_a_text_window_never_starts_or_ends_inside_a_secret(session_dir):
    body = f"key {FAKE_KEY}\nHF_TOKEN=hfvalue123456\nAuthorization: Bearer abcdefgh12345678\nlast line\n"
    (session_dir / "log.txt").write_text(body, encoding="utf-8")
    for offset in range(len(body) + 1):
        out = artifacts.view(session_dir, "log.txt", offset=offset)
        assert not any(frag in out["text"] for frag in ("xxxxx", "hfvalue", "abcdefgh")), offset
        assert out["start"] <= offset and (out["start"] == 0 or body[out["start"] - 1] == "\n"), offset


def test_a_line_longer_than_the_window_is_refused_not_cut(session_dir, monkeypatch):
    monkeypatch.setattr(artifacts, "MAX_TEXT_BYTES", 64)
    (session_dir / "long.log").write_text("short\n" + "k" * 200 + "\ntail\n", encoding="utf-8")
    for offset in (None, 10, 100):
        out = artifacts.view(session_dir, "long.log", offset=offset)
        assert "k" not in out["text"] and "longer than" in out["note"], offset
    assert artifacts.view(session_dir, "long.log", offset=207)["text"] == "tail\n"


@pytest.mark.parametrize("name", ["c.json", "c.jsonl"])
@pytest.mark.parametrize("mode", ["text", "json", "jsonl", "meta"])
def test_a_json_file_is_masked_by_key_whatever_mode_the_client_asks(session_dir, name, mode):
    (session_dir / name).write_text('{"credentials": "CREDVALUE", "Authorization": "AUTHVALUE"}\n', encoding="utf-8")
    shown = json.dumps(artifacts.view(session_dir, name, mode=mode))
    assert "CREDVALUE" not in shown and "AUTHVALUE" not in shown


def test_an_unknown_mode_is_refused(session_dir):
    with pytest.raises(ValueError, match="bogus"):
        artifacts.view(session_dir, "doc.json", mode="bogus")


def test_diff_refuses_files_with_too_many_lines(session_dir):
    (session_dir / "a.txt").write_text("x\n" * 16000, encoding="utf-8")
    (session_dir / "b.txt").write_text("x\n" * 15999 + "y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lines"):
        artifacts.diff(session_dir, "a.txt", "b.txt")


def test_a_torn_json_file_shown_as_text_is_masked_by_key(session_dir):
    (session_dir / "torn.json").write_text('{"credentials": "CREDVALUE", "x": ', encoding="utf-8")
    out = artifacts.view(session_dir, "torn.json")
    assert out["mode"] == "text" and "CREDVALUE" not in out["text"]


_STRUCTURED_SECRETS = {
    "ANTHROPIC_CUSTOM_HEADERS": {"X-Gateway-Auth": "gw-HEADERVALUE"},
    "credentials": ["LISTVALUE1", "LISTVALUE2"],
    "db_password": "31415926535",
}


@pytest.mark.parametrize("name", ["c.json", "c.jsonl"])
def test_a_diff_of_structured_files_masks_by_key(session_dir, name):
    for side, n in (("a", 1), ("b", 2)):
        (session_dir / f"{side}_{name}").write_text(
            json.dumps({**_STRUCTURED_SECRETS, "n": n}) + "\n", encoding="utf-8"
        )
    out = artifacts.diff(session_dir, f"a_{name}", f"b_{name}", context=10)
    shown = json.dumps(out)
    assert not out["identical"] and "<redacted>" in shown
    assert not any(v in shown for v in ("HEADERVALUE", "LISTVALUE", "31415926535")), shown


def _process_log_line(n: int) -> str:
    """A specialist's process.log line: a tool result whose credentials sit behind JSON escaping (an escaped line
    break before an assignment, escaped quotes around a keyed value)."""
    result = f'step {n}\nLLM_GATEWAY_KEY=GATEWAYVALUE\n{{"api_key": "KEYEDVALUE"}}\nAuthorization: Basic BASICVALUE01\n'
    return json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": result}]}}) + "\n"


def test_json_lines_in_a_log_are_masked_by_key_in_the_viewer_and_the_diff(session_dir):
    for side, n in (("a", 1), ("b", 2)):
        (session_dir / f"{side}_process.log").write_text(f"plain start {n}\n" + _process_log_line(n), encoding="utf-8")
    viewed = artifacts.view(session_dir, "a_process.log")["text"]
    diffed = json.dumps(artifacts.diff(session_dir, "a_process.log", "b_process.log", context=10))
    for shown in (viewed, diffed):
        assert "step " in shown and "plain start" in shown
        assert not any(v in shown for v in ("GATEWAYVALUE", "KEYEDVALUE", "BASICVALUE01")), shown


def test_a_diff_of_repeated_lines_is_bounded(session_dir):
    alternating = ["x" if i % 2 else "y" for i in range(artifacts.MAX_DIFF_LINES)]
    (session_dir / "a.txt").write_text("\n".join(alternating) + "\n", encoding="utf-8")
    (session_dir / "b.txt").write_text("\n".join(sorted(alternating)) + "\n", encoding="utf-8")
    started = time.monotonic()
    out = artifacts.diff(session_dir, "a.txt", "b.txt")
    assert time.monotonic() - started < 2.0
    assert not out["identical"]
