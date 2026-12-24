# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Check client configuration and the MCP stdio boundary without a GPU or client install."""

import io
import json
import os
import sys
from pathlib import Path

import pytest

import mcp_client as mcp

_WINDOWS = "hyperloom-windows"
_ADAPTER = "--windows-adapter"
_CHECK = "--check"
_VERIFY = "--verify"
_SERVERS = "mcpServers"
_PRIVATE = "private-test-value"
_CLIENTS = ("workbuddy", "codebuddy")
_LAUNCHER = "start.py"
_ENCODING = "utf-8"


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    directory = tmp_path / "Example \u6d4b\u8bd5"
    directory.mkdir()
    (directory / _LAUNCHER).write_text("raise SystemExit(9)", encoding=_ENCODING)
    return directory


def test_monitor_preview(capsys):
    assert mcp.main(["--pr-monitor"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        _SERVERS: {
            "kernelforge-pr-monitor": {
                "command": sys.executable,
                "args": ["-I", "-B", "-X", "utf8", "-m", "kernelforge.knowledge.pr_knowledge.mcp_server"],
            }
        }
    }


@pytest.mark.parametrize("client", _CLIENTS)
def test_preview_and_compare_preserve_existing_settings(adapter, client, capsys):
    command = [_ADAPTER, str(adapter)]
    assert mcp.main(command) == 0
    entry = json.loads(capsys.readouterr().out)[_SERVERS][_WINDOWS]
    assert entry == {
        "command": sys.executable,
        "args": ["-I", "-B", "-X", "utf8", str((adapter / _LAUNCHER).resolve()), "mcp"],
    }
    if client == "workbuddy":
        entry["type"] = "stdio"
    cfg = Path.home() / f".{client}" / "mcp.json"
    assert not cfg.exists()
    cfg.parent.mkdir()
    data = {_SERVERS: {_WINDOWS: entry, "other": {"token": _PRIVATE}}}
    original = json.dumps(data).encode("utf-8-sig")
    cfg.write_bytes(original)
    assert mcp.main([*command, _CHECK, client]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == {"client_checked": client, "server": _WINDOWS, "catalog_verified": False}
    assert not err
    assert cfg.read_bytes() == original


@pytest.mark.parametrize(
    "override", [{"command": _PRIVATE}, {"args": []}, {"env": {"KEY": _PRIVATE}}, {"type": "http"}]
)
def test_mismatch_is_private_and_stops_launch(adapter, override, monkeypatch, capsys):
    entry = mcp.windows_adapter(adapter).entry()
    cfg = Path.home() / ".codebuddy" / "mcp.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps({_SERVERS: {_WINDOWS: {**entry, **override}}}), encoding=_ENCODING)
    monkeypatch.setattr(mcp, "verify", lambda server: pytest.fail("started a mismatched server"))
    assert mcp.main([_ADAPTER, str(adapter), _CHECK, "codebuddy", _VERIFY]) == 1
    out, err = capsys.readouterr()
    assert not out and err and _PRIVATE not in err


@pytest.mark.parametrize("raw", [b"[]", b'{"mcpServers":null}', b'{"k":1,"k":2}', b"\xff", b"{"])
def test_invalid_settings(tmp_path, raw):
    cfg = tmp_path / "bad.json"
    cfg.write_bytes(raw)
    with pytest.raises(ValueError):
        mcp.check_entry(mcp.monitor(), cfg)


@pytest.mark.parametrize("bad_path", ["relative", "//server/share/path"])
def test_nonlocal_or_relative_adapter_is_rejected(bad_path):
    with pytest.raises(ValueError, match="absolute local"):
        mcp.windows_adapter(Path(bad_path))


def test_missing_adapter(tmp_path):
    with pytest.raises(ValueError, match="regular start.py"):
        mcp.windows_adapter(tmp_path)


def test_oversized_settings(tmp_path, monkeypatch):
    cfg = tmp_path / "large.json"
    cfg.write_bytes(b" " * 100)
    monkeypatch.setattr(mcp, "_MAX_LINE", 64)
    with pytest.raises(ValueError, match="exceed"):
        mcp.check_entry(mcp.monitor(), cfg)


def test_reject_redirected_adapter_before_following_path(adapter, monkeypatch):
    original = Path.lstat

    def lstat(path):
        if path == adapter:
            return os.stat_result((0o120777, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        if path.parent == adapter:
            pytest.fail("traversed a symlink")
        return original(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="symlink"):
        mcp.windows_adapter(adapter)


# A separate child enforces the handshake order and rejects any subsequent tool call.
_SERVER = """
import json, sys
assert sys.argv[1:] == ["mcp"] and sys.flags.isolated
def reply(i, body):
    print(json.dumps({"jsonrpc": "2.0", "id": i, "result": body}), flush=True)
hello = json.loads(input())
assert hello["method"] == "initialize" and hello["params"]["protocolVersion"] == "2025-06-18"
reply(hello["id"], {"serverInfo": {"name": "hyperloom-windows", "version": "1"},
      "protocolVersion": "2025-06-18", "capabilities": {"tools": {}}})
ready = json.loads(input())
assert ready["method"] == "notifications/initialized" and "id" not in ready
query = json.loads(input())
assert query["method"] == "tools/list"
names = ["probe", "plan", "start", "list", "inspect", "cancel"]
reply(query["id"], {"tools": [{"name": "hyperloom_" + n, "inputSchema": {"type": "object"}} for n in names]})
assert not sys.stdin.read()
"""


def test_real_stdio_catalog_only(adapter, capsys):
    (adapter / _LAUNCHER).write_text(_SERVER, encoding=_ENCODING)
    assert mcp.main([_ADAPTER, str(adapter), _VERIFY]) == 0
    assert json.loads(capsys.readouterr().out)["catalog_verified"] is True


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (_WINDOWS, _PRIVATE),
        ('"version": "1"', '"missing": "1"'),
        ('"inputSchema"', '"missing"'),
        ('"type": "object"', '"type": "string"'),
        ('"protocolVersion": "2025-06-18"', '"protocolVersion": "other"'),
        ('"tools": {}', '"missing": {}'),
        ('"cancel"', '"plan"'),
        ('"cancel"', '"cancel", "extra"'),
        ('query["id"]', "99"),
        ("assert not sys.stdin.read()", "sys.exit(7)"),
    ],
)
def test_unexpected_server_responses(adapter, old, new, capsys):
    (adapter / _LAUNCHER).write_text(_SERVER.replace(old, new), encoding=_ENCODING)
    assert mcp.main([_ADAPTER, str(adapter), _VERIFY]) == 1
    out, err = capsys.readouterr()
    assert not out and err and _PRIVATE not in err


@pytest.mark.parametrize("line", [b"{}", b"{}\n", b'{"jsonrpc":"2.0","error":{}}\n', b"x" * 80 + b"\n"])
def test_bad_frames(line, monkeypatch):
    monkeypatch.setattr(mcp, "_MAX_LINE", 60)
    with pytest.raises(ValueError):
        mcp._receive(io.BytesIO(line), 1)


def test_stalled_server_is_terminated(adapter, monkeypatch, capsys):
    monkeypatch.setattr(mcp, "_TIMEOUT", 0.3)
    (adapter / _LAUNCHER).write_text("import time; time.sleep(60)", encoding=_ENCODING)
    assert mcp.main([_ADAPTER, str(adapter), _VERIFY]) == 1
    assert "timed out" in capsys.readouterr().err
