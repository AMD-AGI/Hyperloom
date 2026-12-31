# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from hyperloom.cli.options import build_parser
from hyperloom.inspector import cli, server
from hyperloom.inspector.cli import resolve_session_dir
from hyperloom.inspector.server import InspectorServer
from hyperloom.session import environment
from hyperloom.session.environment import EnvironmentIncomplete
from hyperloom.session.layout import SessionLayout
from hyperloom.specialist.backends import SingleCall


def _session(path: Path, written: float) -> Path:
    path.mkdir(parents=True)
    manifest = SessionLayout(path).manifest
    manifest.write_text("{}", encoding="utf-8")
    os.utime(manifest, (written, written))
    return path


def test_a_run_session_is_found_by_its_manifest_at_or_below_the_directory_given(ran_session):
    workspace = ran_session.parent.parent
    assert resolve_session_dir(ran_session) == ran_session
    assert resolve_session_dir(ran_session.parent) == resolve_session_dir(workspace) == ran_session


def test_the_session_whose_manifest_was_written_last_is_used(tmp_path):
    _session(tmp_path / "model" / "MB-old", 1000)
    newer = _session(tmp_path / "model" / "MB-new", 2000)
    _session(tmp_path / "model" / ".hidden" / "MB-x", 3000)
    (tmp_path / "model" / "MB-started").mkdir()
    assert resolve_session_dir(tmp_path) == newer


def test_no_session_is_an_error_naming_the_manifest(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="MB-manifest.json"):
        resolve_session_dir(tmp_path / "empty")
    with pytest.raises(FileNotFoundError):
        resolve_session_dir(tmp_path / "missing")


def _inspect(session: Path, *flags: str) -> argparse.Namespace:
    return build_parser().parse_args(["inspect", "--session-dir", str(session), "--port", "0", *flags])


@pytest.mark.parametrize(
    ("piece", "failure"),
    [
        ("load_operator_env", EnvironmentIncomplete("the kernel-agent env file /x/env is refused")),
        ("single_call", ValueError("HYPERLOOM_AGENT_BACKEND names no backend")),
    ],
)
def test_narrate_with_an_incomplete_environment_ends_with_its_reason_before_anything_is_served(
    ran_session, monkeypatch, capsys, piece, failure
):
    def refuse(*_args):
        raise failure

    monkeypatch.setattr(environment, "load_operator_env", lambda: None)
    monkeypatch.setattr(environment, piece, refuse)
    monkeypatch.setattr(server, "serve", lambda *_args: pytest.fail("served"))

    assert cli.main(_inspect(ran_session, "--narrate")) == 1
    assert capsys.readouterr().err == f"inspect: cannot narrate, {failure}\n"


def test_narrate_fills_the_environment_then_serves_a_narrator_on_the_runs_model(ran_session, monkeypatch, capsys):
    steps: list[str] = []
    served: list[dict] = []

    def answer_once(httpd: InspectorServer, poll_interval: float = 0.5) -> None:
        threading.Thread(target=ThreadingHTTPServer.serve_forever, args=(httpd, 0.05), daemon=True).start()
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
        conn.request("GET", "/api/narrator", headers={"Host": "127.0.0.1"})
        served.append(json.loads(conn.getresponse().read()))
        conn.close()
        httpd.shutdown()

    def fill() -> None:
        monkeypatch.setenv("INSPECT_TEST_FILLED", "by the loader")
        steps.append("load")

    def configure(env) -> SingleCall:
        steps.append(f"single_call on an environment filled {env.get('INSPECT_TEST_FILLED')}")
        return SingleCall("a-model")

    monkeypatch.setattr(environment, "load_operator_env", fill)
    monkeypatch.setattr(environment, "single_call", configure)
    monkeypatch.setattr(InspectorServer, "serve_forever", answer_once)

    assert cli.main(_inspect(ran_session, "--narrate")) == 0
    assert steps == ["load", "single_call on an environment filled by the loader"]
    assert [(s["available"], s["model"]) for s in served] == [(True, "a-model")]
    assert "Narrator: on, a-model\n" in capsys.readouterr().out


def _recording(env, read: set[str]) -> dict:
    """A copy of *env* that adds each name looked up in it to *read*."""

    class Reads(dict):
        def __getitem__(self, key):
            read.add(key)
            return super().__getitem__(key)

        def get(self, key, default=None):
            read.add(key)
            return super().get(key, default)

        def __contains__(self, key) -> bool:
            read.add(key)
            return super().__contains__(key)

    return Reads(env)


_LLM_SETTING = re.compile(r"^(ANTHROPIC|OPENAI|CLAUDE|CODEX|DEEPSEEK)_|AGENT_BACKEND")


def test_without_narrate_no_llm_setting_is_loaded_or_read_and_no_narrator_is_announced(
    ran_session, monkeypatch, capsys
):
    read: set[str] = set()
    monkeypatch.setattr(os, "environ", _recording(os.environ, read))
    monkeypatch.setattr(environment, "load_operator_env", lambda: pytest.fail("the operator's environment was loaded"))
    monkeypatch.setattr(environment, "single_call", lambda env: pytest.fail("an LLM was configured"))
    monkeypatch.setattr(InspectorServer, "serve_forever", lambda self, poll_interval=0.5: None)

    assert cli.main(_inspect(ran_session)) == 0
    assert "Narrator" not in capsys.readouterr().out
    # The PATH lookup of a shelled-out tool reads bytes names (b"PATH"); none of them names an LLM setting.
    assert sorted(name for name in read if isinstance(name, str) and _LLM_SETTING.search(name)) == []
