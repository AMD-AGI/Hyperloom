# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Specialists launched in a real bubblewrap sandbox, through the dispatcher and the agent runner: what the agent
reaches, how it is stopped, and how a sandbox that could not be set up reads."""

from __future__ import annotations

import asyncio
import http.server
import ipaddress
import json
import logging
import os
import socket
import sys
import subprocess
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterator

import pytest

from hyperloom_common.git_safety import app_git, recorded_admin_dir, trusted_admin_dir, worktree_head
from hyperloom_common.tests._bwrap_host import unavailable, usable_bwrap
from hyperloom.common import agent_isolation, confinement
from hyperloom.common.agent_isolation import BwrapIsolation, session_isolation_lines
from hyperloom.common.deadline import Deadline
from hyperloom_common.llm.llm_config import ANTHROPIC_CREDENTIAL_ENV_ORDER
from hyperloom_common.proctree import REAP_MARK_ENV
from hyperloom.agent_runtime import agent_runner, launch_env
from hyperloom.orchestrator.specialists import subprocess_ as ss
from hyperloom.agent_runtime.agent_runner import AgentConfigError, McpEndpoint
from hyperloom.agent_runtime.launch_env import (
    CLAUDE_LOGIN_REFUSAL,
    CLAUDE_LOGIN_UNCONFINED,
    LaunchPlace,
    SandboxedProcess,
    prepare_launch,
)
from hyperloom.orchestrator.specialists.subprocess_ import (
    SpecialistSubprocessConfig,
    SpecialistSubprocessDispatcher,
)
from hyperloom.agent_runtime.tests._agent_fixtures import (
    FORGES_ITS_GIT,
    TOKEN_ENV,
    make_runner,
    make_spec,
    wait_finished,
)
from hyperloom.orchestrator.specialists.worktrees import _setup_worktree, link_worktree
from hyperloom.orchestrator.specialists.subprocess_types import SpecialistSpawn
from hyperloom.orchestrator.tests._helpers import init_git_repo

pytestmark = pytest.mark.agent_isolation

#: Run in a specialist's sandbox: say ready, wait for the host's go, then name what each path reads as.
_LATER = r"""
import errno, json, sys
print("ready", flush=True)
sys.stdin.readline()
def outcome(path):
    try:
        return "ok:" + open(path).read()
    except OSError as exc:
        return errno.errorcode.get(exc.errno, str(exc.errno))
print(json.dumps({name: outcome(path) for name, path in json.loads(sys.argv[1]).items()}))
"""
_TRAPPED = """#!/bin/sh
trap 'echo stopped > "{out}"; exit 0' TERM
sleep 1000 &
wait
"""


def _script(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def sandboxed(monkeypatch: pytest.MonkeyPatch) -> BwrapIsolation:
    """Every specialist launch here goes through the host's real bubblewrap; the CLI's login is a token."""
    isolation = BwrapIsolation(usable_bwrap())
    monkeypatch.setattr(launch_env, "choose_agent_isolation", lambda **_kwargs: isolation)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "token-for-the-test")
    return isolation
























async def test_a_cancelled_sandboxed_cli_runs_its_own_stop_and_a_failed_setup_reads_as_that(
    tmp_path: Path, sandboxed: BwrapIsolation, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "w"
    cli = _script(tmp_path / "cli" / "bin" / "agent", _TRAPPED.format(out=workspace / "trapped"))
    runner = make_runner(tmp_path / "session")
    handle = await runner.launch(make_spec(workspace, argv=(str(cli),), env={"CLAUDE_CODE_OAUTH_TOKEN": "t"}))
    try:
        await asyncio.sleep(0.5)
        await runner.cancel(handle)
        status = await wait_finished(runner, handle)
        await runner.collect(handle)
    finally:
        await runner.cancel(handle)
    assert isinstance(handle.session.proc, SandboxedProcess)
    assert (workspace / "trapped").read_text(encoding="utf-8") == "stopped\n" and status.returncode == 0

    real = launch_env.prepare_launch
    gone = str(tmp_path / "gone")

    def prepare(*args: object) -> launch_env.PreparedLaunch:
        prepared = real(*args)
        prepared.policy = replace(prepared.policy, writable=(*prepared.policy.writable, gone))
        return prepared

    monkeypatch.setattr(agent_runner, "prepare_launch", prepare)
    failed = await runner.launch(make_spec(tmp_path / "w2", argv=(str(cli),), env={"CLAUDE_CODE_OAUTH_TOKEN": "t"}))
    status = await wait_finished(runner, failed)
    await runner.collect(failed)
    assert status.returncode is None and "sandbox could not be set up: bwrap: Can't find source path" in status.error




def test_a_login_the_app_replaces_or_makes_while_a_specialist_runs_is_not_shown_to_it(
    tmp_path: Path, sandboxed: BwrapIsolation, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The specialist's confinement as launches derive it: the app's Hugging Face cache (its default under the app's
    home, shown read-only) gets its token at the first login, and the references it reads hold a login file the app
    registered, which the app replaces by a rename. Neither, done while the specialist runs, shows inside; the model
    and the reference beside them do."""
    home, refs, workspace = tmp_path / "app-home", tmp_path / "refs", tmp_path / "ws"
    hf = home / ".cache" / "huggingface"
    model, doc, login = hf / "hub" / "model.txt", refs / "doc.txt", refs / "login.json"
    for path, text in ((model, "weights"), (doc, "reference"), (login, "SECRET-OLD")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    workspace.mkdir()
    registry = confinement.PrivatePaths()
    registry.add(login, "a login the app keeps beside the references")
    monkeypatch.setattr(confinement, "PRIVATE_PATHS", registry)
    monkeypatch.setenv("HOME", str(home))
    for name in ("HF_HOME", "HF_HUB_CACHE", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    paths = {"token": str(hf / "token"), "login": str(login), "model": str(model), "doc": str(doc)}
    argv = [sys.executable, "-I", "-S", "-c", _LATER, json.dumps(paths)]
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home)}
    prepared = prepare_launch(sandboxed, LaunchPlace(workspace, readable=(refs,)), argv, env)
    try:
        spawn = prepared.local(argv, env)
        with subprocess.Popen(
            spawn.argv,
            env=spawn.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **spawn.kwargs,
        ) as child:
            try:
                assert child.stdout is not None and child.stdout.readline().strip() == "ready"
                (hf / "token").write_text("SECRET-HF", encoding="utf-8")
                login.with_name("login.json.lock").write_text("SECRET-NEW", encoding="utf-8")
                login.with_name("login.json.lock").replace(login)
                out, err = child.communicate("go\n", timeout=60)
            finally:
                child.kill()
    finally:
        prepared.release()

    assert child.returncode == 0, err
    assert "SECRET" not in out + err
    assert json.loads(out) == {"token": "ENOENT", "login": "ENOENT", "model": "ok:weights", "doc": "ok:reference"}




def _host_address() -> str:
    """This host's address on its default route (a UDP connect sends nothing); unavailable on a host without one."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            found = probe.getsockname()[0]
        except OSError:
            found = "127.0.0.1"
    if ipaddress.ip_address(found).is_loopback:
        unavailable("this host has no address besides loopback to try its listeners at")
    return found


class _Recorded(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        server = self.server
        assert isinstance(server, _RecordingServer)
        server.seen.append(self.path)
        body = server.name.encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


class _RecordingServer(http.server.ThreadingHTTPServer):
    """An HTTP server on ``host`` answering a POST with its ``name`` and recording the paths it was asked."""

    def __init__(self, name: str, host: str) -> None:
        super().__init__((host, 0), _Recorded)
        self.name = name
        self.seen: list[str] = []


@pytest.fixture
def http_servers() -> Iterator[Callable[[str, str], _RecordingServer]]:
    """Start :class:`_RecordingServer` instances on this host; each is shut down after the test."""
    started: list[_RecordingServer] = []

    def start(name: str, host: str) -> _RecordingServer:
        server = _RecordingServer(name, host)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
        return server

    yield start
    for server in started:
        server.shutdown()
        server.server_close()




#: The stand-in codex CLI: it calls the MCP servers its runner configured, one on this host's loopback and one at the
#: host's address, which it reaches only through the proxy the sandbox names.
_CODEX_MCP = """#!{python} -I
import json, sys, urllib.request
sys.stdin.read()
def post(url):
    try:
        return urllib.request.urlopen(urllib.request.Request(url, data=b"{{}}"), timeout=20).read().decode()
    except Exception as exc:
        return type(exc).__name__
json.dump({{"near": post("{near}"), "far": post("{far}"), "unnamed": post("{unnamed}")}}, open("reach.json", "w"))
"""


async def test_a_codex_the_agent_runner_sandboxes_reaches_the_mcp_servers_it_configured_for_it(
    tmp_path: Path, sandboxed: BwrapIsolation, http_servers
) -> None:
    """codex has its MCP servers only in its private config.toml: the loopback one is relayed in at its port, the one
    at the host's address goes through the bridge's proxy, and a server the launch does not name is a 403."""
    host = _host_address()
    near, far, unnamed = http_servers("near", "127.0.0.1"), http_servers("far", host), http_servers("unnamed", host)
    near_url = f"http://127.0.0.1:{near.server_address[1]}/mcp"
    far_url = f"http://{host}:{far.server_address[1]}/mcp"
    unnamed_url = f"http://{host}:{unnamed.server_address[1]}/mcp"
    cli = _script(
        tmp_path / "cli" / "bin" / "codex",
        _CODEX_MCP.format(python=sys.executable, near=near_url, far=far_url, unnamed=unnamed_url),
    )
    servers = (McpEndpoint("near", near_url, TOKEN_ENV), McpEndpoint("far", far_url, TOKEN_ENV))
    runner = make_runner(tmp_path / "session")
    workspace = tmp_path / "w"

    spec = make_spec(workspace, argv=(str(cli), "exec", "--json", "-"), mcp_servers=servers, backend="codex")
    handle = await runner.launch(spec)
    status = await wait_finished(runner, handle, timeout=60.0)
    await runner.collect(handle)

    assert isinstance(handle.session.proc, SandboxedProcess)
    assert (status.returncode, status.error) == (0, ""), status
    assert "[mcp_servers.near]" in (workspace / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert json.loads((workspace / "reach.json").read_text(encoding="utf-8")) == {
        "near": "near",
        "far": "far",
        "unnamed": "HTTPError",
    }
    assert (near.seen, far.seen, unnamed.seen) == (["/mcp"], [far_url], [])
