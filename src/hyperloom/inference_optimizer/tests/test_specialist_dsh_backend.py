# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Specialist DeepSeek Harness (``dsh``) CLI integration."""

from __future__ import annotations

import argparse
import json
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from hyperloom_common.llm import llm_config
from hyperloom.common.deadline import Deadline

import hyperloom.orchestrator.specialists.dsh_launch as dsh_launch
import hyperloom.orchestrator.specialists.subprocess_ as sp
from hyperloom.orchestrator.specialists.subprocess_types import SpecialistSpawn
from hyperloom.inference_optimizer.trace.parse_dsh_session import parse_dsh_session_trace

SpecialistAgentUnavailableError = sp.SpecialistAgentUnavailableError
SpecialistSubprocessConfig = sp.SpecialistSubprocessConfig
SpecialistSubprocessDispatcher = sp.SpecialistSubprocessDispatcher

_PROVIDER_ENV_KEYS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL",
    "LLM_GATEWAY_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
)

_OPENAI_ENV: dict[str, str] = {
    "OPENAI_BASE_URL": "https://gateway.invalid/Unified/v1",
    "OPENAI_API_KEY": "openai-side-key",
}

_DONE_PAYLOAD: dict[str, object] = {
    "gap_canonical_id": "gap.test.example",
    "domain": "research_scout_specialist",
    "proposal_set": [],
    "patches_written": [],
    "summary": "fake dsh specialist run",
    "confidence": 0.5,
}


def _session_rows(*, depth: int, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One session log: the header row the harness writes first, then ``rows``."""
    return [{"type": "session", "version": 3, "id": f"session-{depth}", "delegationDepth": depth}, *rows]


def _assistant(step: int, content: list[dict[str, Any]], usage: dict[str, int]) -> dict[str, Any]:
    return {
        "type": "assistant/message",
        "data": {"turn": 1, "step": step, "message": {"role": "assistant", "content": content}, "usage": usage},
    }


# The records a real ``dsh --profile headless`` run wrote for one shell call and a reply, trimmed to the fields read.
_ROOT_SESSION: list[dict[str, Any]] = _session_rows(
    depth=0,
    rows=[
        _assistant(
            1,
            [{"type": "tool-call", "id": "call_1", "name": "bash", "arguments": '{"command": "echo hi > hello.txt"}'}],
            {
                "inputTokens": 6542,
                "outputTokens": 67,
                "totalTokens": 7377,
                "cacheReadTokens": 768,
                "cacheWriteTokens": 100,
            },
        ),
        {
            "type": "tool/call",
            "data": {"turn": 1, "step": 1, "callId": "call_1", "name": "bash", "arguments": '{"command": "echo hi"}'},
        },
        _assistant(
            2,
            [{"type": "text", "text": "DONE"}],
            {
                "inputTokens": 222,
                "outputTokens": 3,
                "totalTokens": 7393,
                "cacheReadTokens": 7168,
                "cacheWriteTokens": 20,
                "reasoningTokens": 0,
            },
        ),
        {"type": "turn/end", "data": {"turn": 1, "reason": {"kind": "completed"}}},
    ],
)

# A subagent the root spawned: its spend and calls are the task's, its reply is not.
_CHILD_SESSION: list[dict[str, Any]] = _session_rows(
    depth=1,
    rows=[
        {
            "type": "tool/call",
            "data": {"turn": 1, "step": 1, "callId": "call_c", "name": "web_search", "arguments": '{"query": "x"}'},
        },
        _assistant(1, [{"type": "text", "text": "child reply"}], {"inputTokens": 10, "outputTokens": 5}),
    ],
)


def _write_session_log(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write ``rows`` one JSON line each, the way the harness appends its log as it runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class _PatchLoader(yaml.SafeLoader):
    """Reads a dsh patch; the ``!!js`` expressions the harness evaluates stay as ``("js", source)``."""


_PatchLoader.add_multi_constructor(
    "tag:yaml.org,2002:js", lambda loader, _suffix, node: ("js", loader.construct_scalar(node))
)


def _patch_rows(text: str) -> dict[str, dict[str, Any]]:
    """The patch's rows by id; the ``insert`` rows of the MCP clients are listed under their own ids."""
    rows: dict[str, dict[str, Any]] = {}
    for row in yaml.load(text, Loader=_PatchLoader):
        for inserted in row.get("insert", []):
            rows[inserted["id"]] = inserted
        if "id" in row:
            rows[row["id"]] = row
    return rows


def _gateway_model(patch: str) -> dict[str, Any]:
    """The single model entry the patch declares on the gateway route."""
    (model,) = _patch_rows(patch)["llm-pi-ai"]["config"]["providers"]["gateway"]["models"]
    return model


def _pin_provider_env(monkeypatch: pytest.MonkeyPatch, shape: dict[str, str]) -> None:
    for key in _PROVIDER_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in shape.items():
        monkeypatch.setenv(key, value)


def _select_deepseek(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(llm_config.AGENT_BACKEND_ENV, llm_config.AGENT_BACKEND_DEEPSEEK)
    monkeypatch.setattr(llm_config, "deepseek_harness_sdk_installed", lambda: True)


_FAKE_DSH = """#!{python}
import json, os, sys
from pathlib import Path

home = Path(os.environ["DSH_HOME"])
patch = sys.argv[sys.argv.index("--patch") + 1]
record = {{
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "env": {{k: os.environ.get(k) for k in (
        "DSH_HOME", "DSH_PERMISSION_MODE", "DSH_TELEMETRY_MODE", "DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY",
    )}},
    "instructions": (home / "AGENTS.md").read_text(encoding="utf-8"),
    "patch": Path(patch).read_text(encoding="utf-8"),
}}
(home.parent / "fake_dsh_record.json").write_text(json.dumps(record), encoding="utf-8")
(home / "profiles" / "headless" / "node_modules").mkdir(parents=True, exist_ok=True)
for rel, rows in {sessions}:
    target = home / "sessions" / rel / "session.v3.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row) + "\\n" for row in rows), encoding="utf-8")
if {write_done}:
    Path(os.getcwd(), "specialist_done.json").write_text(json.dumps({done}), encoding="utf-8")
print("DONE")
sys.exit({exit_code})
"""


def _fake_dsh(
    tmp_path: Path,
    *,
    sessions: list[tuple[str, list[dict[str, Any]]]],
    write_done: bool = True,
    exit_code: int = 0,
) -> Path:
    path = tmp_path / "bin" / "dsh"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _FAKE_DSH.format(
            python=sys.executable,
            sessions=repr(sessions),
            write_done=write_done,
            done=repr(_DONE_PAYLOAD),
            exit_code=exit_code,
        ),
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


async def _run(dispatcher: Any, tmp_path: Path, **overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "task_id": "t-dsh",
        "workspace": tmp_path / "workspace",
        "worktree": None,
        "worktree_base": None,
        "system_prompt": "be a research scout",
        "user_prompt": "find the gap",
        "disallowed_tools": frozenset({"KillShell"}),
        "deadline": Deadline.after(60.0),
    }
    kwargs.update(overrides)
    return await dispatcher.run(SpecialistSpawn(**kwargs))


def _dispatcher(dsh: Path | str, **config: Any) -> Any:
    return SpecialistSubprocessDispatcher(
        SpecialistSubprocessConfig(
            agent_backend=llm_config.AGENT_BACKEND_DEEPSEEK,
            dsh_executable=str(dsh),
            model=config.pop("model", "deepseek-v4-flash"),
            poll_interval_seconds=0.05,
            **config,
        )
    )


@pytest.mark.asyncio
async def test_a_deepseek_selection_runs_the_specialist_on_the_dsh_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting the harness spawns ``dsh`` headless and harvests its session log like the other CLIs."""
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    dsh = _fake_dsh(
        tmp_path,
        sessions=[("ws/session-0", _ROOT_SESSION), ("ws/session-1", _CHILD_SESSION)],
    )

    result = await _run(_dispatcher(dsh), tmp_path)

    workspace = tmp_path / "workspace"
    assert result.exit_code == 0, f"error={result.error!r} log={Path(result.process_log_path).read_text()!r}"
    assert result.done_payload is not None
    assert result.done_payload["summary"] == "fake dsh specialist run"

    record = json.loads((workspace / "fake_dsh_record.json").read_text(encoding="utf-8"))
    patch_flag = record["argv"].index("--patch")
    assert record["argv"][:patch_flag] == ["--profile", "headless"]
    # The launcher consumes one ``--`` and the headless app the other, so the task reaches the model verbatim.
    assert record["argv"][patch_flag + 2 :] == ["--", "--", "find the gap"]
    assert record["cwd"] == str(workspace)
    assert record["instructions"] == "be a research scout"
    assert record["env"] == {
        "DSH_HOME": str(workspace / ".dsh"),
        "DSH_PERMISSION_MODE": "danger-full-access",
        "DSH_TELEMETRY_MODE": "DISABLED",
        "DEEPSEEK_BASE_URL": _OPENAI_ENV["OPENAI_BASE_URL"],
        "DEEPSEEK_API_KEY": _OPENAI_ENV["OPENAI_API_KEY"],
    }
    rows = _patch_rows(record["patch"])
    assert rows["agent-default-model"]["config"] == {"provider": "gateway", "model": "deepseek-v4-flash"}
    assert rows["session-title-llm"]["disabled"] is True
    assert rows["session-persistence-jsonl"]["config"]["compression"] == "none"
    assert rows["compaction-basic"]["config"] == {"thresholdRatio": 0.25}

    trace = result.trace
    assert trace.usage == {
        "input_tokens": 6542 + 222 + 10,
        "output_tokens": 67 + 3 + 5,
        "cache_creation_input_tokens": 100 + 20,
        "cache_read_input_tokens": 768 + 7168,
        "reasoning_output_tokens": 0,
    }
    assert trace.response == "DONE"
    assert [call["tool"] for call in trace.tool_calls] == ["Bash", "WebSearch"]
    assert len(trace.turn_usages) == 3
    # The profile tree dsh materializes per DSH_HOME is megabytes per task; the session logs stay.
    assert not (workspace / ".dsh" / "profiles").exists()
    assert (workspace / ".dsh" / "sessions").is_dir()


_SILENT_DSH = """#!{python}
import json, os, sys, time
from pathlib import Path

log = Path(os.environ["DSH_HOME"]) / "sessions" / "ws" / "session-0" / "session.v3.jsonl"
log.parent.mkdir(parents=True, exist_ok=True)
for step in range(6):
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({{"step": step}}) + "\\n")
    time.sleep(0.4)
Path(os.getcwd(), "specialist_done.json").write_text(json.dumps({done}), encoding="utf-8")
"""


@pytest.mark.asyncio
async def test_a_dsh_run_that_writes_only_its_session_log_is_not_reaped_as_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh prints only its final message, so its step records are the only sign it is working."""
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    dsh = tmp_path / "bin" / "dsh"
    dsh.parent.mkdir(parents=True)
    dsh.write_text(_SILENT_DSH.format(python=sys.executable, done=repr(_DONE_PAYLOAD)), encoding="utf-8")
    dsh.chmod(dsh.stat().st_mode | stat.S_IEXEC)

    result = await _run(_dispatcher(dsh, heartbeat_stale_seconds=1.0), tmp_path)

    assert result.error == "", result.error
    assert result.done_payload is not None


@pytest.mark.asyncio
async def test_a_failed_dsh_turn_reaches_the_task_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider failure the harness records on ``turn/end`` is the task's error, not a bare exit code."""
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    failed = _session_rows(
        depth=0,
        rows=[
            {
                "type": "turn/end",
                "data": {
                    "turn": 1,
                    "reason": {"kind": "error", "error": {"code": "provider", "message": "429 rate limited"}},
                },
            }
        ],
    )
    dsh = _fake_dsh(tmp_path, sessions=[("ws/session-0", failed)], write_done=False, exit_code=1)

    result = await _run(_dispatcher(dsh), tmp_path)

    assert result.done_payload is None
    assert "dsh: provider: 429 rate limited" in (result.error or "")


@pytest.mark.asyncio
async def test_a_user_prompt_beyond_the_argv_limit_fails_the_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``dsh`` headless reads its task only from argv, which the kernel caps per argument."""
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    monkeypatch.setattr(sp.subprocess, "Popen", lambda *_a, **_k: pytest.fail("an oversized task must not spawn"))

    result = await _run(_dispatcher(_fake_dsh(tmp_path, sessions=[])), tmp_path, user_prompt="x" * 131072)

    assert result.done_payload is None
    assert "unavailable" in (result.error or "")
    assert "argument" in (result.error or "")


@pytest.mark.asyncio
async def test_a_missing_dsh_cli_fails_the_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    monkeypatch.setattr(sp, "resolve_dsh_executable", lambda explicit="": "")
    monkeypatch.setattr(sp.subprocess, "Popen", lambda *_a, **_k: pytest.fail("no dsh means no spawn"))

    result = await _run(_dispatcher(""), tmp_path)

    assert result.done_payload is None
    assert "no dsh CLI found" in (result.error or "")


@pytest.mark.asyncio
async def test_an_unconfigured_gateway_fails_the_dsh_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_provider_env(monkeypatch, {})
    monkeypatch.setattr(sp.subprocess, "Popen", lambda *_a, **_k: pytest.fail("no gateway means no spawn"))

    result = await _run(_dispatcher(_fake_dsh(tmp_path, sessions=[])), tmp_path)

    assert result.done_payload is None
    assert "OPENAI_BASE_URL" in (result.error or "")


def test_mcp_servers_become_dsh_client_rows_without_their_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Claude-style MCP config the CLI generates is wired into dsh; secret values stay in the child env."""
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    mcp_config = tmp_path / "mcp.json"
    mcp_config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "pr_monitor": {
                        "type": "http",
                        "url": "http://pr-monitor.invalid/mcp",
                        "headers": {"Authorization": "Bearer ${PR_TOKEN}"},
                    },
                    "local": {"command": "/usr/bin/tool", "args": ["--serve"], "env": {"TOOL_KEY": "${TOOL_KEY}"}},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PR_TOKEN", "pr-secret")
    monkeypatch.setenv("TOOL_KEY", "tool-secret")
    request = dsh_launch.DshLaunchRequest(
        executable="/usr/bin/dsh",
        model="deepseek-v4-flash",
        mcp_config_path=str(mcp_config),
        workspace=tmp_path / "workspace",
        system_prompt="sys",
        user_prompt="usr",
    )

    launch = dsh_launch.build_dsh_launch(request, dict(_OPENAI_ENV))
    cmd, env_additions = launch.cmd, launch.env_additions

    patch = Path(cmd[cmd.index("--patch") + 1]).read_text(encoding="utf-8")
    assert "pr-secret" not in patch and "tool-secret" not in patch
    rows = _patch_rows(patch)
    http = rows["mcp-pr_monitor"]["config"]
    assert (http["transport"], http["url"]) == ("streamable-http", "http://pr-monitor.invalid/mcp")
    stdio = rows["mcp-local"]["config"]
    assert (stdio["transport"], stdio["command"], stdio["args"]) == ("stdio", "/usr/bin/tool", ["--serve"])
    private = {k: v for k, v in env_additions.items() if k.startswith("HYPERLOOM_DSH_MCP_ENV_")}
    assert sorted(private.values()) == ["Bearer pr-secret", "tool-secret"]
    (header_ref,) = http["headers"].values()
    (env_ref,) = stdio["env"].values()
    assert {header_ref[1], env_ref[1]} == {f"process.env.{name}" for name in private}


def _dsh_request(tmp_path: Path) -> dsh_launch.DshLaunchRequest:
    return dsh_launch.DshLaunchRequest(
        executable="/usr/bin/dsh",
        model="claude-opus-5.5",
        mcp_config_path=None,
        workspace=tmp_path / "workspace",
        system_prompt="sys",
        user_prompt="usr",
    )


@pytest.mark.parametrize(("raw", "cap"), [("64000", 64000), (None, None)])
def test_the_output_token_cap_reaches_the_dsh_specialist_patch(
    raw: str | None, cap: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A routed model whose output limit is below the harness default needs the cap on every request."""
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    if raw is None:
        monkeypatch.delenv("HYPERLOOM_DSH_MAX_TOKENS", raising=False)
    else:
        monkeypatch.setenv("HYPERLOOM_DSH_MAX_TOKENS", raw)

    launch = dsh_launch.build_dsh_launch(_dsh_request(tmp_path), dict(_OPENAI_ENV))

    patch = Path(launch.cmd[launch.cmd.index("--patch") + 1]).read_text(encoding="utf-8")
    assert _gateway_model(patch).get("maxTokens") == cap


def test_the_dsh_specialist_reaches_the_gateway_over_the_anthropic_messages_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gateway answers with ``redacted_thinking`` blocks; only the pi-ai adapter replays them."""
    _pin_provider_env(monkeypatch, _OPENAI_ENV)

    launch = dsh_launch.build_dsh_launch(_dsh_request(tmp_path), dict(_OPENAI_ENV))

    patch = Path(launch.cmd[launch.cmd.index("--patch") + 1]).read_text(encoding="utf-8")
    rows = _patch_rows(patch)
    assert rows["agent-default-model"]["config"] == {"provider": "gateway", "model": "claude-opus-5.5"}
    route = rows["llm-pi-ai"]["config"]["providers"]["gateway"]
    assert route["api"] == "anthropic-messages"
    # The Messages client appends /v1/messages itself, so the OpenAI-style /v1 suffix is dropped.
    assert route["baseURL"] == "https://gateway.invalid/Unified"
    assert route["apiKeyEnv"] == "DEEPSEEK_API_KEY"
    assert "openai-side-key" not in patch
    model = _gateway_model(patch)
    assert model["id"] == "claude-opus-5.5"
    assert {"low", "high", "max"} <= set(model["reasoningEfforts"])


@pytest.mark.parametrize("raw", ["0", "-5", "many"])
def test_an_invalid_output_token_cap_fails_the_dsh_task(
    raw: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    monkeypatch.setenv("HYPERLOOM_DSH_MAX_TOKENS", raw)

    with pytest.raises(SpecialistAgentUnavailableError, match="HYPERLOOM_DSH_MAX_TOKENS"):
        dsh_launch.build_dsh_launch(_dsh_request(tmp_path), dict(_OPENAI_ENV))


def _start_harness(
    tmp_path: Path, env: dict[str, str], *, model: str = "claude-opus-5.5", **launch: Any
) -> tuple[dict[str, Any], str]:
    """Start a harness runtime on a fake SDK, its launch naming ``launch`` beside the defaults; return what it was
    constructed with and its gateway route patch."""
    from hyperloom_common.llm import deepseek_session

    seen: dict[str, Any] = {}

    class _Harness:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

        def start(self) -> None:
            return None

    deepseek_session.start_harness(
        SimpleNamespace(DeepSeekHarness=_Harness),
        deepseek_session.HarnessLaunch(
            dsh_home=tmp_path / "home",
            cwd=tmp_path,
            model=model,
            reasoning_effort="high",
            env=env,
            request_timeout_sec=30.0,
            **launch,
        ),
    )
    route_patch = next(Path(p) for p in seen["patches"] if Path(p).name == "hyperloom-gateway-route.yml")
    return seen, route_patch.read_text(encoding="utf-8")


_GATEWAY = {"DEEPSEEK_BASE_URL": "https://gateway.invalid/Unified/v1", "DEEPSEEK_API_KEY": "gateway-key"}

# Rows of a LiteLLM-style ``/model/info`` table, trimmed to the fields read; the gateway serves sonnet from two
# deployments that report different limits.
_MODEL_TABLE: tuple[dict[str, Any], ...] = tuple(
    {"model_name": name, "model_info": info}
    for name, info in (
        ("claude-opus-5.5", {"max_input_tokens": 1_000_000, "max_output_tokens": 128_000}),
        ("claude-sonnet-5.5", {"max_input_tokens": 1_000_000, "max_output_tokens": 128_000}),
        ("claude-sonnet-5.5", {"max_input_tokens": 200_000, "max_output_tokens": 64_000}),
        ("glm-5.3-flash", {"max_input_tokens": None, "max_output_tokens": None}),
    )
)


@pytest.fixture
def gateway_reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Serve ``_MODEL_TABLE`` as the gateway's model table, with no window or cap stated; return the reads made."""
    from hyperloom_common.llm import deepseek_session

    monkeypatch.delenv("HYPERLOOM_DSH_CONTEXT_WINDOW", raising=False)
    monkeypatch.delenv("HYPERLOOM_DSH_MAX_TOKENS", raising=False)
    reads: list[tuple[str, str]] = []

    def _read(url: str, api_key: str) -> tuple[dict[str, Any], ...]:
        reads.append((url, api_key))
        return _MODEL_TABLE

    monkeypatch.setattr(deepseek_session, "_gateway_model_info", _read)
    return reads


def test_the_harness_runtime_is_routed_to_the_gateway_over_the_anthropic_messages_protocol(tmp_path: Path) -> None:
    seen, text = _start_harness(tmp_path, {**_GATEWAY, "HYPERLOOM_DSH_CONTEXT_WINDOW": "1000000"})

    assert seen["provider"] == "gateway"
    route = _patch_rows(text)["llm-pi-ai"]["config"]["providers"]["gateway"]
    assert route["api"] == "anthropic-messages"
    assert route["baseURL"] == "https://gateway.invalid/Unified"
    assert "gateway-key" not in text


def test_the_output_token_cap_rides_on_the_route_patch_only(tmp_path: Path) -> None:
    """The runtime caps a request at the route's ``maxTokens`` and ignores the SDK's ``max_tokens`` beside it."""
    seen, text = _start_harness(
        tmp_path, {**_GATEWAY, "HYPERLOOM_DSH_MAX_TOKENS": "64000", "HYPERLOOM_DSH_CONTEXT_WINDOW": "1000000"}
    )

    assert _gateway_model(text)["maxTokens"] == 64000
    assert "max_tokens" not in seen


def test_a_runtime_boots_the_profile_and_the_patches_its_launch_names_over_its_own_two(
    tmp_path: Path,
) -> None:
    env = {"DEEPSEEK_BASE_URL": "https://gateway.invalid/v1", "HYPERLOOM_DSH_CONTEXT_WINDOW": "1000000"}
    own = ["hyperloom-compaction.yml", "hyperloom-gateway-route.yml"]

    seen, _ = _start_harness(tmp_path, env)
    assert seen["profile"] == "sdk" and [Path(patch).name for patch in seen["patches"]] == own

    extra = tmp_path / "extra.yml"
    seen, _ = _start_harness(tmp_path, env, profile="sdk-minimal", patches=(extra,))
    assert seen["profile"] == "sdk-minimal"
    assert seen["patches"] == (*(str(tmp_path / "home" / name) for name in own), str(extra))


#: The gateway a conversation's runtime is started with, as the environment of its launcher names it, and the model's
#: window stated, so the gateway's model table is not read.
_SESSION_GATEWAY = {
    "OPENAI_BASE_URL": "https://gateway.invalid/v1",
    "OPENAI_API_KEY": "gateway-key",
    "HYPERLOOM_DSH_CONTEXT_WINDOW": "1000000",
}


def test_a_conversation_s_home_keeps_the_sessions_a_later_process_resumes(tmp_path: Path) -> None:
    home = tmp_path / "workspace" / ".dsh"
    kept = home / "sessions" / "ws" / "session-0" / "session.v4.jsonl"
    kept.parent.mkdir(parents=True)
    kept.write_text('{"type": "session"}\n', encoding="utf-8")
    request = dsh_launch.DshSessionHome(home, "deepseek-v4-flash", "be careful", disabled=("tool-ask-user",))

    boot = dsh_launch.prepare_session_home(request, {**_SESSION_GATEWAY, "HYPERLOOM_DSH_MAX_TOKENS": "64000"})

    assert kept.read_text(encoding="utf-8") == '{"type": "session"}\n' and boot.env_additions == {}
    assert (home / "AGENTS.md").read_text(encoding="utf-8") == "be careful"
    assert oct(home.stat().st_mode & 0o777) == "0o700" and oct(boot.patch.stat().st_mode & 0o777) == "0o600"
    text = boot.patch.read_text(encoding="utf-8")
    rows = _patch_rows(text)
    assert rows["session-persistence-jsonl"]["config"]["compression"] == "none"
    assert rows["agent-default-model"]["config"]["model"] == "deepseek-v4-flash"
    assert rows["agent-instructions"]["config"]["maxBytes"] > len("be careful")
    assert rows["tool-ask-user"]["disabled"] is True
    # The patch is laid over the runtime's own, so it declares the gateway route again, with the same cap.
    assert _gateway_model(text)["maxTokens"] == 64000
    with pytest.raises(SpecialistAgentUnavailableError, match="OPENAI_BASE_URL"):
        dsh_launch.prepare_session_home(request, {})


@pytest.mark.parametrize(("asked", "declared"), [("long", "long"), ("", None)])
def test_a_conversation_s_route_keeps_a_prompt_cached_for_as_long_as_its_home_asks(
    tmp_path: Path, asked: str, declared: str | None
) -> None:
    request = dsh_launch.DshSessionHome(tmp_path / ".dsh", "deepseek-v4-flash", cache_retention=asked)

    boot = dsh_launch.prepare_session_home(request, _SESSION_GATEWAY)

    route = _patch_rows(boot.patch.read_text(encoding="utf-8"))["llm-pi-ai"]["config"]["providers"]["gateway"]
    assert route.get("cacheRetention") == declared


def test_a_conversation_s_mcp_servers_read_their_headers_from_variables_only_the_runtime_sees(
    tmp_path: Path,
) -> None:
    server = {"type": "http", "url": "http://127.0.0.1:9/mcp", "headers": {"Authorization": "Bearer ${MCP_TOKEN}"}}
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"hyperloom": server}}), encoding="utf-8")
    request = dsh_launch.DshSessionHome(tmp_path / ".dsh", "deepseek-v4-flash", mcp_config_path=str(config))

    boot = dsh_launch.prepare_session_home(request, {**_SESSION_GATEWAY, "MCP_TOKEN": "s3cret"})

    text = boot.patch.read_text(encoding="utf-8")
    assert boot.env_additions == {"HYPERLOOM_DSH_MCP_ENV_0": "Bearer s3cret"} and "s3cret" not in text
    row = _patch_rows(text)["mcp-hyperloom"]
    assert (row["config"]["serverName"], row["config"]["url"]) == ("hyperloom", "http://127.0.0.1:9/mcp")
    with pytest.raises(SpecialistAgentUnavailableError, match="unset environment variable 'MCP_TOKEN'"):
        dsh_launch.prepare_session_home(request, _SESSION_GATEWAY)


def test_the_harness_route_declares_the_window_and_cap_the_gateway_reports_for_the_model(
    tmp_path: Path, gateway_reads: list[tuple[str, str]]
) -> None:
    """Compaction triggers on the declared window, so a 200K model must not be declared with 1M."""
    _, text = _start_harness(tmp_path, dict(_GATEWAY), model="claude-sonnet-5.5")

    model = _gateway_model(text)
    # The deployment that reports less wins.
    assert (model["contextWindow"], model["maxTokens"]) == (200_000, 64_000)
    assert gateway_reads == [("https://gateway.invalid/Unified/model/info", "gateway-key")]


def test_a_stated_window_and_cap_are_declared_without_reading_the_gateway(
    tmp_path: Path, gateway_reads: list[tuple[str, str]]
) -> None:
    _, text = _start_harness(
        tmp_path,
        {**_GATEWAY, "HYPERLOOM_DSH_CONTEXT_WINDOW": "300000", "HYPERLOOM_DSH_MAX_TOKENS": "32000"},
        model="glm-5.3-flash",
    )

    model = _gateway_model(text)
    assert (model["contextWindow"], model["maxTokens"]) == (300_000, 32_000)
    assert gateway_reads == []


def test_a_stated_cap_wins_over_the_cap_the_gateway_reports(
    tmp_path: Path, gateway_reads: list[tuple[str, str]]
) -> None:
    _, text = _start_harness(tmp_path, {**_GATEWAY, "HYPERLOOM_DSH_MAX_TOKENS": "32000"}, model="claude-sonnet-5.5")

    model = _gateway_model(text)
    assert (model["contextWindow"], model["maxTokens"]) == (200_000, 32_000)


@pytest.mark.parametrize("model", ["glm-5.3-flash", "not-served"])
def test_a_model_the_gateway_reports_no_window_for_refuses_the_harness(
    model: str, tmp_path: Path, gateway_reads: list[tuple[str, str]]
) -> None:
    from hyperloom_common.llm.deepseek_session import DeepSeekSessionUnavailableError

    with pytest.raises(DeepSeekSessionUnavailableError, match="no context window.*set HYPERLOOM_DSH_CONTEXT_WINDOW"):
        _start_harness(tmp_path, dict(_GATEWAY), model=model)


def test_an_unreadable_gateway_model_table_refuses_the_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom_common.llm import deepseek_session

    monkeypatch.delenv("HYPERLOOM_DSH_CONTEXT_WINDOW", raising=False)

    def _refuse(url: str, api_key: str) -> tuple[dict[str, Any], ...]:
        raise OSError("connection refused")

    monkeypatch.setattr(deepseek_session, "_gateway_model_info", _refuse)

    with pytest.raises(
        deepseek_session.DeepSeekSessionUnavailableError, match="connection refused; set HYPERLOOM_DSH_CONTEXT_WINDOW"
    ):
        _start_harness(tmp_path, dict(_GATEWAY))


@pytest.mark.parametrize("raw", ["0", "-5", "many"])
def test_an_invalid_stated_window_refuses_the_harness(raw: str, tmp_path: Path) -> None:
    from hyperloom_common.llm.deepseek_session import DeepSeekSessionUnavailableError

    with pytest.raises(
        DeepSeekSessionUnavailableError, match="HYPERLOOM_DSH_CONTEXT_WINDOW must be a positive integer"
    ):
        _start_harness(tmp_path, {**_GATEWAY, "HYPERLOOM_DSH_CONTEXT_WINDOW": raw})


def test_the_gateway_model_table_is_read_once_with_the_gateway_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every specialist launch resolves the window, so the table is fetched once per process, not per launch."""
    from hyperloom_common.llm import deepseek_session

    monkeypatch.delenv("HYPERLOOM_DSH_CONTEXT_WINDOW", raising=False)
    requests: list[Any] = []

    class _Response:
        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"data": list(_MODEL_TABLE)}).encode("utf-8")

    def _urlopen(request: Any, timeout: float) -> _Response:
        requests.append(request)
        return _Response()

    deepseek_session._gateway_model_info.cache_clear()
    monkeypatch.setattr(deepseek_session.urllib.request, "urlopen", _urlopen)
    try:
        first = deepseek_session.model_limits(_GATEWAY, "claude-opus-5.5")
        second = deepseek_session.model_limits(_GATEWAY, "claude-sonnet-5.5")
    finally:
        deepseek_session._gateway_model_info.cache_clear()

    assert (first.context_window, first.max_tokens) == (1_000_000, 128_000)
    assert (second.context_window, second.max_tokens) == (200_000, 64_000)
    (request,) = requests
    assert request.full_url == "https://gateway.invalid/Unified/model/info"
    assert request.get_header("Authorization") == "Bearer gateway-key"


def test_the_dsh_specialist_patch_declares_the_window_the_gateway_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway_reads: list[tuple[str, str]]
) -> None:
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    request = dsh_launch.DshLaunchRequest("/usr/bin/dsh", "claude-sonnet-5.5", None, tmp_path / "ws", "sys", "usr")

    launch = dsh_launch.build_dsh_launch(request, dict(_OPENAI_ENV))

    patch = Path(launch.cmd[launch.cmd.index("--patch") + 1]).read_text(encoding="utf-8")
    model = _gateway_model(patch)
    assert (model["contextWindow"], model["maxTokens"]) == (200_000, 64_000)
    assert gateway_reads == [("https://gateway.invalid/Unified/model/info", "openai-side-key")]


def test_a_dsh_specialist_on_a_model_the_gateway_reports_no_window_for_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway_reads: list[tuple[str, str]]
) -> None:
    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    request = dsh_launch.DshLaunchRequest("/usr/bin/dsh", "glm-5.3-flash", None, tmp_path / "ws", "sys", "usr")

    with pytest.raises(SpecialistAgentUnavailableError, match="HYPERLOOM_DSH_CONTEXT_WINDOW"):
        dsh_launch.build_dsh_launch(request, dict(_OPENAI_ENV))


def test_a_cut_off_dsh_session_log_still_yields_its_complete_records(tmp_path: Path) -> None:
    """A reaped run leaves a half-written final line; the records before it are still the run's."""
    home = tmp_path / ".dsh"
    log = home / "sessions" / "ws" / "session-0" / "session.v3.jsonl"
    _write_session_log(log, _ROOT_SESSION)
    with log.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "assistant/mess')

    trace = parse_dsh_session_trace(home)
    assert trace.usage is not None
    assert trace.usage["output_tokens"] == 67 + 3
    assert trace.response == "DONE"


@pytest.mark.parametrize("version", [3, 4, 5])
def test_a_session_log_of_any_schema_version_is_read(tmp_path: Path, version: int) -> None:
    """The harness names its log for its schema version; a newer harness must not read as zero spend."""
    home = tmp_path / ".dsh"
    _write_session_log(home / "sessions" / "ws" / "session-0" / f"session.v{version}.jsonl", _ROOT_SESSION)

    trace = parse_dsh_session_trace(home)
    assert trace.usage is not None
    assert trace.usage["output_tokens"] == 67 + 3
    assert trace.response == "DONE"


def test_a_session_left_in_two_schema_versions_is_counted_once(tmp_path: Path) -> None:
    home = tmp_path / ".dsh"
    session = home / "sessions" / "ws" / "session-0"
    _write_session_log(session / "session.v3.jsonl", _ROOT_SESSION)
    _write_session_log(session / "session.v4.jsonl", _ROOT_SESSION)

    trace = parse_dsh_session_trace(home)
    assert trace.usage is not None
    assert trace.usage["output_tokens"] == 67 + 3


def test_a_dsh_run_without_a_session_log_is_reported_not_read_as_zero_spend(tmp_path: Path) -> None:
    trace = parse_dsh_session_trace(tmp_path / ".dsh")
    assert trace.usage is None
    assert "no session log" in (trace.error or "")


def test_the_specialist_executor_pins_the_dsh_cli_for_a_deepseek_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The boot-time config names the harness, its CLI and the harness model together."""
    import hyperloom.orchestrator.specialists.runner as runner_mod
    from hyperloom.inference_optimizer.cli.executors import _build_specialist_executor

    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    _select_deepseek(monkeypatch)
    monkeypatch.setattr(sp, "resolve_dsh_executable", lambda explicit="": "/opt/venv/bin/dsh")
    captured: dict[str, Any] = {}

    class _Runner:
        def __init__(self, *, subprocess_config: Any, **_kwargs: Any) -> None:
            captured["config"] = subprocess_config

    monkeypatch.setattr(runner_mod, "SpecialistRunner", _Runner)
    args = argparse.Namespace(
        claude_model="claude-opus-4-6",
        codex_model="gpt-5.5",
        specialist_model=None,
        specialist_mcp_config=None,
    )

    _build_specialist_executor(args, session_dir=tmp_path, knowledge_plane=None)

    config = captured["config"]
    assert config.agent_backend == llm_config.AGENT_BACKEND_DEEPSEEK
    assert config.dsh_executable == "/opt/venv/bin/dsh"
    assert config.model == llm_config.resolve_forge_llm_model(llm_config.AGENT_BACKEND_DEEPSEEK)


def test_the_specialist_executor_refuses_to_start_without_a_dsh_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hyperloom.inference_optimizer.cli.executors import _build_specialist_executor

    _pin_provider_env(monkeypatch, _OPENAI_ENV)
    _select_deepseek(monkeypatch)
    monkeypatch.setattr(sp, "resolve_dsh_executable", lambda explicit="": "")
    args = argparse.Namespace(
        claude_model="claude-opus-4-6",
        codex_model="gpt-5.5",
        specialist_model=None,
        specialist_mcp_config=None,
    )

    with pytest.raises(RuntimeError, match="dsh"):
        _build_specialist_executor(args, session_dir=tmp_path, knowledge_plane=None)
