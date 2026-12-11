# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Specialist DeepSeek Harness (``dsh``) CLI integration."""

from __future__ import annotations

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

import hyperloom.agent_runtime.dsh_launch as dsh_launch
import hyperloom.orchestrator.specialists.subprocess_ as sp
from hyperloom.orchestrator.specialists.subprocess_types import SpecialistSpawn
from hyperloom.inference_optimizer.trace.parse_dsh_session import parse_dsh_session_trace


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




def _start_harness(tmp_path: Path, env: dict[str, str], **launch: Any) -> tuple[dict[str, Any], str]:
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
            model="claude-opus-5.5",
            reasoning_effort="high",
            env=env,
            request_timeout_sec=30.0,
            **launch,
        ),
    )
    route_patch = next(Path(p) for p in seen["patches"] if Path(p).name == "hyperloom-gateway-route.yml")
    return seen, route_patch.read_text(encoding="utf-8")


def test_the_harness_runtime_is_routed_to_the_gateway_over_the_anthropic_messages_protocol(tmp_path: Path) -> None:
    seen, text = _start_harness(
        tmp_path, {"DEEPSEEK_BASE_URL": "https://gateway.invalid/Unified/v1", "DEEPSEEK_API_KEY": "gateway-key"}
    )

    assert seen["provider"] == "gateway"
    route = _patch_rows(text)["llm-pi-ai"]["config"]["providers"]["gateway"]
    assert route["api"] == "anthropic-messages"
    assert route["baseURL"] == "https://gateway.invalid/Unified"
    assert "gateway-key" not in text


def test_the_output_token_cap_rides_on_the_route_patch_only(tmp_path: Path) -> None:
    """The runtime caps a request at the route's ``maxTokens`` and ignores the SDK's ``max_tokens`` beside it."""
    seen, text = _start_harness(
        tmp_path, {"HYPERLOOM_DSH_MAX_TOKENS": "64000", "DEEPSEEK_BASE_URL": "https://gateway.invalid/v1"}
    )

    assert _gateway_model(text)["maxTokens"] == 64000
    assert "max_tokens" not in seen


def test_a_runtime_boots_the_profile_and_the_patches_its_launch_names_over_its_own_two(
    tmp_path: Path,
) -> None:
    env = {"DEEPSEEK_BASE_URL": "https://gateway.invalid/v1"}
    own = ["hyperloom-compaction.yml", "hyperloom-gateway-route.yml"]

    seen, _ = _start_harness(tmp_path, env)
    assert seen["profile"] == "sdk" and [Path(patch).name for patch in seen["patches"]] == own

    extra = tmp_path / "extra.yml"
    seen, _ = _start_harness(tmp_path, env, profile="sdk-minimal", patches=(extra,))
    assert seen["profile"] == "sdk-minimal"
    assert seen["patches"] == (*(str(tmp_path / "home" / name) for name in own), str(extra))


#: The gateway a conversation's runtime is started with, as the environment of its launcher names it.
_SESSION_GATEWAY = {"OPENAI_BASE_URL": "https://gateway.invalid/v1", "OPENAI_API_KEY": "gateway-key"}




@pytest.mark.parametrize(("asked", "declared"), [("long", "long"), ("", None)])
def test_a_conversation_s_route_keeps_a_prompt_cached_for_as_long_as_its_home_asks(
    tmp_path: Path, asked: str, declared: str | None
) -> None:
    request = dsh_launch.DshSessionHome(tmp_path / ".dsh", "deepseek-v4-flash", cache_retention=asked)

    boot = dsh_launch.prepare_session_home(request, _SESSION_GATEWAY)

    route = _patch_rows(boot.patch.read_text(encoding="utf-8"))["llm-pi-ai"]["config"]["providers"]["gateway"]
    assert route.get("cacheRetention") == declared










