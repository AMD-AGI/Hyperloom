# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An AgentX baseline measured with the prefix cache off is refused, on every serving engine and AgentX client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hyperloom.common.launch_log_evidence import observed_server_config_from_log
from hyperloom.rounds.workload import agentx_prefix_cache as pc


def _sglang(radix_off: bool | None) -> dict[str, Any]:
    """A succeeded SGLang measurement whose resolved config says what it says."""
    return {
        "status": "succeeded",
        "output_throughput": 221.8,
        "completed_requests": 64,
        "launch_evidence": {
            "framework": "sglang",
            "observed_server_config": {} if radix_off is None else {"disable_radix_cache": radix_off},
        },
    }


def _vllm(tmp_path: Path, non_default_args: str) -> dict[str, Any]:
    """A succeeded vLLM measurement, its config read by the same parser the launch evidence uses."""
    log = tmp_path / "server.log"
    log.write_text(f"INFO 10-14 api_server.py:1 non-default args: {non_default_args}\n", encoding="utf-8")
    return {
        "status": "succeeded",
        "server_log_path": str(log),
        "launch_evidence": {
            "framework": "vllm",
            "observed_server_config": observed_server_config_from_log(str(log), "vllm"),
        },
    }


def _atom(tmp_path: Path, args: str) -> dict[str, Any]:
    """A succeeded ATOM measurement whose round's launch.json records ``args`` above the base."""
    from hyperloom.measure.tests.test_fake_gain import _agentx, _framework_launch, _suite_round

    entrypoint = ("python3", "-m", "atom.entrypoints.openai_server")
    groups: list[list[str]] = []
    for token in args.split():
        if token.startswith("--"):
            groups.append([token])
        else:
            groups[-1].append(token)
    launch = _framework_launch("atom", entrypoint, *(tuple(group) for group in groups))
    return {
        "status": "succeeded",
        "server_log_path": "",
        "workspace": str(_suite_round(tmp_path, _agentx(), None, launch)),
        # The config's server args carry only the layers above the frozen base; the check must not read them.
        "launch_evidence": {"framework": "atom", "observed_server_config": {}, "requested_server_args": ""},
    }


@pytest.mark.parametrize(
    ("radix_off", "refused"),
    [
        (True, True),
        (False, False),
        # No resolved setting was read (no record, or one past the cap): left alone, as an unread vLLM record is.
        (None, False),
    ],
)
def test_sglang(radix_off, refused):
    assert bool(pc.prefix_cache_off_evidence(_sglang(radix_off))) is refused


def test_sglang_reads_the_resolved_setting_the_launch_record_parser_returns(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("server_args=ServerArgs(model_path='m', disable_radix_cache=True, tp_size=8)\n", encoding="utf-8")
    measured = _sglang(None)
    measured["launch_evidence"]["observed_server_config"] = observed_server_config_from_log(str(log), "sglang")
    assert "disable_radix_cache=True" in pc.prefix_cache_off_evidence(measured)


@pytest.mark.parametrize(
    ("non_default_args", "refused"),
    [
        ("{'model': 'm', 'enable_prefix_caching': False}", True),
        ("{'model': 'm', 'enable_prefix_caching': True}", False),
        # vLLM records only what the launch changed, so an absent key is its default: on.
        ("{'model': 'm'}", False),
    ],
)
def test_vllm(tmp_path, non_default_args, refused):
    assert bool(pc.prefix_cache_off_evidence(_vllm(tmp_path, non_default_args))) is refused


@pytest.mark.parametrize(
    ("args", "refused"),
    [
        # ATOM caches prefixes unless the launch turns it off.
        ("", False),
        ("--level 2 --kv_cache_dtype fp8", False),
        ("--enable_prefix_caching", False),
        ("--no-enable_prefix_caching", True),
        ("--level 2 --no-enable-prefix-caching", True),
        # The engine keeps the last spelling of the switch.
        ("--enable_prefix_caching --no-enable-prefix-caching", True),
        ("--no-enable_prefix_caching --enable-prefix-caching", False),
    ],
)
def test_atom_is_judged_on_the_argv_its_round_launched(tmp_path, args, refused):
    assert bool(pc.prefix_cache_off_evidence(_atom(tmp_path, args))) is refused


def test_an_atom_round_that_left_no_launch_is_left_alone(tmp_path):
    measured = _atom(tmp_path, "--no-enable_prefix_caching")
    measured["workspace"] = str(tmp_path / "elsewhere")
    assert pc.prefix_cache_off_evidence(measured) == ""


def test_an_unrecorded_launch_is_left_alone():
    assert pc.prefix_cache_off_evidence({"status": "succeeded"}) == ""
    assert pc.prefix_cache_off_evidence({"status": "succeeded", "launch_evidence": {"framework": "xdit"}}) == ""


@pytest.fixture(autouse=True)
def _no_ambient_agentx(monkeypatch):
    monkeypatch.delenv("HYPERLOOM_AGENTX", raising=False)
