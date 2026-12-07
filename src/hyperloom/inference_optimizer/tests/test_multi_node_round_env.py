# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A multi-node restart forwards the session base's server env, the operator's ``--extra-env`` pins over it, and the
round's own envs over both, on the baseline and the grid path alike."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from hyperloom.common.env_safety import OPERATOR_EXTRA_ENV_VAR
from hyperloom.orchestrator.actions.executors.grid import _grid_runner
from hyperloom.orchestrator.actions.executors import _multi_node_env, profile
from hyperloom.orchestrator.actions.executors.serving import _multi_node_server_lifecycle as lifecycle
from hyperloom.orchestrator.actions.executors.grid._grid_base import GridVariant
from hyperloom.orchestrator.actions.executors.baseline import BaselineExecutor
from hyperloom.orchestrator.kernel import _integrate_rebaseline
from hyperloom.orchestrator.state import base_launch
from hyperloom.orchestrator.state.base_launch import ServerBase
from inference_suite.recipe.defaults import default_table

_TABLE_ROW = default_table().row("vllm", "gfx950")


def _base(monkeypatch, env):
    server_base = ServerBase(args=" ".join(_TABLE_ROW.args), env=MappingProxyType(dict(env)))
    monkeypatch.setattr(base_launch, "session_server_base", lambda: server_base)


def _pin(monkeypatch, **pins):
    """What ``--extra-env NAME=VALUE`` leaves in the environment: the serialized pins, each also under its own name."""
    monkeypatch.setenv(OPERATOR_EXTRA_ENV_VAR, json.dumps(pins))
    for name, value in pins.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def forwarded(monkeypatch):
    """The ``extra_env`` each multi-node restart hands ``restart_server_for_round``."""
    monkeypatch.delenv(OPERATOR_EXTRA_ENV_VAR, raising=False)
    calls: list[dict[str, str] | None] = []

    async def _restart(server, *, extra_env=None, unset_env=None, **_kwargs):
        calls.append(extra_env)

    monkeypatch.setattr(lifecycle, "restart_server_for_round", _restart)
    return calls


async def _restart_baseline(tmp_path: Path) -> None:
    round_ = SimpleNamespace(ctx_extra={}, output_dir=tmp_path)
    executor = BaselineExecutor.__new__(BaselineExecutor)
    assert await executor._restart_multi_node_server(round_, server_args="", resolved_model="/models/m") is None


async def _restart_grid(tmp_path: Path, variant: GridVariant | None = None) -> None:
    run = SimpleNamespace(recipe=SimpleNamespace(target=SimpleNamespace(model_path="/models/m")))
    at = SimpleNamespace(variant=variant or GridVariant(name="args-only"))
    await _grid_runner._restart_multi_node_server(run, at, SimpleNamespace(mn_effective_args=""))


async def _restart_profile(tmp_path: Path, extra_envs=None, unset_envs=()) -> None:
    params = {"extra_envs": dict(extra_envs or {}), "unset_envs": list(unset_envs), "model_path": "/models/m"}
    assert await profile._restart_round_server(params, str(tmp_path), {}) is None


async def _restart_integrate(tmp_path: Path, extra_envs=None, unset_envs=()) -> None:
    params = {"extra_envs": dict(extra_envs or {}), "unset_envs": list(unset_envs)}
    ctx = SimpleNamespace(task=SimpleNamespace(params=params), extra={})
    rebaseline = _integrate_rebaseline._IntegrateRebaseline(tmp_path, "", None, ctx)
    assert await _integrate_rebaseline._multi_node_restart_failure(rebaseline, {"model_path": "/models/m"}, {}) is None


_RESTARTS = pytest.mark.parametrize(
    "restart",
    [_restart_baseline, _restart_grid, _restart_profile, _restart_integrate],
    ids=["baseline", "grid", "profile", "integrate"],
)
_ROUND_ENV_RESTARTS = pytest.mark.parametrize(
    "restart", [_restart_profile, _restart_integrate], ids=["profile", "integrate"]
)


@pytest.fixture(autouse=True)
def _on_a_multi_node_session(monkeypatch):
    monkeypatch.setattr(_multi_node_env, "is_multi_node", lambda: True)
    monkeypatch.setattr(_integrate_rebaseline, "_sweep_integrate_aiter_locks", lambda **_kw: {})


@_RESTARTS
async def test_an_operator_pin_wins_over_the_default_tables_env_on_the_server(
    monkeypatch, tmp_path, forwarded, restart
):
    _base(monkeypatch, _TABLE_ROW.env)
    _pin(monkeypatch, VLLM_ROCM_USE_AITER="0")

    await restart(tmp_path)

    assert _TABLE_ROW.env["VLLM_ROCM_USE_AITER"] == "1"
    assert forwarded == [{"VLLM_ROCM_USE_AITER": "0"}]


@_RESTARTS
async def test_the_base_env_reaches_the_server_with_no_pin(monkeypatch, tmp_path, forwarded, restart):
    _base(monkeypatch, {"SGLANG_REF_KNOB": "1"})

    await restart(tmp_path)

    assert forwarded == [{"SGLANG_REF_KNOB": "1"}]


async def test_a_variant_env_wins_over_the_pin_and_the_base(monkeypatch, tmp_path, forwarded):
    _base(monkeypatch, {"VLLM_ROCM_USE_AITER": "1", "OTHER": "keep"})
    _pin(monkeypatch, VLLM_ROCM_USE_AITER="0")
    variant = GridVariant(name="v", extra_envs={"VLLM_ROCM_USE_AITER": "candidate"})

    await _restart_grid(tmp_path, variant)

    assert forwarded == [{"VLLM_ROCM_USE_AITER": "candidate", "OTHER": "keep"}]


async def test_a_variant_unset_drops_the_base_and_the_pin(monkeypatch, tmp_path, forwarded):
    _base(monkeypatch, {"SGLANG_REF_KNOB": "reference"})
    _pin(monkeypatch, VLLM_ROCM_USE_AITER="0")
    variant = GridVariant(name="v", unset_envs=["SGLANG_REF_KNOB", "VLLM_ROCM_USE_AITER"])

    await _restart_grid(tmp_path, variant)

    assert forwarded == [{}]


async def test_no_base_env_and_no_pin_forwards_only_the_variants_envs(monkeypatch, tmp_path, forwarded):
    _base(monkeypatch, {})

    await _restart_grid(tmp_path, GridVariant(name="v", extra_envs={"MORI_X": "1"}))

    assert forwarded == [{"MORI_X": "1"}]


@_RESTARTS
async def test_a_credential_pin_never_reaches_the_server(monkeypatch, tmp_path, forwarded, restart):
    _base(monkeypatch, {})
    _pin(monkeypatch, OPENAI_API_KEY="placeholder", NCCL_IB_DISABLE="1")

    await restart(tmp_path)

    assert forwarded == [{"NCCL_IB_DISABLE": "1"}]


@_ROUND_ENV_RESTARTS
async def test_a_rounds_own_env_wins_over_the_pin_and_its_unset_drops_the_base(
    monkeypatch, tmp_path, forwarded, restart
):
    _base(monkeypatch, {"VLLM_ROCM_USE_AITER": "1", "SGLANG_REF_KNOB": "reference"})
    _pin(monkeypatch, VLLM_ROCM_USE_AITER="0")

    await restart(tmp_path, {"VLLM_ROCM_USE_AITER": "candidate"}, ["SGLANG_REF_KNOB"])

    assert forwarded == [{"VLLM_ROCM_USE_AITER": "candidate"}]


# A child spawned while a restart is in flight is spawned from ``os.environ``: what it would inherit is what the
# process environment holds at that moment.
_RESTART_CONTROLS = (
    "HYPERLOOM_MN_EXTRA_FWD_ENV",
    "HYPERLOOM_MN_UNSET_FWD_ENV",
    "HYPERLOOM_MN_PROFILE_TRACE_DIR",
    "MULTI_NODE_RESTART_RESUME_RUNNING",
)


def _infera_cluster(monkeypatch) -> list[tuple[dict[str, str], dict[str, str]]]:
    """An Infera cluster whose SSH launch records the env it forwards and the process env it was launched beside."""
    from hyperloom.inference_optimizer.multi_node import cli, cluster_access
    from hyperloom.inference_optimizer.multi_node._internal import external_state
    from hyperloom.inference_optimizer.multi_node.commands import infera
    from hyperloom.orchestrator.actions.executors import _server_patcher

    state = {"backend": "infera", "nodes": 2, "worker_pod_ips": ["10.0.1.0"], "ssh_key_path": "/k", "ssh_port": 22}
    for module in (cli, cluster_access):
        monkeypatch.setattr(module, "_load_state", lambda: dict(state))
    monkeypatch.setattr(cluster_access, "_save_state", lambda _state: None)
    monkeypatch.setattr(lifecycle, "is_multi_node", lambda: True)
    monkeypatch.setattr(lifecycle, "is_pd_session", lambda: False)
    monkeypatch.setattr(lifecycle, "_read_state", dict)
    monkeypatch.setattr(external_state, "external_service_url", lambda: "")
    monkeypatch.setattr(_server_patcher, "resolve_sglang_patch_set", lambda: "none")
    monkeypatch.setattr(infera, "_infera_ensure_frontend", lambda _state, _model: (0, []))
    for wait in ("_wait_for_workers_ready_async", "_wait_for_server_health_async"):
        monkeypatch.setattr(lifecycle, wait, _no_wait)
    monkeypatch.setattr(lifecycle, "_wait_for_published_service_ready_async", _no_wait)
    launches: list[tuple[dict[str, str], dict[str, str]]] = []

    def _ssh(_state, _ip, script, **_kwargs):
        launches.append((dict(script.env), dict(os.environ)))
        return subprocess.CompletedProcess([], 0, stdout='{"status": "ok"}', stderr="")

    monkeypatch.setattr(cluster_access, "_infera_ssh_run_script", _ssh)
    return launches


async def _no_wait(*_args, **_kwargs) -> None:
    return None


async def test_a_restart_hands_its_round_env_to_the_launch_and_leaves_the_process_env_alone(monkeypatch, tmp_path):
    launches = _infera_cluster(monkeypatch)
    monkeypatch.setenv("MORI_STALE", "pod-default")
    trace_dir = str(tmp_path / "trace")

    await lifecycle.restart_server_for_round(
        lifecycle.RoundServer(framework="sglang", model_path="/models/m", tp=8, ep=1),
        extra_env={"MORI_ROUND": "1"},
        unset_env=["MORI_STALE"],
        torch_profiler_dir=trace_dir,
        force_full_restart=True,
    )

    [(launch_env, process_env)] = launches
    assert launch_env["MORI_ROUND"] == "1"
    assert launch_env["SGLANG_TORCH_PROFILER_DIR"] == trace_dir
    assert "MORI_STALE" not in launch_env, "the round's unset drops a forwarded pod default"
    assert not set(_RESTART_CONTROLS) & process_env.keys(), "a child spawned beside the launch inherits none of it"
    assert "MORI_ROUND" not in process_env


async def test_a_compute_bound_reprofile_strips_dp_attention_from_its_own_restart_only(monkeypatch, tmp_path):
    """A restart from another coroutine during the re-profile window keeps its DP attention."""
    from hyperloom.inference_optimizer.multi_node import cli
    from hyperloom.inference_optimizer.multi_node._internal import external_state
    from hyperloom.orchestrator.actions.executors import _server_patcher
    from hyperloom.orchestrator.actions.executors.roofline import RooflineExecutor, _AnalysisOutcome
    from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext
    from hyperloom.orchestrator.state.task_registry import Task

    dp_args = "--enable-dp-attention --dp-size 8"
    monkeypatch.setenv("FRAMEWORK", "sglang")
    monkeypatch.setenv("TP", "8")
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv("HYPERLOOM_MN_RESTART_RECLAIM_RETRY", "0")
    monkeypatch.setattr(lifecycle, "is_multi_node", lambda: True)
    monkeypatch.setattr(lifecycle, "is_pd_session", lambda: False)
    monkeypatch.setattr(lifecycle, "_read_state", dict)
    monkeypatch.setattr(_multi_node_env, "_read_state", dict)
    monkeypatch.setattr(external_state, "external_service_url", lambda: "")
    monkeypatch.setattr(_server_patcher, "resolve_sglang_patch_set", lambda: "none")
    monkeypatch.setenv("MODEL_PATH", "/models/reprofiled")
    launched: dict[str, str] = {}

    def _launch(ns, *_forward) -> int:
        launched[ns.model] = ns.extra_args
        return 1

    monkeypatch.setattr(cli, "cmd_restart_server", _launch)
    task = Task(
        task_id="roofline", kind="roofline", state="running", params={"extra_server_args": dp_args}, idempotency_key="r"
    )
    ctx = RunnerContext(task=task, lease=None, extra={"session_dir": str(tmp_path), "workspace": str(tmp_path)})
    analysis = _AnalysisOutcome(payload={"framework": "sglang"}, result={}, run_index=0)

    async def _unrelated_restart() -> None:
        with pytest.raises(lifecycle.ServerRestartFailed):
            await lifecycle.restart_server_for_round(
                lifecycle.RoundServer(dp_args, framework="sglang", model_path="/models/unrelated", tp=8, ep=1)
            )

    reprofile = asyncio.create_task(
        RooflineExecutor.__new__(RooflineExecutor)._compute_bound_reprofile(ctx, None, analysis)
    )
    await asyncio.sleep(0)
    await _unrelated_restart()
    assert await reprofile is None

    assert "--enable-dp-attention" not in launched["/models/reprofiled"]
    assert "--dp-size" not in launched["/models/reprofiled"]
    assert "--enable-dp-attention --dp-size 8" in launched["/models/unrelated"]


async def test_a_cpp_itfs_rebaseline_rebuilds_aiter_on_the_ranks_and_not_in_the_process(monkeypatch, tmp_path):
    from hyperloom.orchestrator.kernel import request_handlers

    launches = _infera_cluster(monkeypatch)
    monkeypatch.delenv("AITER_REBUILD", raising=False)
    monkeypatch.setenv("FRAMEWORK", "sglang")
    monkeypatch.setenv("TP", "8")

    async def _rebaseline(*_args, **_kwargs):
        return {"status": "failed"}

    monkeypatch.setattr(request_handlers, "_run_integrate_rebaseline_with_lock_retry", _rebaseline)
    cpp_itfs = {"status": "ok", "cpp_itfs_cache_backup": {"is_cpp_itfs": True}}

    await request_handlers._measure_applied_integration(
        {"kernel_id": "mha_fwd", "model_path": "/m", "base_tput": 100.0},
        SimpleNamespace(),
        cpp_itfs,
        session_dir=tmp_path,
        preapplied_git_patch=False,
    )

    [(launch_env, process_env)] = launches
    assert launch_env["AITER_REBUILD"] == "1"
    assert "AITER_REBUILD" not in process_env
