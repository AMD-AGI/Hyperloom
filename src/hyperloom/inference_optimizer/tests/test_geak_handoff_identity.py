"""Regression tests for GEAK handoff/current-best measurement identity."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from types import ModuleType

import pytest

from hyperloom.orchestrator.loop.writeback import WritebackCollaborator
from hyperloom.orchestrator.state.shared_state import SharedState
from inference_suite.contracts import LaunchDelta, RunLayout
from inference_suite.contracts.launch import Launch
from inference_suite.tests.test_base_launch_contract import _base, _golden
from inference_suite.tests.test_compose import _launch as _compose_launch


def _writeback(tmp_path: Path, state: SharedState) -> WritebackCollaborator:
    writer = WritebackCollaborator.__new__(WritebackCollaborator)
    # session_dir and shared_state are read-only properties that delegate to _coord;
    # provide a minimal stub so the factory works without a full Coordinator.
    from types import SimpleNamespace

    writer._coord = SimpleNamespace(session_dir=tmp_path, shared_state=state)
    return writer


def test_the_same_current_best_delta_over_another_base_launch_has_another_identity(tmp_path: Path) -> None:
    identities = []
    for digest in ("sha256:" + "1" * 64, "sha256:" + "2" * 64):
        state = SharedState(
            base_launch_digest=digest,
            current_best={"tput": 100.0, "extra_server_args": "--block-size 32"},
        )
        writer = _writeback(tmp_path, state)
        writer._stamp_current_best_measurement()
        assert writer.build_env_spec()["base_launch_digest"] == digest
        identities.append(state.current_best_measurement["declared_launch_identity"])

    assert identities[0] != identities[1]


def _measured_in(tmp_path: Path, state: SharedState, launch: Launch) -> Path:
    """Point ``current_best``'s measurement at a run_dir whose ``launch.json`` records ``launch``."""
    run_dir = tmp_path / "round" / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    RunLayout(run_dir).launch.write_text(json.dumps(launch.to_document()), encoding="utf-8")
    state.current_best["workspace"] = str(run_dir)
    state.current_best_measurement = {"tput": 100.0, "benchmark_workspace": str(run_dir)}
    return RunLayout(run_dir).launch


def test_env_spec_reproduces_the_measured_launch_without_the_rounds_own_layers(tmp_path: Path) -> None:
    launch = _compose_launch(user=LaunchDelta(env_unset=("SGLANG_USE_AITER",), env_set={"ATOM_FORCE_ATTN_TRITON": "1"}))
    state = SharedState(current_best={"tput": 100.0, "extra_envs": {"ACCEPTED": "1"}})
    launch_json = _measured_in(tmp_path, state, launch)

    spec = _writeback(tmp_path, state).build_env_spec()

    assert (spec["launch_json"], spec["launch_digest"]) == (str(launch_json), launch.digest())
    assert shlex.split(spec["config"]["server_launch_flags"]) == [
        "--tp", "8", "--cuda-graph-max-bs", "64", "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3",
        "--watchdog-timeout", "600", "--enable-metrics",
    ]  # fmt: skip
    assert spec["config"]["extra_envs"] == {
        "ATOM_FORCE_ATTN_TRITON": "1",
        "SGLANG_SIMULATE_ACC_LEN": "3.48",
        "ACCEPTED": "1",
    }
    assert spec["config"]["unset_envs"] == ["SGLANG_USE_AITER"]


def test_env_spec_keeps_token_named_knobs_and_no_credential_in_the_clear(tmp_path: Path) -> None:
    golden_env = {"SGLANG_SIMULATE_ACC_LEN": "3.48", "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token"}
    knobs = {"SGLANG_USE_AITER_FP8_PER_TOKEN": "1", "MAX_NUM_BATCHED_TOKENS": "8"}
    credentials = {"GITHUB_TOKEN": "ghp-clear-secret", "AWS_SECRET_ACCESS_KEY": "aws-clear-secret"}
    launch = _compose_launch(
        _base(golden_al=_golden(env=golden_env)), user=LaunchDelta(env_set={**knobs, **credentials})
    )
    state = SharedState(current_best={"tput": 100.0})
    _measured_in(tmp_path, state, launch)

    spec = _writeback(tmp_path, state).build_env_spec()

    assert {**golden_env, **knobs}.items() <= spec["config"]["extra_envs"].items()
    assert not ({*credentials, "HF_TOKEN"} & spec["config"]["extra_envs"].keys())
    assert not any(secret in json.dumps(spec) for secret in credentials.values())


def test_sglang_server_args_fallback_records_declared_resolved_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeServerArgs:
        @classmethod
        def add_cli_args(cls, parser):
            parser.add_argument("--model-path")
            parser.add_argument("--mem-fraction-static", type=float, default=0.9)
            parser.add_argument("--context-length", type=int, default=4096)

        def __init__(self, **kwargs):
            self.model_path = kwargs["model_path"]
            self.mem_fraction_static = kwargs["mem_fraction_static"]
            self.context_length = kwargs["context_length"]

    sglang = ModuleType("sglang")
    srt = ModuleType("sglang.srt")
    server_args = ModuleType("sglang.srt.server_args")
    server_args.ServerArgs = FakeServerArgs
    monkeypatch.setitem(sys.modules, "sglang", sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", server_args)

    resolved = WritebackCollaborator._resolved_sglang_server_config(
        {
            "framework": "sglang",
            "model_path": "/models/qwen",
            "requested_server_args": "--mem-fraction-static 0.8 --context-length 8192",
        }
    )

    assert resolved["model_path"] == "/models/qwen"
    assert resolved["mem_fraction_static"] == pytest.approx(0.8)
    assert resolved["context_length"] == 8192


def test_empty_observed_identity_reparses_measurement_log(tmp_path: Path) -> None:
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "server_args=ServerArgs(model_path='/models/qwen', tp_size=8, context_length=8192)\n",
        encoding="utf-8",
    )
    identity = WritebackCollaborator._measurement_observed_server_identity(
        {
            "server_log_path": str(server_log),
            "launch_evidence": {"framework": "sglang", "observed_server_identity": {}},
        }
    )

    assert identity == {"context_length": 8192, "model_path": "/models/qwen", "tp_size": 8}
