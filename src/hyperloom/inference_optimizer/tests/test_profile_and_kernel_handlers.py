# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ProfileExecutor + kernel REQUEST programmatic handler tests."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hyperloom.inference_optimizer.cli import bootstrap as cli_bootstrap
from hyperloom.inference_optimizer.cli import parser as cli_parser
from hyperloom.orchestrator.tests._fixtures import MI325X_CARD, publish_card
from hyperloom.orchestrator.kernel import request_handlers as krh

from .conftest import seed_kernel_keep
from hyperloom.orchestrator.actions.executors import trace_analyze as ta
from hyperloom.orchestrator.actions.executors.baseline import (
    BaselineExecutor,
    BenchmarkRunExecutor,
)
from hyperloom.rounds.workload.workload_envs import (
    BenchmarkTarget,
    default_baseline_config,
    LaunchLayer,
    materialize_benchmark_config,
    MaterializeOptions,
    WorkloadShape,
)
from hyperloom.orchestrator.actions.executors.profile import (
    ProfileExecutor,
    _record_workspace_traces,
    _sanitize_profile_server_args,
    _trace_files_for_dir,
)
from hyperloom.orchestrator.trace_analysis._trace_rank import trace_rank as _trace_rank
from inference_suite.contracts import RunLayout
from hyperloom.orchestrator.tests.mock_backend import MockBackend, ScriptedPlan
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.orchestrator.state.round_store import RoundStore
from hyperloom.orchestrator.state.task_registry import TaskRegistry, TaskSpec
from hyperloom.orchestrator.bus.resource_lock import (
    SqliteLeaseBackend,
)
from hyperloom.orchestrator.loop.sub_agent_runner import (
    SubAgentRunner,
)
from hyperloom.inference_optimizer.session.manifest import build_manifest
from hyperloom.inference_optimizer.session.paths import make_session_dir
from hyperloom.rounds.shipped_configs import SHIPPED_CONFIGS_DIR
from hyperloom.orchestrator.bus.storage.connection import SqliteConnection
from hyperloom.orchestrator.kernel import _integrate_payload as integrate_payload

_PROFILE_SGLANG_CONFIG = SHIPPED_CONFIGS_DIR / "profile_sglang.yaml"
_PROFILE_VLLM_CONFIG = SHIPPED_CONFIGS_DIR / "profile_vllm.yaml"


# fixtures
@pytest.fixture
def session_dir(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    session = make_session_dir()
    # A session whose card was read records its label; trace analysis names its platform by it.
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session)
    state.gpu_type = "mi355x"
    state.save(session)
    return session


def _heartbeat() -> Intent:
    return Intent(type=IntentType.SEND_MESSAGE, payload={"topic": "heartbeat", "body_md": "ok"})


def _backends_silent() -> dict[str, object]:
    silent = ScriptedPlan(turns=[], default_intent=_heartbeat())
    return {"orchestration": MockBackend(silent, name="orchestration")}


def test_mi325x_session_records_the_real_gpu_type(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAMEWORK", "sglang")
    args = cli_parser._build_parser().parse_args(
        ["optimize", "--model", "/models/Qwen3", "--max-hours", "1", "--gpu-type", "mi325x"]
    )

    publish_card(monkeypatch, MI325X_CARD)
    manifest = build_manifest(tmp_path, args=args, session_id="mi325x-session")
    state = cli_bootstrap._seed_shared_state(
        tmp_path,
        args,
        session_id="mi325x-session",
        framework="sglang",
        settled=cli_bootstrap.SettledLaunch(compute_partition={}, gpu_power_settings={}, base=None),
    )

    assert manifest["gpu_type"] == "mi325x"
    # The card the session started on is archived beside its label, and names the arch.
    assert manifest["gpu_card"] == dataclasses.asdict(MI325X_CARD)
    assert manifest["gfx_arch"] == "gfx942"
    assert state.gpu_type == "mi325x"


def test_mi308x_session_records_the_real_gpu_type(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAMEWORK", "sglang")
    args = cli_parser._build_parser().parse_args(
        ["optimize", "--model", "/models/Qwen3", "--max-hours", "1", "--gpu-type", "mi308x"]
    )

    manifest = build_manifest(tmp_path, args=args, session_id="mi308x-session")
    state = cli_bootstrap._seed_shared_state(
        tmp_path,
        args,
        session_id="mi308x-session",
        framework="sglang",
        settled=cli_bootstrap.SettledLaunch(compute_partition={}, gpu_power_settings={}, base=None),
    )

    assert manifest["gpu_type"] == "mi308x"
    # A label given without a readable card: the name is kept, and no facts are invented for it.
    assert (manifest["gpu_card"], manifest["gfx_arch"]) == (None, None)
    assert state.gpu_type == "mi308x"


# ProfileExecutor
def test_profile_yaml_has_torch_profiler_enabled():
    """The whole point of the profile config is profiler ON."""
    import yaml

    with _PROFILE_SGLANG_CONFIG.open() as f:
        cfg = yaml.safe_load(f)
    assert cfg["benchmark"]["profiler"]["torch_profiler"]["enabled"] is True


def test_materialize_config_injects_model_path(tmp_path):
    """Default YAML's hardcoded Qwen3-8B must be overridden when caller passes ``model_path``."""
    import yaml

    out = materialize_benchmark_config(
        _PROFILE_SGLANG_CONFIG,
        tmp_path,
        target=BenchmarkTarget(model_path="/path/models/DeepSeek-R1-0528"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    with out.open() as f:
        rendered = yaml.safe_load(f)
    assert rendered["benchmark"]["model"] == "/path/models/DeepSeek-R1-0528"


def test_materialize_config_leaves_model_alone_without_override(tmp_path, monkeypatch):
    """When no model_path is passed, the materialized YAML keeps the source model field."""
    import yaml

    # Clear ISL/OSL/MAX_MODEL_LEN env so they don't inject
    for k in ("ISL", "OSL", "MAX_MODEL_LEN", "PRECISION"):
        monkeypatch.delenv(k, raising=False)
    out = materialize_benchmark_config(
        _PROFILE_SGLANG_CONFIG, tmp_path, options=MaterializeOptions(shape=WorkloadShape())
    )
    with out.open() as f:
        rendered = yaml.safe_load(f)
    assert "Qwen" in rendered["benchmark"]["model"]


def test_materialize_config_injects_model_with_other_overrides(tmp_path):
    """model_path + extra_envs should both land in the materialized YAML."""
    import yaml

    out = materialize_benchmark_config(
        _PROFILE_SGLANG_CONFIG,
        tmp_path,
        launch=LaunchLayer(extra_envs={"BENCH_FOO": "bar"}),
        target=BenchmarkTarget(model_path="/some/model"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    with out.open() as f:
        rendered = yaml.safe_load(f)
    assert rendered["benchmark"]["model"] == "/some/model"
    assert rendered["benchmark"]["envs"]["BENCH_FOO"] == "bar"


def test_shipped_points_materialize_without_a_runner_label_or_script(tmp_path, monkeypatch):
    import yaml

    monkeypatch.setenv("FRAMEWORK", "vllm")
    for config_path in (default_baseline_config(), _PROFILE_VLLM_CONFIG, _PROFILE_SGLANG_CONFIG):
        out = materialize_benchmark_config(
            config_path,
            tmp_path / config_path.stem,
            target=BenchmarkTarget(gpu_type="r9700"),
            options=MaterializeOptions(shape=WorkloadShape()),
        )
        rendered = yaml.safe_load(out.read_text())["benchmark"]
        assert "runner_type" not in rendered
        assert "benchmark_script" not in rendered


@pytest.mark.parametrize("script", [None, "sglang_custom.sh"])
def test_the_board_leaves_the_point_script_as_written(tmp_path, script):
    import yaml

    bench = {"framework": "sglang", "model": "/m", **({"benchmark_script": script} if script else {})}
    src_yaml = tmp_path / "src.yaml"
    src_yaml.write_text(yaml.safe_dump({"benchmark": bench}))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = materialize_benchmark_config(
        src_yaml, out_dir, target=BenchmarkTarget(gpu_type="mi325x"), options=MaterializeOptions(shape=WorkloadShape())
    )
    rendered = yaml.safe_load(out.read_text())["benchmark"]
    assert "runner_type" not in rendered
    assert rendered.get("benchmark_script") == script


def test_materialize_config_rocr_visible_devices_auto_expands_to_the_points_tp(
    tmp_path,
    monkeypatch,
):
    """When the point runs at TP=8 and ROCR_VISIBLE_DEVICES isn't explicit, expand the GPU list to 0..TP-1 so
    vllm/sglang sees enough devices.
    """
    import yaml

    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    out = materialize_benchmark_config(
        _PROFILE_SGLANG_CONFIG, tmp_path, options=MaterializeOptions(shape=WorkloadShape())
    )
    rendered = yaml.safe_load(out.read_text())
    envs = rendered["benchmark"]["envs"]
    assert envs["ROCR_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7", (
        f"ROCR_VISIBLE_DEVICES not auto-expanded: {envs.get('ROCR_VISIBLE_DEVICES')}"
    )


def test_materialize_config_rocr_visible_devices_stays_on_session_cards_when_under_tp(
    tmp_path,
    monkeypatch,
):
    """A process mask narrower than TP is not widened onto cards outside it."""
    import yaml

    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "4,5,6,7")
    out = materialize_benchmark_config(
        _PROFILE_SGLANG_CONFIG, tmp_path, options=MaterializeOptions(shape=WorkloadShape())
    )
    rendered = yaml.safe_load(out.read_text())
    envs = rendered["benchmark"]["envs"]
    assert envs["ROCR_VISIBLE_DEVICES"] == "4,5,6,7"


def test_materialize_config_rocr_unchanged_when_tp1(tmp_path, monkeypatch):
    """When TP=1 (default), don't auto-touch ROCR_VISIBLE_DEVICES."""
    import yaml

    src_yaml = tmp_path / "src.yaml"
    src_yaml.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": "sglang",
                    "model": "/m",
                    "envs": {
                        "TP": 1,
                        "CONC": 8,
                        "ISL": 256,
                        "OSL": 256,
                        "ROCR_VISIBLE_DEVICES": "1",
                    },
                },
            }
        )
    )
    for k in ("TP", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    out = materialize_benchmark_config(src_yaml, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    rendered = yaml.safe_load(out.read_text())
    envs = rendered["benchmark"]["envs"]
    # yaml default is "1" — should be preserved as-is when TP not overridden upward
    assert envs.get("ROCR_VISIBLE_DEVICES") == "1"


def _profile_yaml(tmp_path, framework: str, envs: dict) -> Path:
    """Synthesize a minimal profile YAML the materializer recognises as PROFILE=1 + torch_profiler.enabled=True."""
    import yaml as _yaml

    src = tmp_path / f"src_{framework}.yaml"
    src.write_text(
        _yaml.safe_dump(
            {
                "benchmark": {
                    "framework": framework,
                    "model": "/m",
                    "envs": {"PROFILE": "1", **envs},
                    "profiler": {"torch_profiler": {"enabled": True}},
                },
            }
        )
    )
    return src


def _clear_workload_env(monkeypatch):
    for k in (
        "CONC",
        "ISL",
        "OSL",
        "TP",
        "MAX_MODEL_LEN",
        "RANDOM_RANGE_RATIO",
        "ROCR_VISIBLE_DEVICES",
        "FRAMEWORK",
        "INFERENCEX_PATH",
    ):
        monkeypatch.delenv(k, raising=False)


def test_materialize_profile_window_vllm_skill_formula_default_R(
    tmp_path,
    monkeypatch,
):
    """vLLM: OSL=1024, CONC=32, R unset → capture capped at 128, delay=6080."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    rendered = yaml.safe_load(out.read_text())
    extra = rendered["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.delay_iterations 6080" in extra, extra
    assert "--profiler-config.max_iterations 128" in extra, extra
    # ``profiler=torch`` belongs in the launched fragment; do not add
    # ``torch_profiler_dir`` here (the round emits its own trace directory before
    # ``EXTRA_VLLM_ARGS`` on the server argv; a duplicate dir in ``EXTRA_VLLM_ARGS``
    # would win last-wins). Argv-preflight probes use dirs in ``baseline.py`` only.
    assert "--profiler-config.profiler torch" in extra, extra
    assert "--profiler-config.torch_profiler_dir" not in extra, extra


def test_materialize_profile_does_not_duplicate_an_explicit_profiler_flag(
    tmp_path,
    monkeypatch,
):
    """An operator-set ``profiler``/``torch_profiler_dir`` must not be doubled."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "vllm",
        {
            "CONC": 32,
            "ISL": 256,
            "OSL": 1024,
            "EXTRA_VLLM_ARGS": (
                "--profiler-config.profiler torch --profiler-config.torch_profiler_dir /tmp/operator-dir"
            ),
        },
    )
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert extra.count("--profiler-config.profiler") == 1, extra
    assert extra.count("--profiler-config.torch_profiler_dir") == 1, extra
    assert "/tmp/operator-dir" in extra, extra


def test_materialize_profile_window_vllm_skill_formula_explicit_R(
    tmp_path,
    monkeypatch,
):
    """vLLM: a pinned R=0.5 must shrink delay (warmup: 3*OSL*(R+1) term)."""
    import yaml

    _clear_workload_env(monkeypatch)
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", json.dumps({"RANDOM_RANGE_RATIO": "0.5"}))
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    rendered = yaml.safe_load(out.read_text())
    envs = rendered["benchmark"]["envs"]
    # R=0.5: max capped at 128; delay = 1024 * 1.5 * 3 - 128/2 = 4608 - 64 = 4544.
    extra = envs["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.delay_iterations 4544" in extra, extra
    assert "--profiler-config.max_iterations 128" in extra, extra
    assert float(envs["RANDOM_RANGE_RATIO"]) == 0.5


def test_materialize_profile_bounds_survive_a_replacing_candidate(
    tmp_path,
    monkeypatch,
    caplog,
):
    """A candidate with args_mode=\"replace\" must not strip the profiler bounds."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "vllm",
        {
            "CONC": 32,
            "ISL": 256,
            "OSL": 1024,
            "EXTRA_VLLM_ARGS": "--profiler-config.ignore_frontend True",
        },
    )
    caplog.set_level("WARNING")
    # Verbatim from the gemma-4-26B-A4B roofline that was OOM-killed, JSON flag included -- the restore has to survive
    # a string the arg merger refuses to tokenize.
    candidate = '--no-enable-prefix-caching --compilation-config {"cudagraph_capture_sizes":[17,34,1088]}'
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(extra_server_args=candidate, args_mode="replace"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.delay_iterations 6080" in extra, extra
    assert "--profiler-config.max_iterations 128" in extra, extra
    # The frontend profiler tracks no iterations, so it has to come back too.
    assert "--profiler-config.ignore_frontend True" in extra, extra
    assert "--profiler-config.torch_profiler_record_shapes True" in extra, extra
    assert "--profiler-config.detailed_trace_annotation True" in extra, extra
    # The candidate's own flags must still take effect, JSON value unmangled.
    assert "--no-enable-prefix-caching" in extra, extra
    assert '--compilation-config {"cudagraph_capture_sizes":[17,34,1088]}' in extra, extra
    assert "lost torch-profiler flags" in caplog.text


def test_materialize_profile_bounds_survive_an_extra_envs_override(
    tmp_path,
    monkeypatch,
):
    """``extra_envs`` is applied last and unconditionally, so an EXTRA_VLLM_ARGS entry there is the other way the bounds can vanish."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(extra_envs={"EXTRA_VLLM_ARGS": "--quantization fp8"}),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.delay_iterations 6080" in extra, extra
    assert "--profiler-config.max_iterations 128" in extra, extra
    assert "--quantization fp8" in extra, extra


def test_materialize_profile_states_ignore_frontend_exactly_once(
    tmp_path,
    monkeypatch,
):
    """The bounds imply ignore_frontend, but the YAML usually already sets it and vLLM warns on duplicate keys."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "vllm",
        {
            "CONC": 32,
            "ISL": 256,
            "OSL": 1024,
            "EXTRA_VLLM_ARGS": "--profiler-config.ignore_frontend True",
        },
    )
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert extra.count("--profiler-config.ignore_frontend True") == 1, extra


def test_materialize_profile_adds_ignore_frontend_when_yaml_omits_it(
    tmp_path,
    monkeypatch,
):
    """Bounding only the worker profiler leaves AsyncLLM capturing the whole range, so the flag is injected alongside the bounds."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.ignore_frontend True" in extra, extra


def test_materialize_profile_cap_wins_over_a_max_iterations_pinned_in_the_yaml(
    tmp_path,
    monkeypatch,
):
    """The computed cap has to override a YAML-pinned value, not defer to it."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "vllm",
        {
            "CONC": 32,
            "ISL": 256,
            "OSL": 1024,
            "EXTRA_VLLM_ARGS": "--profiler-config.max_iterations 100000",
        },
    )
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.max_iterations 128" in extra, extra
    # Last occurrence wins in vLLM's argparse, so the injected cap must come after.
    assert extra.rindex("max_iterations 128") > extra.rindex("max_iterations 100000"), extra


def test_materialize_profile_shapes_flag_wins_over_a_stale_yaml_value(
    tmp_path,
    monkeypatch,
):
    """A YAML that disables shape recording must not win over the injected True."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "vllm",
        {
            "CONC": 32,
            "ISL": 256,
            "OSL": 1024,
            "EXTRA_VLLM_ARGS": "--profiler-config.torch_profiler_record_shapes False",
        },
    )
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.torch_profiler_record_shapes True" in extra, extra
    assert extra.rindex("torch_profiler_record_shapes True") > extra.rindex("torch_profiler_record_shapes False"), extra


def test_materialize_profile_annotation_flag_wins_over_a_stale_yaml_value(
    tmp_path,
    monkeypatch,
):
    """A YAML that disables the annotation would leave the trace unlabelled, so the injected value has to land after it
    and win the last-wins resolution.
    """
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "vllm",
        {
            "CONC": 32,
            "ISL": 256,
            "OSL": 1024,
            "EXTRA_VLLM_ARGS": "--profiler-config.detailed_trace_annotation False",
        },
    )
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.detailed_trace_annotation True" in extra, extra
    assert extra.rindex("detailed_trace_annotation True") > extra.rindex("detailed_trace_annotation False"), extra


def test_materialize_profile_restore_rejects_a_zero_max_iterations(
    tmp_path,
    monkeypatch,
    caplog,
):
    """``max_iterations 0`` is vLLM's own spelling of \"no limit\"."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    caplog.set_level("WARNING")
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(extra_server_args="--profiler-config.max_iterations 0", args_mode="replace"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.max_iterations 128" in extra, extra
    assert extra.rindex("max_iterations 128") > extra.rindex("max_iterations 0"), extra
    assert "lost torch-profiler flags" in caplog.text


def test_materialize_profile_restore_rejects_a_max_iterations_above_the_cap(
    tmp_path,
    monkeypatch,
):
    """Above the serialization-safe cap is unbounded in every way that matters."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(extra_server_args="--profiler-config.max_iterations 100000", args_mode="replace"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert extra.rindex("max_iterations 128") > extra.rindex("max_iterations 100000"), extra


def test_materialize_profile_restore_rejects_ignore_frontend_false(
    tmp_path,
    monkeypatch,
):
    """A frontend profiler left on tracks no iterations and captures the whole range; that is how an API-server process
    became an OOM victim.
    """
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(extra_server_args="--profiler-config.ignore_frontend False", args_mode="replace"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.ignore_frontend True" in extra, extra
    assert extra.rindex("ignore_frontend True") > extra.rindex("ignore_frontend False"), extra


def test_materialize_profile_disables_the_summary_table_even_when_a_candidate_reenables_it(
    tmp_path,
    monkeypatch,
):
    """vLLM's post-stop key_averages() table blocked the engine and ballooned each worker past 100 GiB on an 8K-ISL
    trace; nothing consumes it, so the profile run must never build it.
    """
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(
            extra_server_args="--profiler-config.torch_profiler_dump_cuda_time_total True", args_mode="replace"
        ),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    flag = "--profiler-config.torch_profiler_dump_cuda_time_total"
    assert extra.rindex(f"{flag} False") > extra.rindex(f"{flag} True"), extra


def test_materialize_profile_restore_accepts_a_bound_that_already_holds(
    tmp_path,
    monkeypatch,
    caplog,
):
    """A candidate carrying a valid in-cap bound is left alone and logs nothing."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    caplog.set_level("WARNING")
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(
            extra_envs={
                "EXTRA_VLLM_ARGS": (
                    "--profiler-config.profiler torch "
                    "--profiler-config.torch_profiler_dir /tmp/already-set "
                    "--profiler-config.delay_iterations 6080 "
                    "--profiler-config.max_iterations 64 "
                    "--profiler-config.ignore_frontend True "
                    "--profiler-config.torch_profiler_record_shapes True "
                    "--profiler-config.detailed_trace_annotation True "
                    "--profiler-config.torch_profiler_dump_cuda_time_total False"
                ),
            }
        ),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert extra.count("--profiler-config.max_iterations") == 1, extra
    assert "--profiler-config.max_iterations 64" in extra, extra
    assert "lost torch-profiler flags" not in caplog.text


def test_materialize_profile_bounds_outlive_remove_args(
    tmp_path,
    monkeypatch,
    caplog,
):
    """``remove_args`` runs after the merges, so the re-assertion has to be the last write."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    caplog.set_level("WARNING")
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(
            extra_server_args="--no-enable-prefix-caching",
            args_mode="replace",
            remove_args=["--profiler-config.max_iterations"],
        ),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.max_iterations 128" in extra, extra
    assert "lost torch-profiler flags" in caplog.text


def test_materialize_profile_restores_max_iterations_even_when_delay_survives(
    tmp_path,
    monkeypatch,
):
    """``delay_iterations`` is a bad sentinel: it is ``max_iterations`` that bounds the capture."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(extra_server_args="--profiler-config.delay_iterations 0", args_mode="replace"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.max_iterations 128" in extra, extra
    assert "--profiler-config.ignore_frontend True" in extra, extra
    assert "--profiler-config.torch_profiler_record_shapes True" in extra, extra
    assert "--profiler-config.detailed_trace_annotation True" in extra, extra
    # The candidate's own delay value is left alone; only the missing flags return.
    assert extra.count("--profiler-config.delay_iterations") == 1, extra


def test_materialize_profile_restore_does_not_duplicate_surviving_flags(
    tmp_path,
    monkeypatch,
):
    """The restore re-states only what is missing; vLLM warns on duplicate keys."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(
            extra_envs={
                "EXTRA_VLLM_ARGS": "--profiler-config.ignore_frontend True --quantization fp8",
            }
        ),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert extra.count("--profiler-config.ignore_frontend True") == 1, extra
    assert "--profiler-config.max_iterations 128" in extra, extra
    assert "--quantization fp8" in extra, extra


def test_materialize_profile_window_sglang_skill_formula(
    tmp_path,
    monkeypatch,
):
    """SGLang path writes the same window into PROFILE_EXTRA_BODY."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "sglang", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    rendered = yaml.safe_load(out.read_text())
    body = json.loads(rendered["benchmark"]["envs"]["PROFILE_EXTRA_BODY"])
    # max capped at 128; delay = 1024 * 2 * 3 - 128/2 = 6080.
    assert body["start_step"] == 6080
    assert body["num_steps"] == 128


def test_materialize_persists_inferencex_path(
    tmp_path,
    monkeypatch,
):
    """$INFERENCEX_PATH must be written into benchmark.inferencex_path so the round uses that checkout."""
    import yaml

    _clear_workload_env(monkeypatch)
    monkeypatch.setenv("INFERENCEX_PATH", "/path/InferenceX")
    src = _profile_yaml(tmp_path, "sglang", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    rendered = yaml.safe_load(out.read_text())
    assert rendered["benchmark"]["inferencex_path"] == "/path/InferenceX"


def test_materialize_profile_window_clamps_to_skill_floor(
    tmp_path,
    monkeypatch,
):
    """Capture is always the serialization cap (default 128), even for a small OSL whose steady floor is far below it (OSL=256, CONC=64 ⇒ floor=4)."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 64, "ISL": 256, "OSL": 256})
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    rendered = yaml.safe_load(out.read_text())
    extra = rendered["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert "--profiler-config.max_iterations 128" in extra, extra


# NUM_PROMPTS must cover the steady-state window (profile mode force-overrides caller values).
def test_materialize_profile_num_prompts_covers_steady_state_window(
    tmp_path,
    monkeypatch,
):
    """OSL=1024 / CONC=32 / R=1 → delay+max = 6208 iters ⇒ NUM_PROMPTS=388."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 256, "OSL": 1024})
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    envs = yaml.safe_load(out.read_text())["benchmark"]["envs"]
    # delay=6080, max=128 → required=6208; floor(6208*32/1024)=194; *2 = 388.
    assert envs["NUM_PROMPTS"] == 388, envs.get("NUM_PROMPTS")


def test_materialize_profile_num_prompts_floors_at_conc_for_tiny_osl(
    tmp_path,
    monkeypatch,
):
    """Tiny OSL with the capped capture still produces a sane NUM_PROMPTS."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(tmp_path, "vllm", {"CONC": 32, "ISL": 64, "OSL": 64})
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    envs = yaml.safe_load(out.read_text())["benchmark"]["envs"]
    # max=128, delay=64*2*3-64=320, required=448; 448*32/64=224; *2=448.
    assert envs["NUM_PROMPTS"] == 448, envs.get("NUM_PROMPTS")


def test_materialize_profile_force_overrides_user_num_prompts(
    tmp_path,
    monkeypatch,
):
    """Profile mode must IGNORE caller-supplied NUM_PROMPTS — an under-sized value (skill default `max_concurrency * 1`) would silently empty the trace."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "vllm",
        # Caller deliberately under-sizes to trip the regression.
        {"CONC": 32, "ISL": 256, "OSL": 1024, "NUM_PROMPTS": 32},
    )
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    envs = yaml.safe_load(out.read_text())["benchmark"]["envs"]
    # Hyperloom-computed 388 must win over the caller's 32.
    assert envs["NUM_PROMPTS"] == 388, envs.get("NUM_PROMPTS")


def test_materialize_non_profile_keeps_legacy_seq_cost_factor(
    tmp_path,
    monkeypatch,
):
    """The profile-only NUM_PROMPTS override does not affect baseline / sweep paths (they keep the seq_cost-based value)."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = tmp_path / "baseline.yaml"
    src.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": "vllm",
                    "model": "/m",
                    "envs": {"CONC": 32, "ISL": 256, "OSL": 1024},
                    # No profiler.torch_profiler.enabled, no PROFILE=1.
                },
            }
        )
    )
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    envs = yaml.safe_load(out.read_text())["benchmark"]["envs"]
    # seq_cost=1280 → factor=5 → CONC*5 = 160 (legacy baseline path).
    assert envs["NUM_PROMPTS"] == 160, envs.get("NUM_PROMPTS")


def test_trace_certificate_stays_out_of_the_resolver_namespace(tmp_path):
    """The certificate must not become a trace candidate for the directory it describes.

    ``_trace_candidates`` rglobs the trace dir for anything ending in ``_TRACE_EXTS``, and a bare ``.json`` is in
    that tuple. A certificate written among the traces would add a second unranked candidate and could win the
    size fallback over a small trace.
    """
    from hyperloom.orchestrator.actions.executors.profile import _write_trace_certificate
    from hyperloom.orchestrator.trace_analysis._trace_inputs import discover_trace_inputs
    from hyperloom.orchestrator.trace_analysis._trace_reader import _trace_candidates

    # A lone unranked trace: the certificate must not become a second candidate beside it.
    single = tmp_path / "single" / "torch_trace"
    single.mkdir(parents=True)
    trace = single / "host_1.1700000000.pt.trace.json.gz"
    trace.write_bytes(b"x" * 4096)

    path = _write_trace_certificate(single, {"padding": "y" * 100_000})

    assert path, "certificate should have been written"
    assert Path(path).is_file()
    # Outside the scanned directory, so no recursive glob of it can pick the certificate up.
    assert Path(path).parent == single.parent
    assert Path(path) not in _trace_candidates(single)

    # A degenerate trace smaller than the certificate: the size fallback must still not prefer the certificate.
    tiny_dir = tmp_path / "tiny" / "torch_trace"
    tiny_dir.mkdir(parents=True)
    tiny = tiny_dir / "tiny.trace.json"
    tiny.write_text(json.dumps({"traceEvents": []}))

    tiny_cert = _write_trace_certificate(tiny_dir, {"padding": "y" * 100_000})

    assert Path(tiny_cert).stat().st_size > tiny.stat().st_size
    assert _trace_candidates(tiny_dir) == [tiny]
    assert discover_trace_inputs(tiny_dir).files == [tiny]

    # One workspace can certify more than one trace dir; the names must not collide.
    other = tmp_path / "single" / "capture_traces"
    other.mkdir()
    assert _write_trace_certificate(other, {}) != path


def test_materialize_profile_sglang_drops_graph_capture_flag_when_eager(
    tmp_path,
    monkeypatch,
):
    """``--disable-cuda-graph`` and ``--enable-profile-cuda-graph`` contradict."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "sglang",
        {"CONC": 32, "ISL": 256, "OSL": 1024, "EXTRA_SGLANG_ARGS": "--enable-profile-cuda-graph"},
    )
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(extra_server_args="--disable-cuda-graph"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"]
    assert "--disable-cuda-graph" in extra.split(), extra
    assert "--enable-profile-cuda-graph" not in extra.split(), extra


def test_materialize_profile_sglang_drops_graph_capture_flag_when_both_graphs_are_disabled(
    tmp_path,
    monkeypatch,
):
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "sglang",
        {"CONC": 32, "ISL": 256, "OSL": 1024, "EXTRA_SGLANG_ARGS": "--enable-profile-cuda-graph"},
    )
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(extra_server_args="--disable-decode-cuda-graph --disable-prefill-cuda-graph"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"]
    assert "--enable-profile-cuda-graph" not in extra.split(), extra


def test_materialize_profile_sglang_keeps_graph_capture_flag_with_one_graph_disabled(
    tmp_path,
    monkeypatch,
):
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "sglang",
        {"CONC": 32, "ISL": 256, "OSL": 1024, "EXTRA_SGLANG_ARGS": "--enable-profile-cuda-graph"},
    )
    out = materialize_benchmark_config(
        src,
        tmp_path,
        launch=LaunchLayer(extra_server_args="--disable-prefill-cuda-graph"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"]
    assert "--enable-profile-cuda-graph" in extra.split(), extra


def test_materialize_profile_sglang_keeps_graph_capture_flag_without_eager(
    tmp_path,
    monkeypatch,
):
    """Graph-mode profiling keeps the capture flag (the healthy path)."""
    import yaml

    _clear_workload_env(monkeypatch)
    src = _profile_yaml(
        tmp_path,
        "sglang",
        {"CONC": 32, "ISL": 256, "OSL": 1024, "EXTRA_SGLANG_ARGS": "--enable-profile-cuda-graph"},
    )
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    extra = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"]
    assert "--enable-profile-cuda-graph" in extra.split(), extra


def test_profile_server_args_sanitizer_drops_torch_compile_flags():
    raw = "--enable-torch-compile --torch-compile-max-bs 32 --quantization fp8 --foo=bar --torch-compile-max-bs=64"

    sanitized = _sanitize_profile_server_args(raw)

    assert "--enable-torch-compile" not in sanitized
    assert "--torch-compile-max-bs" not in sanitized
    assert "--quantization fp8" in sanitized
    assert "--foo=bar" in sanitized


def test_profile_server_args_sanitizer_preserves_json_value_quotes():
    """Regression: embedded JSON values (e.g. --speculative-config) must keep their inner double-quotes."""
    spec = '--speculative-config {"method":"deepseek_mtp","num_speculative_tokens":1}'
    assert _sanitize_profile_server_args(spec) == spec

    mixed = spec + " --enable-torch-compile --torch-compile-max-bs 8"
    sanitized = _sanitize_profile_server_args(mixed)
    assert '{"method":"deepseek_mtp","num_speculative_tokens":1}' in sanitized
    assert "--enable-torch-compile" not in sanitized
    assert "--torch-compile-max-bs" not in sanitized


def test_profile_server_args_sanitizer_degrades_on_unbalanced_quote():
    """An unbalanced quote must not raise; the function falls back to whitespace split."""
    result = _sanitize_profile_server_args("--foo 'unterminated --bar baz")
    assert isinstance(result, str)
    assert "--foo" in result
    assert "--bar" in result


def test_server_args_env_name_atom():
    """atom maps to EXTRA_ATOM_ARGS (the atom branch sits before vllm to avoid substring collisions)."""
    from hyperloom.frameworks.framework_registry import server_args_env_name

    assert server_args_env_name("atom") == "EXTRA_ATOM_ARGS"
    assert server_args_env_name("ATOM") == "EXTRA_ATOM_ARGS"
    assert server_args_env_name("vllm") == "EXTRA_VLLM_ARGS"
    assert server_args_env_name("sglang") == "EXTRA_SGLANG_ARGS"


def test_materialize_config_atom_profile_skips_profiler_flags(
    tmp_path,
    monkeypatch,
):
    """PROFILE=1 + framework=atom must NOT inject sglang/vllm profiler CLI flags into EXTRA_ATOM_ARGS (atom's argparse rejects them)."""
    import yaml

    monkeypatch.setenv("FRAMEWORK", "atom")
    monkeypatch.setenv("PROFILE", "1")
    src = default_baseline_config()  # baseline_atom.yaml
    out = materialize_benchmark_config(src, tmp_path, options=MaterializeOptions(shape=WorkloadShape()))
    rendered = yaml.safe_load(out.read_text())
    envs = rendered["benchmark"]["envs"]
    extra = str(envs.get("EXTRA_ATOM_ARGS", ""))
    assert "--profiler-config" not in extra, f"atom EXTRA_ATOM_ARGS leaked sglang/vllm profiler flag: {extra!r}"
    # --trust-remote-code from the baseline YAML must survive untouched.
    assert "--trust-remote-code" in extra, f"atom EXTRA_ATOM_ARGS lost base --trust-remote-code: {extra!r}"
    # baseline YAML is not a profile materialize; do not inject the ATOM profile knobs.
    assert "--mark-trace" not in extra


def test_baseline_executor_picks_framework_yaml_at_call_time(tmp_path, monkeypatch):
    """No config_path override + FRAMEWORK=vllm resolves to baseline_vllm.yaml (the regression that blocked vllm users)."""
    monkeypatch.setenv("FRAMEWORK", "vllm")
    pe = BaselineExecutor()
    # default_config_path=None so the resolver is consulted at call time.
    assert pe.default_config_path is None
    assert pe._resolve_default_config().name == "baseline_vllm.yaml"


def test_profile_executor_picks_framework_yaml_at_call_time(monkeypatch):
    monkeypatch.setenv("FRAMEWORK", "vllm")
    pe = ProfileExecutor()
    assert pe.default_config_path is None
    assert pe._resolve_default_config().name == "profile_vllm.yaml"


@pytest.mark.asyncio
async def test_profile_executor_skips_when_framework_atom(monkeypatch, tmp_path):
    """FRAMEWORK=atom falls through to the normal profile path (the round bridges PROFILE=1 to atom's torch profiler)."""
    monkeypatch.setenv("FRAMEWORK", "atom")
    # Anchor session/runs paths under the test tmp dir.
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    pe = ProfileExecutor()
    # Sentinel-patch the parent __call__ so we can prove the normal path is reached without launching a round in this
    # unit test.
    called = {"parent": False}

    async def _fake_parent(self, ctx):
        called["parent"] = True
        return {"status": "succeeded"}

    monkeypatch.setattr(BenchmarkRunExecutor, "__call__", _fake_parent)

    task = SimpleNamespace(params={}, task_id="t-atom-profile")
    ctx = SimpleNamespace(task=task, extra=None)

    result = await pe(ctx)

    assert result["status"] == "succeeded"
    assert called["parent"] is True


def test_profile_executor_sanitizes_current_best_args(monkeypatch, tmp_path):
    """Profile must not inherit torch-compile flags that break profiler boot."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    captured: dict[str, str] = {}

    async def _fake_parent(self, ctx):
        captured.update(ctx.task.params)
        return {"status": "succeeded"}

    monkeypatch.setattr(BenchmarkRunExecutor, "__call__", _fake_parent)

    task = SimpleNamespace(
        params={
            "base_extra_args": ("--enable-torch-compile --torch-compile-max-bs 32 --quantization fp8"),
        },
        task_id="t-profile-sanitize",
    )
    ctx = SimpleNamespace(task=task, extra={"workspace": str(tmp_path / "ws")})

    result = asyncio.run(ProfileExecutor()(ctx))

    assert result["status"] == "succeeded"
    merged = captured["extra_server_args"]
    assert "--enable-torch-compile" not in merged
    assert "--torch-compile-max-bs" not in merged
    assert "--quantization fp8" in merged


def test_profile_executor_sanitizes_canonical_extra_server_args(monkeypatch, tmp_path):
    """Canonical extra_server_args must not bypass the profile sanitizer."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    captured: dict[str, str] = {}

    async def _fake_parent(self, ctx):
        captured.update(ctx.task.params)
        return {"status": "succeeded"}

    monkeypatch.setattr(BenchmarkRunExecutor, "__call__", _fake_parent)

    task = SimpleNamespace(
        params={
            "base_extra_args": "--attention-backend AITER",
            "extra_server_args": ("--enable-torch-compile --torch-compile-max-bs 32 --quantization fp8"),
        },
        task_id="t-profile-canonical-sanitize",
    )
    ctx = SimpleNamespace(task=task, extra={"workspace": str(tmp_path / "ws")})

    result = asyncio.run(ProfileExecutor()(ctx))

    assert result["status"] == "succeeded"
    merged = captured["extra_server_args"]
    assert "--enable-torch-compile" not in merged
    assert "--torch-compile-max-bs" not in merged
    assert "--attention-backend AITER" in merged
    assert "--quantization fp8" in merged


def test_profile_executor_merges_current_best_envs(monkeypatch, tmp_path):
    """A refreshed Roofline must launch with the backend env selected by Explore."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    captured: dict[str, object] = {}

    async def _fake_parent(self, ctx):
        captured.update(ctx.task.params)
        return {"status": "succeeded"}

    monkeypatch.setattr(BenchmarkRunExecutor, "__call__", _fake_parent)
    task = SimpleNamespace(
        params={
            "base_extra_envs": {
                "VLLM_ROCM_USE_AITER": "1",
                "SHARED": "base",
            },
            "extra_envs": {
                "VLLM_ROCM_USE_AITER_LINEAR": "1",
                "SHARED": "caller",
            },
        },
        task_id="t-profile-envs",
    )
    ctx = SimpleNamespace(task=task, extra={"workspace": str(tmp_path / "ws")})

    result = asyncio.run(ProfileExecutor()(ctx))

    assert result["status"] == "succeeded"
    assert captured["extra_envs"] == {
        "VLLM_ROCM_USE_AITER": "1",
        "VLLM_ROCM_USE_AITER_LINEAR": "1",
        "SHARED": "caller",
    }


@pytest.mark.asyncio
async def test_roofline_executor_skips_when_framework_atom(monkeypatch, tmp_path):
    """FRAMEWORK=atom attempts the normal roofline profile sub-step."""
    from hyperloom.orchestrator.actions.executors.roofline import (
        RooflineExecutor,
    )

    monkeypatch.setenv("FRAMEWORK", "atom")
    rexec = RooflineExecutor(shared_state=SimpleNamespace(lifecycle=None, phase=""))

    # Sentinel: prove the lazy import / sub-step orchestration is reached.
    from hyperloom.orchestrator.actions.executors import profile as profile_mod

    async def _explode(_ctx):
        raise AssertionError("profile_executor sentinel: sub-step reached under atom")

    monkeypatch.setattr(profile_mod, "profile_executor", _explode)

    task = SimpleNamespace(
        params={},
        task_id="t-atom-roofline",
        idempotency_key="t-atom-roofline",
        requires_lanes=[],
        lease_ttl_sec=0,
    )
    ctx = SimpleNamespace(task=task, lease=None, extra={"session_dir": str(tmp_path)})

    result = await rexec(ctx)
    assert result["status"] == "failed"
    assert result["phase"] == "profile"
    assert "profile_executor raised" in result["error"]


def _native_profile_result(trace: Path) -> dict:
    """What ``ProfileExecutor`` returns for a profiled AgentX round."""
    from hyperloom.common.round_measurement import round_measurement
    from hyperloom.common.tests.test_round_measurement import _agentx
    from inference_suite.contracts import ProfileResult

    profile = ProfileResult(trace_dirs=("profile/torch_trace",))
    return {
        **round_measurement(_agentx(profile=profile), None),
        "status": "succeeded",
        "main_trace_path": str(trace),
        "trace_input_ready": True,
        "launch_evidence_path": "/tmp/profile/launch_evidence.json",
    }


@pytest.mark.asyncio
async def test_native_agentx_profile_promotes_its_trace(session_dir, tmp_path):
    """A profiled replay is diagnostic_only, so the profile lane cannot gate on measurement validity."""
    trace = tmp_path / "rank0.pt.trace.json.gz"
    trace.write_bytes(b"")
    result = _native_profile_result(trace)
    # The premise: this round is deliberately not a valid measurement.
    assert result["diagnostic_only"] is True
    assert result["valid_measurement"] is False

    c = Coordinator(session_dir, backends=_backends_silent())
    assert c.writeback.is_promotable_result("profile", result)

    await c.writeback.promote_to_shared_state("profile", result)

    assert c.shared_state.last_profile_trace == str(trace)
    assert c.shared_state.last_profile_status == "succeeded"


def test_native_agentx_profile_measurement_still_cannot_anchor_a_baseline(session_dir, tmp_path):
    """Accepting the trace must not make the diagnostic number usable as the session anchor."""
    trace = tmp_path / "rank0.pt.trace.json.gz"
    trace.write_bytes(b"")
    result = _native_profile_result(trace)

    c = Coordinator(session_dir, backends=_backends_silent())
    assert not c.writeback.is_promotable_result("baseline", result)
    assert not c.writeback.is_promotable_result("profile", {**result, "measurement_status": "failed"})


@pytest.mark.asyncio
async def test_coordinator_promotes_valid_baseline_even_with_failed_status(session_dir):
    c = Coordinator(session_dir, backends=_backends_silent())
    payload = {
        "status": "failed",
        "output_throughput": 1855.76,
        "completed_requests": 320,
        "workspace": "/tmp/baseline",
        "materialized_config": "/tmp/baseline/config.yaml",
    }
    assert c.writeback.is_promotable_result("baseline", payload)

    await c.writeback.promote_to_shared_state("baseline", payload)

    assert c.shared_state.baseline_tput == pytest.approx(1855.76)
    assert c.shared_state.current_best["tput"] == pytest.approx(1855.76)
    assert c.shared_state.baseline_config_path == "/tmp/baseline/config.yaml"


@pytest.mark.asyncio
async def test_profile_executor_extracts_trace_dir(tmp_path):
    """When the run_dir has profile/torch_trace/*.trace.json.gz, the runner surfaces them in the result."""
    db = SqliteConnection(tmp_path / "x.db")
    locks = SqliteLeaseBackend(db)
    tr = TaskRegistry(db)
    sub = SubAgentRunner(locks, tr, RoundStore(db))

    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True)

    # The workspace must be created inside the fake to count as this run's output.
    ws_name = "run-1"

    async def _fake_baseline(_self, _ctx):
        workspace = output_dir / ws_name
        workspace.mkdir(parents=True, exist_ok=True)
        report_path = workspace / "benchmark_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "success": True,
                    "framework": "sglang",
                    "model": "/path/models/Qwen-Qwen3-8B",
                    "throughput": {
                        "request_throughput": 3.2,
                        "output_throughput": 800.0,
                        "total_token_throughput": 1600.0,
                        "completed_requests": 80,
                        "duration_seconds": 25.0,
                    },
                    "latency": {"ttft": {"mean_ms": 140, "p99_ms": 158}, "e2el": {"mean_ms": 2500, "p99_ms": 2580}},
                }
            )
        )
        trace_dir = RunLayout(workspace).profile_trace_dirs()[0]
        trace_dir.mkdir(parents=True)
        (trace_dir / "177-TP-0-DECODE.trace.json.gz").write_bytes(b"fake-trace")
        (trace_dir / "merged-177.trace.json.gz").write_bytes(b"fake-trace")
        return {
            "status": "succeeded",
            "framework": "sglang",
            "model": "/path/models/Qwen-Qwen3-8B",
            "output_throughput": 800.0,
            "workspace": str(workspace),
            "report_path": str(report_path),
        }

    pe = ProfileExecutor(session_dir=tmp_path / "ignored_root")
    task, _ = await tr.create_or_return_existing(
        TaskSpec(
            kind="profile",
            params={"output_dir": str(output_dir), "config_path": str(_PROFILE_SGLANG_CONFIG)},
            idempotency_key="prof-1",
        ),
    )
    sub.register_executor("profile", pe)
    with patch.object(BenchmarkRunExecutor, "__call__", _fake_baseline):
        res = await sub.run_task(task)

    workspace = output_dir / ws_name
    trace_dir = RunLayout(workspace).profile_trace_dirs()[0]
    merged_trace = trace_dir / "merged-177.trace.json.gz"
    assert res.state == "succeeded"
    assert res.result["framework"] == "sglang"
    assert res.result["trace_dir"] == str(trace_dir)
    assert len(res.result["trace_files"]) == 2
    assert res.result["main_trace_path"] == str(merged_trace)
    assert res.result["profile_trace_selection_reason"] == "merged_trace_preferred"
    db.close()


def _capture_trace_dir(
    tmp_path,
    *,
    cpu_ops: int,
    with_input_dims: int,
    dirname: str = "capture_traces",
) -> object:
    """Write a capture file carrying a chosen number of cpu_op events."""
    import gzip
    import json as _json

    capture = tmp_path / dirname
    capture.mkdir()
    # Shaped like a real Kineto event: ``cpu_op`` is the category and the name is the operator. The old fixture
    # set both keys, which no capture ever does, and that let the check pass here while matching nothing in
    # production.
    events = [{"cat": "cpu_op", "name": "aten::mm"} for _ in range(cpu_ops)]
    for index in range(with_input_dims):
        events[index]["args"] = {"Input Dims": [[1, 2]]}
    if not cpu_ops:
        # ROCm/SGLang logs the same work under its own event names.
        events = [{"name": "sglang_profiler::forward", "cat": "cpu_instant_event"}]
    with gzip.open(capture / "rank0.pt.trace.json.gz", "wt", encoding="utf-8") as fh:
        fh.write(_json.dumps({"traceEvents": events}))
    return capture


def _check_row(health: dict, check_id: str) -> dict:
    return next(row for row in health["checks"] if row["check_id"] == check_id)


def test_zero_cpu_op_is_not_a_failed_input_dims_check(tmp_path):
    """The structured check must not contradict the advisory beside it."""
    from hyperloom.orchestrator.actions.executors import profile as pf

    _capture_trace_dir(tmp_path, cpu_ops=0, with_input_dims=0)
    health = pf._validate_trace_structure(tmp_path, "sglang")

    row = _check_row(health, pf.CHECK_CAPTURE_INPUT_DIMS)
    assert row["status"] == "skipped"
    assert row["skip_reason"]
    assert row["detail"]["input_dims_fraction"] is None
    assert row["detail"]["cpu_op_count"] == 0
    # The advisory still fires, so the condition is not silently dropped.
    assert any("no literal" in issue and "cpu_op" in issue for issue in health["issues"])


def test_a_thin_input_dims_fraction_still_fails_the_check(tmp_path):
    from hyperloom.orchestrator.actions.executors import profile as pf

    _capture_trace_dir(tmp_path, cpu_ops=10, with_input_dims=1)
    health = pf._validate_trace_structure(tmp_path, "sglang")

    assert _check_row(health, pf.CHECK_CAPTURE_INPUT_DIMS)["status"] == "failed"


def test_a_healthy_input_dims_fraction_passes_the_check(tmp_path):
    from hyperloom.orchestrator.actions.executors import profile as pf

    _capture_trace_dir(tmp_path, cpu_ops=10, with_input_dims=10)
    health = pf._validate_trace_structure(tmp_path, "sglang")

    assert _check_row(health, pf.CHECK_CAPTURE_INPUT_DIMS)["status"] == "passed"


@pytest.mark.parametrize("framework", ["atom", "vllm", "sglang"])
def test_only_a_framework_whose_profile_writes_graph_captures_is_failed_for_missing_ones(tmp_path, framework):
    """ATOM's profile passes no --mark-trace (it faults gfx942) and vLLM writes no capture: neither is told to."""
    import shutil

    from hyperloom.orchestrator.actions.executors import profile as pf

    shutil.rmtree(_capture_trace_dir(tmp_path, cpu_ops=10, with_input_dims=10, dirname="graph_capture_profile"))
    health = pf._validate_trace_structure(tmp_path, framework)

    row = _check_row(health, pf.CHECK_CAPTURE_TRACES_PRESENT)
    assert row["status"] == ("failed" if framework == "sglang" else "skipped")
    assert not any("--mark-trace" in issue for issue in health["issues"])
    assert any("subdirectory missing" in issue for issue in health["issues"]) is (framework == "sglang")


def test_upstream_sglang_capture_directory_passes_health_check(tmp_path):
    from hyperloom.orchestrator.actions.executors import profile as pf

    capture = _capture_trace_dir(
        tmp_path,
        cpu_ops=10,
        with_input_dims=10,
        dirname="graph_capture_profile",
    )
    health = pf._validate_trace_structure(tmp_path, "sglang")

    row = _check_row(health, pf.CHECK_CAPTURE_TRACES_PRESENT)
    assert row["status"] == "passed"
    assert row["detail"]["capture_dir"] == str(capture)
    assert health["capture_traces_present"] is True
    assert not any("subdirectory missing" in issue for issue in health["issues"])


def test_empty_capture_traces_dir_beside_a_populated_one_passes_health_check(tmp_path):
    from hyperloom.orchestrator.actions.executors import profile as pf

    (tmp_path / "capture_traces").mkdir()
    capture = _capture_trace_dir(
        tmp_path,
        cpu_ops=10,
        with_input_dims=10,
        dirname="graph_capture_profile",
    )
    health = pf._validate_trace_structure(tmp_path, "sglang")

    row = _check_row(health, pf.CHECK_CAPTURE_TRACES_PRESENT)
    assert row["status"] == "passed"
    assert row["detail"]["capture_dir"] == str(capture)
    assert _check_row(health, pf.CHECK_CAPTURE_INPUT_DIMS)["status"] == "passed"
    assert not any("exists but is empty" in issue for issue in health["issues"])


def test_capture_dirs_that_are_all_empty_still_fail_the_health_check(tmp_path):
    from hyperloom.orchestrator.actions.executors import profile as pf

    (tmp_path / "capture_traces").mkdir()
    (tmp_path / "graph_capture_profile").mkdir()
    health = pf._validate_trace_structure(tmp_path, "sglang")

    assert _check_row(health, pf.CHECK_CAPTURE_TRACES_PRESENT)["status"] == "failed"
    assert any("capture_traces/ exists but is empty" in issue for issue in health["issues"])


@pytest.mark.asyncio
async def test_trace_analyze_handler_missing_trace_input(session_dir):
    res = await ta.trace_analyze_handler({}, session_dir=session_dir)
    assert res["status"] == "failed"
    assert "trace_input" in res["error"]


# trace_health_warnings must reach the Orchestration LLM.


def test_record_trace_analyze_persists_trace_health_warnings(session_dir):
    """``record_trace_analyze`` keeps ``trace_health_warnings`` verbatim in ``last_trace_analyze`` for next-tick rendering."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session_dir)
    warning = {
        "code": "high_gpu_idle_pct",
        "severity": "warning",
        "idle_pct": 35.0,
        "threshold_pct": 20.0,
        "source": "/tmp/x/analysis.md",
        "message": "high idle",
    }
    state.record_trace_analyze(
        {"trace_input": "/tmp/trace"},
        {
            "status": "ok",
            "hot_kernels": [],
            "trace_health_warnings": [warning],
        },
    )
    assert state.last_trace_analyze["trace_health_warnings"] == [warning]


def test_record_trace_analyze_defaults_warnings_to_empty_list(session_dir):
    """Steady-state: the cached entry exposes ``trace_health_warnings`` as an empty list, not an absent field."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session_dir)
    state.record_trace_analyze(
        {"trace_input": "/tmp/trace"},
        {
            "status": "ok",
            "hot_kernels": [{"kernel_id": "k1", "reusable_native_kernel": True}],
        },
    )
    assert state.last_trace_analyze["trace_health_warnings"] == []


def test_record_select_kernels_filters_invalid_warning_entries(session_dir):
    """Defensive: only well-formed warning dicts with a ``code`` key are accepted into ``last_trace_analyze``."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session_dir)
    state.record_trace_analyze(
        {"trace_input": "/tmp/trace"},
        {
            "status": "ok",
            "hot_kernels": [],
            "trace_health_warnings": [
                "not-a-dict",
                {"severity": "warning"},  # missing 'code'
                {"code": "high_gpu_idle_pct", "idle_pct": 30.0, "threshold_pct": 20.0},
                None,
            ],
        },
    )
    warnings = state.last_trace_analyze["trace_health_warnings"]
    assert len(warnings) == 1
    assert warnings[0]["code"] == "high_gpu_idle_pct"


def test_format_last_trace_analyze_renders_idle_warning_inline(session_dir):
    """Prompt rendering: a persisted idle warning surfaces inline with its numeric context."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session_dir)
    state.record_trace_analyze(
        {"trace_input": "/tmp/trace.json.gz"},
        {
            "status": "ok",
            "hot_kernels": [],
            "trace_health_warnings": [
                {
                    "code": "high_gpu_idle_pct",
                    "severity": "warning",
                    "idle_pct": 60.5,
                    "threshold_pct": 20.0,
                    "source": "/tmp/x/analysis.md",
                    "message": "high idle",
                }
            ],
        },
    )
    rendered = state._format_trace_analyze_blob(state.last_trace_analyze)
    assert "high_gpu_idle_pct" in rendered
    assert "60.5%" in rendered
    assert "20.0%" in rendered
    assert "warnings=[" in rendered


def test_format_last_trace_analyze_renders_low_compute_warning_numbers(session_dir):
    """The compact line must carry the numbers the Coordinator routes on."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session_dir)
    state.record_trace_analyze(
        {"trace_input": "/tmp/trace.json.gz"},
        {
            "status": "ok",
            "hot_kernels": [],
            "trace_health_warnings": [
                {
                    "code": "low_gpu_compute_pct",
                    "severity": "warning",
                    "compute_pct": 3.99,
                    "threshold_pct": 10.0,
                    "exposed_comm_pct": 95.99,
                    "source": "/tmp/x/analysis.md",
                    "message": "low compute",
                }
            ],
        },
    )
    rendered = state._format_trace_analyze_blob(state.last_trace_analyze)
    assert "low_gpu_compute_pct(" in rendered
    assert "compute=3.99%" in rendered
    assert "exposed_comm=95.99%" in rendered
    assert "threshold=10.0%" in rendered


def test_format_last_trace_analyze_renders_both_gate_warnings(session_dir):
    """Both gates can fire on one window; neither may erase the other's numbers."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session_dir)
    state.record_trace_analyze(
        {"trace_input": "/tmp/trace.json.gz"},
        {
            "status": "ok",
            "hot_kernels": [],
            "trace_health_warnings": [
                {"code": "high_gpu_idle_pct", "severity": "warning", "idle_pct": 95.0, "threshold_pct": 80.0},
                {"code": "low_gpu_compute_pct", "severity": "warning", "compute_pct": 3.0, "threshold_pct": 10.0},
            ],
        },
    )
    rendered = state._format_trace_analyze_blob(state.last_trace_analyze)
    assert "high_gpu_idle_pct(idle=95.0%,threshold=80.0%)" in rendered
    assert "low_gpu_compute_pct(compute=3.0%,threshold=10.0%)" in rendered


def test_format_last_trace_analyze_renders_failure_warning_with_rc(session_dir):
    """Tool-failure warning carries ``returncode``; the prompt must surface ``rc=N`` to distinguish a crash from a benign skip."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session_dir)
    state.record_trace_analyze(
        {"trace_input": "/tmp/trace"},
        {
            "status": "ok",
            "hot_kernels": [],
            "trace_health_warnings": [
                {
                    "code": "trace_analysis_failed",
                    "severity": "warning",
                    "returncode": 1,
                    "error": "RuntimeError: …",
                    "message": "trace analysis failed",
                }
            ],
        },
    )
    rendered = state._format_trace_analyze_blob(state.last_trace_analyze)
    assert "trace_analysis_failed" in rendered
    assert "rc=1" in rendered


def test_format_last_trace_analyze_omits_warnings_suffix_in_steady_state(session_dir):
    """Format-stability guard: with no warnings, the prompt line must NOT gain a ``warnings=[]`` suffix (snapshot tests pin the legacy format)."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session_dir)
    state.record_trace_analyze(
        {"trace_input": "/tmp/trace"},
        {
            "status": "ok",
            "hot_kernels": [{"kernel_id": "k1", "reusable_native_kernel": True}],
        },
    )
    rendered = state._format_trace_analyze_blob(state.last_trace_analyze)
    assert "warnings=" not in rendered, "no warnings → no warnings= suffix; this keeps existing prompt snapshots stable"


# Coordinator — REQUEST programmatic handler integration
@pytest.mark.asyncio
async def test_coordinator_request_integrate_uses_handler(session_dir):
    """REQUEST{kind=integrate} runs the registered handler programmatically and emits RESPONSE without the Kernel LLM."""
    c = Coordinator(session_dir, backends=_backends_silent())
    c.shared_state.baseline_tput = 1234.5

    captured: dict = {}

    async def fake_handler(payload, *, session_dir, native=None):
        captured["payload"] = payload
        captured["session_dir"] = session_dir
        return {"status": "ok", "decision": "NEEDS_REVIEW", "kernel_id": "k009"}

    with patch.dict(krh.KERNEL_REQUEST_HANDLERS, {"integrate": fake_handler}):
        try:
            await c.router.handle_intent(
                "orchestration",
                Intent(
                    type=IntentType.REQUEST,
                    payload={
                        "target_agent": "kernel_agent",
                        "kind": "integrate",
                        "params": {"kernel_id": "k009", "patch_path": str(session_dir / "k009.py")},
                    },
                ),
            )
            req_msgs = await c.bus.tail(topic="request")
            assert req_msgs, "request must be mirrored to kernel inbox"

            resp_msgs = await c.bus.tail(topic="response")
            assert resp_msgs, "handler must emit RESPONSE without LLM"
            r = resp_msgs[0]
            assert r.from_agent == "kernel_agent"
            assert r.payload["kind"] == "integrate_done"
            assert r.payload["status"] == "ok"
            assert r.payload["result"]["kernel_id"] == "k009"
            assert r.payload["source"] == "programmatic_handler"

            # And the handler did receive merged payload (params flattened in).
            assert captured["payload"].get("patch_path") == str(session_dir / "k009.py")
            assert captured["session_dir"] == session_dir
        finally:
            await c.stop()


@pytest.mark.asyncio
async def test_coordinator_auto_reject_answers_in_one_envelope(session_dir):
    """A request the coordinator refuses after recording it is answered in the envelope a handler's result is."""
    payload = {"target_agent": "kernel_agent", "kind": "integrate"}
    c = Coordinator(session_dir, backends=_backends_silent())
    try:
        c.shared_state.kernel_enabled = False
        c.shared_state.baseline_tput = 1234.5
        await c.router.handle_intent("orchestration", Intent(type=IntentType.REQUEST, payload=dict(payload)))

        requests = [m for m in await c.bus.tail(topic="request") if m.to_agent == payload["target_agent"]]
        responses = await c.bus.tail(topic="response")
        assert requests, "the request must be recorded on the bus before it is refused"
        assert responses, "a refusal must answer the request"
        reply = responses[0]
        assert reply.from_agent == payload["target_agent"]
        assert reply.payload["kind"] == f"{payload['kind']}_done"
        assert reply.payload["status"] == "failed"
        assert reply.payload["source"] == "coordinator_auto_reject"
        assert reply.payload["result"]["status"] == "failed"
        assert reply.payload["result"]["error_class"] == "agent_disabled"
        assert c.shared_state.last_action_failures[-1]["error_class"] == "agent_disabled"
    finally:
        await c.stop()


@pytest.mark.asyncio
async def test_a_padded_target_agent_reaches_its_handler(session_dir):
    """PolicyGate admits the stripped target, so the router has to route on the same name it admitted."""
    c = Coordinator(session_dir, backends=_backends_silent())
    c.shared_state.baseline_tput = 1234.5

    async def fake_handler(payload, *, session_dir, native=None):
        return {"status": "ok", "decision": "NEEDS_REVIEW", "kernel_id": "k009"}

    with patch.dict(krh.KERNEL_REQUEST_HANDLERS, {"integrate": fake_handler}):
        try:
            await c.router.handle_intent(
                "orchestration",
                Intent(type=IntentType.REQUEST, payload={"target_agent": "  kernel_agent  ", "kind": "integrate"}),
            )

            responses = await c.bus.tail(topic="response")
            assert responses, "the request must be answered"
            assert responses[0].payload["source"] == "programmatic_handler"
            assert responses[0].from_agent == "kernel_agent"
        finally:
            await c.stop()


@pytest.mark.asyncio
async def test_coordinator_request_handler_exception_recorded(session_dir):
    """Handler crashes → RESPONSE.status='failed' + error_class set."""
    c = Coordinator(session_dir, backends=_backends_silent())
    c.shared_state.baseline_tput = 1234.5

    async def bad_handler(payload, *, session_dir, native=None):
        raise RuntimeError("boom")

    with patch.dict(krh.KERNEL_REQUEST_HANDLERS, {"integrate": bad_handler}):
        try:
            await c.router.handle_intent(
                "orchestration",
                Intent(
                    type=IntentType.REQUEST,
                    payload={"target_agent": "kernel_agent", "kind": "integrate"},
                ),
            )
            resp_msgs = await c.bus.tail(topic="response")
            assert resp_msgs
            r = resp_msgs[0]
            assert r.payload["status"] == "failed"
            assert r.payload["result"]["error_class"] == "handler_exception"
            assert "boom" in r.payload["result"]["error"]
        finally:
            await c.stop()


@pytest.mark.asyncio
async def test_an_integrate_request_reaches_its_handler_with_the_base_tput_it_named(
    session_dir,
):
    """The router hands the request's ``base_tput`` to the handler, which defaults one only when none was given."""
    c = Coordinator(session_dir, backends=_backends_silent())
    c.shared_state.baseline_tput = 4319.5
    c.shared_state.last_profile_trace = "/path/trace/x.json.gz"
    c.shared_state.last_trace_analyze = {
        "trace_input": "/path/trace/x.json.gz",
        "candidates_path": "/path/cached/candidates.json",
    }
    c.shared_state.last_select_kernels = dict(c.shared_state.last_trace_analyze)
    c.shared_state.current_best = {"action": "backends", "tput": 4500.0}

    captured: dict = {}

    async def fake_handler(payload, *, session_dir, **kwargs):
        captured["payload"] = dict(payload)
        return {"status": "ok", "decision": "NEEDS_REVIEW", "new_tput": 4400.0, "gain_pct": 0.0, "kernel_id": "k009"}

    with patch.dict(krh.KERNEL_REQUEST_HANDLERS, {"integrate": fake_handler}):
        try:
            await c.router.handle_intent(
                "orchestration",
                Intent(
                    type=IntentType.REQUEST,
                    payload={
                        "target_agent": "kernel_agent",
                        "kind": "integrate",
                        "params": {
                            "kernel_id": "k009",
                            "patch_path": str(session_dir / "k009.py"),
                            "target_file": str(session_dir / "rmsnorm.py"),
                            "base_tput": 4200.0,  # operator override
                        },
                    },
                ),
            )
        finally:
            await c.stop()

    assert captured["payload"]["base_tput"] == 4200.0


@pytest.fixture
def _candidates_factory(tmp_path):
    """Write a kernel_candidates.json fixture and return its path."""

    def _make(hot_kernels, task_groups=None):
        path = tmp_path / "kernel_candidates.json"
        path.write_text(
            json.dumps(
                {
                    "hot_kernels": hot_kernels,
                    "task_groups": task_groups or [],
                    "reusable_native_kernel_ids": [],
                }
            )
        )
        return str(path)

    return _make


def test_an_integrate_naming_only_a_kernel_id_resolves_any_queued_keep(session_dir):
    """A bare ``{kernel_id}`` integrate reaches the queued KEEP's patch and source, not just the strongest one's."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState.load_or_init(session_dir)
    seed_kernel_keep(state, "k009", micro=4.13, source_file="/p/rmsnorm.py", artifact="/tmp/k009.py")
    seed_kernel_keep(state, "k001", micro=2.0, source_file="/p/moe_op.py", artifact="/tmp/k001.py")
    state.save(session_dir)

    payload = integrate_payload._fill_integrate_defaults_from_state(
        {"kernel_id": "k001", "base_tput": 4500.0}, session_dir=session_dir
    )
    resolved, missing = integrate_payload._resolve_integrate_payload(payload, session_dir=session_dir)

    assert missing is None, missing
    assert resolved.get("patch_path") == "/tmp/k001.py"
    assert resolved.get("source_file") == "/p/moe_op.py"


def _gz_trace(path: Path, payload_bytes: int) -> Path:
    """Write a ``*.trace.json.gz`` of roughly the requested size."""
    import gzip

    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        json.dump({"traceEvents": [{"n": "x" * payload_bytes}]}, fh)
    return path


def test_trace_files_for_dir_excludes_capture_sidecars(tmp_path):
    trace_dir = tmp_path / "torch_trace"
    capture = _gz_trace(trace_dir / "zzz_rank_0.trace.json.gz", 40_000)
    _gz_trace(trace_dir / "capture_traces" / "aaa_graph_capture_0.pt.trace.json.gz", 32)

    assert _trace_files_for_dir(trace_dir) == [capture]


def test_certificate_selects_the_trace_profile_hands_the_analysis(tmp_path):
    trace_dir = RunLayout(tmp_path).profile_trace_dirs()[0]
    _gz_trace(trace_dir / "merged-a.trace.json.gz", 32)
    _gz_trace(trace_dir / "merged-b.trace.json.gz", 40_000)
    result: dict = {}
    _record_workspace_traces(result, str(tmp_path), "sglang")

    assert result["trace_validate"]["trace_dir_level"]["selected_path"] == result["main_trace_path"]


def test_trace_files_for_dir_orders_by_size_not_name(tmp_path):
    """Size ordering, so the fallback does not depend on a naming rule."""
    trace_dir = tmp_path / "torch_trace"
    small = _gz_trace(trace_dir / "aaa_first_by_name.trace.json.gz", 16)
    large = _gz_trace(trace_dir / "zzz_last_by_name.trace.json.gz", 60_000)

    found = _trace_files_for_dir(trace_dir)

    assert found == [large, small]


@pytest.mark.parametrize(
    ("relative_path", "rank"),
    [
        ("177-TP-0-DECODE.trace.json.gz", 0),
        ("worker-rank-3.pt.trace.json.gz", 3),
        ("worker-rank0.pt.trace.json.gz", 0),
        ("dp0_pp0_tp0_dcp0_ep0_rank0.1787293265778058798.pt.trace.json.gz", 0),
        ("dp0_pp0_tp7_dcp0_ep7_rank7.1787293266292722593.pt.trace.json.gz", 7),
        ("dp1_pp0_tp0_dcp0_ep0_rank8.1787293265008841647.pt.trace.json.gz", 8),
        ("dp1_pp0_tp3_dcp0_ep3_rank11.1787293275126074931.pt.trace.json.gz", 11),
        ("rank_5/trace.pt.trace.json.gz", 5),
        ("rank_5/worker-TP-3.pt.trace.json.gz", 3),
        ("model-tp8.trace.json.gz", None),
        ("benchmark_sglang_tp_8/torch_trace/trace.pt.trace.json.gz", None),
        ("merged-177.trace.json.gz", None),
    ],
)
def test_trace_rank_supports_framework_naming(relative_path, rank):
    assert _trace_rank(Path(relative_path)) == rank
