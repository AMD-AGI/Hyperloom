# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ProfileExecutor + kernel REQUEST programmatic handler tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


from hyperloom.rounds.workload.workload_envs import (
    BenchmarkTarget,
    default_baseline_config,
    LaunchLayer,
    materialize_benchmark_config,
    MaterializeOptions,
    WorkloadShape,
)
from hyperloom.trace_analysis._trace_rank import trace_rank as _trace_rank
from hyperloom.rounds.shipped_configs import SHIPPED_CONFIGS_DIR

_PROFILE_SGLANG_CONFIG = SHIPPED_CONFIGS_DIR / "profile_sglang.yaml"
_PROFILE_VLLM_CONFIG = SHIPPED_CONFIGS_DIR / "profile_vllm.yaml"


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


# trace_health_warnings must reach the Orchestration LLM.


def _gz_trace(path: Path, payload_bytes: int) -> Path:
    """Write a ``*.trace.json.gz`` of roughly the requested size."""
    import gzip

    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        json.dump({"traceEvents": [{"n": "x" * payload_bytes}]}, fh)
    return path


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
