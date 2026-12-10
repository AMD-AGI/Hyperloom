# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Native AgentX contracts through real CLI, materialization and result boundaries."""

import json
from pathlib import Path

import pytest
import yaml

from hyperloom.common.benchmark_config import BENCHMARK_CONFIG_ENV
from hyperloom.inference_optimizer.cli.benchmark_config import bind_benchmark, configure_benchmark
from hyperloom.inference_optimizer.cli.parser import _build_parser
from hyperloom.rounds.grid.grid_runner import GridVariant, build_variant_yaml, GridRecipe
from hyperloom.rounds.workload.workload_envs import (
    BenchmarkTarget,
    LaunchLayer,
    materialize_benchmark_config,
    MaterializeOptions,
    prepare_grid_benchmark_config,
    WorkloadShape,
)
from hyperloom.rounds.agentx_point import bind_source_evidence, enable_profile
from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR
from hyperloom.orchestrator.state.tests._session_base import freeze_session_base


def load_benchmark(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["benchmark"]


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.delenv("HYPERLOOM_AGENTX", raising=False)
    monkeypatch.delenv("HYPERLOOM_AGENTIC_BACKEND", raising=False)
    monkeypatch.setenv(BENCHMARK_CONFIG_ENV, "")
    path = tmp_path / "workload.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": "sglang",
                    "model": "Qwen/Qwen3-0.6B",
                    "precision": "bf16",
                    "runner_type": "mi355x",
                    "docker_image": "example/sglang:pinned",
                    "agentx": {"enabled": True, "mode": "canonical"},
                    "envs": {"TP": "1", "EP_SIZE": "1", "CONC": "8"},
                    "profiler": {"torch_profiler": {"enabled": False, "num_steps": 5, "num_profiles": 1}},
                }
            }
        )
    )
    return path


def test_yaml_binds_workload_and_is_snapshotted(source, tmp_path):
    args = _build_parser().parse_args(["optimize", "--benchmark-config", str(source)])
    configure_benchmark(args)
    assert (args.framework, str(args.model), args.tp, args.ep, args.conc) == ("sglang", "Qwen/Qwen3-0.6B", 1, 1, 8)
    assert args.enable_conc_sweep is True
    session = tmp_path / "session"
    session.mkdir()
    bind_benchmark(session, args)
    assert (session / "benchmark.yaml").read_text() == source.read_text()


def test_agentx_switch_accepts_explicit_yaml(source, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_AGENTX", "1")
    args = _build_parser().parse_args(["optimize", "--benchmark-config", str(source)])
    configure_benchmark(args)
    assert args.conc == 8


def test_materializer_does_not_turn_native_workload_into_synthetic(source, tmp_path, monkeypatch):
    monkeypatch.setenv("ISL", "1")
    monkeypatch.setenv("OSL", "1")
    monkeypatch.setenv("CONC", "64")
    rendered = materialize_benchmark_config(
        source,
        tmp_path / "round",
        launch=LaunchLayer(extra_server_args="--disable-cuda-graph", extra_envs={"SGLANG_TEST": "1"}),
        target=BenchmarkTarget(gpu_type="mi300x"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    bench = load_benchmark(rendered)
    assert bench["runner_type"] == "mi355x"
    assert "benchmark_script" not in bench
    assert bench["envs"] == {"TP": "1", "EP_SIZE": "1", "CONC": "8", "RUN_EVAL": "false"}
    launch = bench["agentx"]["launch_overrides"]
    assert launch["append_args"] == ["--disable-cuda-graph"]
    assert launch["env"] == {"SGLANG_TEST": "1", "AITER_LOG_TUNED_CONFIG": "1"}


def test_grid_composes_accepted_launch_then_candidate(source, tmp_path):
    base = materialize_benchmark_config(
        source,
        tmp_path / "base",
        launch=LaunchLayer(extra_server_args="--chunked-prefill-size 4096", extra_envs={"SGLANG_TEST": "1"}),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    variant = GridVariant("candidate", "--chunked-prefill-size 2048", {"SGLANG_NEXT": "1"}, unset_envs=["SGLANG_TEST"])
    candidate = build_variant_yaml(GridRecipe(base_yaml_path=base), variant, output_subdir=tmp_path / "candidate")
    launch = load_benchmark(candidate)["agentx"]["launch_overrides"]
    assert launch["append_args"] == ["--chunked-prefill-size", "2048"]
    assert launch["env"] == {"AITER_LOG_TUNED_CONFIG": "1", "SGLANG_NEXT": "1"}
    assert launch["unset_env"] == ["SGLANG_TEST"]
    base_env = load_benchmark(base)["agentx"]["launch_overrides"]["env"]
    assert base_env == {"SGLANG_TEST": "1", "AITER_LOG_TUNED_CONFIG": "1"}


def test_a_candidate_that_unsets_hit_logging_runs_without_it(source, tmp_path):
    """Every round logs aiter's tuned-config hits unless a candidate removes the flag itself."""
    base = materialize_benchmark_config(source, tmp_path / "base", options=MaterializeOptions(shape=WorkloadShape()))
    variant = GridVariant("quiet", "", {}, unset_envs=["AITER_LOG_TUNED_CONFIG"])
    candidate = build_variant_yaml(GridRecipe(base_yaml_path=base), variant, output_subdir=tmp_path / "candidate")
    launch = load_benchmark(candidate)["agentx"]["launch_overrides"]
    assert (launch["env"], launch["unset_env"]) == ({}, ["AITER_LOG_TUNED_CONFIG"])


def test_a_native_round_with_no_tuned_hit_is_graded_zero_hit(source, tmp_path):
    """The candidate env does not name the flag; the server the round launches logs hits, so no hit is a zero hit."""
    from hyperloom.orchestrator.kernel.gemm_shape_coverage import aiter_log_tuned_config_enabled
    from hyperloom.orchestrator.measurement.apply_verification import verify_applied

    tuned = "/work/bf16_tuned_gemm.csv"
    candidate_env = {"AITER_CONFIG_GEMM_BF16": tuned}
    rendered = materialize_benchmark_config(
        source,
        tmp_path / "round",
        launch=LaunchLayer(extra_envs=candidate_env),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    assert load_benchmark(rendered)["agentx"]["launch_overrides"]["env"]["AITER_LOG_TUNED_CONFIG"] == "1"
    miss = (
        "[aiter] shape is M:15, N:4096, K:4096 dtype='torch.bfloat16' otype='torch.bfloat16' bias=False, "
        f"scaleAB=False, bpreshuffle=False, not found tuned config in {tuned}"
    )
    server_log = tmp_path / "server.log"
    server_log.write_text(miss + "\n", encoding="utf-8")

    verdict = verify_applied(
        server_log,
        [tuned],
        hit_logging=aiter_log_tuned_config_enabled(candidate_env),
        runtime_table_names=["bf16_tuned_gemm.csv"],
    )

    assert verdict.verdict == "zero_hit" and verdict.blocks_keep


@pytest.mark.parametrize("seeded", [False, True], ids=["no-overrides", "cli-generated"])
def test_pre_baseline_candidate_carries_operator_server_args(source, tmp_path, monkeypatch, seeded):
    if seeded:
        config = yaml.safe_load(source.read_text())
        # The shape write_agentx_benchmark writes for a session driven by workload flags.
        config["benchmark"]["agentx"]["launch_overrides"] = {"version": 1}
        source.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_SERVER_ARGS", "--max-num-seqs 16")
    base = prepare_grid_benchmark_config(
        source, tmp_path / "integrate", options=MaterializeOptions(shape=WorkloadShape())
    )
    candidate = build_variant_yaml(
        GridRecipe(base_yaml_path=base),
        GridVariant("candidate", "--language-model-only", {}),
        output_subdir=tmp_path / "candidate",
    )
    argv = load_benchmark(candidate)["agentx"]["launch_overrides"]["append_args"]
    assert argv == ["--max-num-seqs", "16", "--language-model-only"]
    assert (
        prepare_grid_benchmark_config(base, tmp_path / "next", options=MaterializeOptions(shape=WorkloadShape()))
        == base
    )


@pytest.mark.parametrize("option", ["--cuda-graph-max-bs", "-tp"])
@pytest.mark.parametrize("appended", [True, False])
def test_grid_ablation_removes_the_option_from_its_owning_layer(source, tmp_path, appended, option):
    """An option the accepted layer appends is dropped from it; any other is left for the base to remove."""
    base = materialize_benchmark_config(source, tmp_path / "base", options=MaterializeOptions(shape=WorkloadShape()))
    candidate = build_variant_yaml(
        GridRecipe(base_yaml_path=base, base=LaunchLayer(extra_server_args=f"{option}=256" if appended else "")),
        GridVariant("ablate", "--mem-fraction-static 0.85", {}, remove_args=[option]),
        output_subdir=tmp_path / "candidate",
    )
    overrides = load_benchmark(candidate)["agentx"]["launch_overrides"]
    assert overrides["append_args"] == ["--mem-fraction-static", "0.85"]
    assert overrides["remove_args"] == ([] if appended else [option])


def test_the_session_base_replaces_the_recipe_argv_once_and_candidates_compose_above_it(source, tmp_path, monkeypatch):
    session = tmp_path / "session"
    session.mkdir()
    monkeypatch.setenv(ENV_CURRENT_SESSION_DIR, str(session))
    freeze_session_base(session, args=("--mem-fraction-static", "0.8"), env={"SGLANG_USE_AITER": "1"})

    accepted = materialize_benchmark_config(
        source,
        tmp_path / "accepted",
        launch=LaunchLayer(extra_server_args="--chunked-prefill-size 4096"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    launch = load_benchmark(accepted)["agentx"]["launch_overrides"]
    assert launch["replace_args"] is True
    assert launch["append_args"] == ["--mem-fraction-static", "0.8", "--chunked-prefill-size", "4096"]
    assert launch["env"] == {"SGLANG_USE_AITER": "1", "AITER_LOG_TUNED_CONFIG": "1"}

    candidate = materialize_benchmark_config(
        accepted,
        tmp_path / "candidate",
        launch=LaunchLayer(extra_server_args="--max-running-requests 64"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    argv = load_benchmark(candidate)["agentx"]["launch_overrides"]["append_args"]
    assert argv == ["--mem-fraction-static", "0.8", "--chunked-prefill-size", "4096", "--max-running-requests", "64"]


def test_recipe_removal_survives_readding_and_ablating_an_override(source, tmp_path):
    base = materialize_benchmark_config(
        source,
        tmp_path / "base",
        launch=LaunchLayer(remove_args=["--cuda-graph-max-bs"], extra_server_args="--cuda-graph-max-bs 256"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    candidate = build_variant_yaml(
        GridRecipe(base_yaml_path=base),
        GridVariant("ablate", "", {}, remove_args=["--cuda-graph-max-bs"]),
        output_subdir=tmp_path / "candidate",
    )
    overrides = load_benchmark(candidate)["agentx"]["launch_overrides"]
    assert overrides["append_args"] == []
    assert overrides["remove_args"] == ["--cuda-graph-max-bs"]


def test_removal_carrying_a_value_reaches_agentx_as_a_bare_option_name(source, tmp_path):
    base = materialize_benchmark_config(source, tmp_path / "base", options=MaterializeOptions(shape=WorkloadShape()))
    candidate = build_variant_yaml(
        GridRecipe(base_yaml_path=base),
        GridVariant(
            "uncapped_decode",
            "",
            {},
            remove_args=["--cuda-graph-max-bs-decode 64", "--cuda-graph-max-bs=128"],
        ),
        output_subdir=tmp_path / "candidate",
    )
    removals = load_benchmark(candidate)["agentx"]["launch_overrides"]["remove_args"]
    # AgentX rejects a configuration whose removal carries its value, so each entry is one bare long option name.
    assert removals == ["--cuda-graph-max-bs", "--cuda-graph-max-bs-decode"]
    assert all(entry == entry.strip() and " " not in entry and entry.startswith("--") for entry in removals)


def test_source_evidence_is_taken_after_application_and_survives_materialization(source, tmp_path):
    root = tmp_path / "framework"
    root.mkdir()
    module = root / "kernel.py"
    module.write_text("new kernel")
    patch = tmp_path / "candidate.patch"
    patch.write_text(
        "diff --git a/kernel.py b/kernel.py\n--- a/kernel.py\n+++ b/kernel.py\n@@ -1 +1 @@\n-old\n+new kernel\n"
    )
    rendered = materialize_benchmark_config(source, tmp_path / "run", options=MaterializeOptions(shape=WorkloadShape()))
    bind_source_evidence(rendered, [{"framework_root": str(root), "patch_file": str(patch)}])
    evidence = load_benchmark(rendered)["agentx"]["launch_overrides"]["source_files"]
    assert str(module) in evidence
    next_round = materialize_benchmark_config(
        rendered,
        tmp_path / "next",
        launch=LaunchLayer(extra_server_args="--disable-cuda-graph"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    assert load_benchmark(next_round)["agentx"]["launch_overrides"]["source_files"] == evidence


def test_profile_uses_same_workload(source, tmp_path):
    rendered = materialize_benchmark_config(
        source, tmp_path / "profile", options=MaterializeOptions(shape=WorkloadShape())
    )
    enable_profile(rendered)
    bench = load_benchmark(rendered)
    torch_profiler = bench["profiler"]["torch_profiler"]
    assert torch_profiler["enabled"] is True
    assert torch_profiler["num_profiles"] == 1
    assert torch_profiler["num_steps"] == 5
    assert torch_profiler["start_seconds"] == 300
    assert torch_profiler["interval_seconds"] == 900
    assert "PROFILE_EXTRA_BODY" not in bench["envs"]
    assert bench["model"] == "Qwen/Qwen3-0.6B"
    assert str(bench["envs"]["CONC"]) == "8"
    assert "OSL" not in bench["envs"]
    assert load_benchmark(source)["profiler"]["torch_profiler"] == {
        "enabled": False,
        "num_steps": 5,
        "num_profiles": 1,
    }


# vLLM server args of CI workloads (capture-size lists shortened): Hyperloom writes a JSON value as one unquoted token.
_CI_JSON_ARGS = {
    "DeepSeek-V4.1-Flash": (
        "--language-model-only --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice "
        "--moe-backend aiter --max-num-seqs 128 --max-num-batched-tokens 16384 "
        '--speculative-config {"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic",'
        '"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}'
    ),
    "Kimi-K3": (
        "--moe-backend auto --load-format fastsafetensors --tool-call-parser kimi_k3 --kv-cache-dtype fp8 "
        '--attention-config {"mla_prefill_backend":"ROCM_AITER_FA"} --max-num-seqs 8 '
        '--compilation-config {"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","max_cudagraph_capture_size":48,'
        '"custom_ops":["+fused_rms_norm_gated"],"cudagraph_capture_sizes":[2,3,4,5,6,7,8,16,32,48]} '
        '--speculative-config {"model":"/models/Kimi-K3-DSpark","num_speculative_tokens":5,'
        '"method":"dspark","attention_backend":"ROCM_AITER_MLA","kv_cache_dtype":"fp8",'
        '"draft_sample_method":"probabilistic","rejection_sample_method":"block"}'
    ),
    "MiniMax-M3-MXFP4": (
        "--block-size 128 --enable-chunked-prefill "
        '--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64,128]} '
        '--attention-backend ROCM_AITER_UNIFIED_ATTN --attention-config {"indexer_kv_dtype":"fp8"} '
        '--default-chat-template-kwargs {"thinking_mode":"enabled"} --max-num-seqs 64 '
        '--speculative-config {"method":"eagle3","model":"/models/MiniMax-M3-EAGLE3-GQA",'
        '"num_speculative_tokens":3,"attention_backend":"ROCM_AITER_UNIFIED_ATTN","rejection_sample_method":"synthetic",'
        '"synthetic_acceptance_length":2.78}'
    ),
}


def _json_values(argv):
    return {argv[i - 1]: json.loads(token) for i, token in enumerate(argv) if token.startswith(("{", "["))}


@pytest.fixture
def vllm_source(source):
    config = yaml.safe_load(source.read_text())
    config["benchmark"]["framework"] = "vllm"
    source.write_text(yaml.safe_dump(config))
    return source


@pytest.mark.parametrize("args", list(_CI_JSON_ARGS.values()), ids=list(_CI_JSON_ARGS))
def test_json_server_args_survive_every_native_composition(vllm_source, tmp_path, args):
    from hyperloom.rounds.agentx_point import apply_native_runtime

    base = materialize_benchmark_config(
        vllm_source,
        tmp_path / "base",
        launch=LaunchLayer(extra_server_args=args),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    assert load_benchmark(base)["agentx"]["launch_overrides"]["append_args"] == args.split(" ")
    bind_source_evidence(base, [])
    apply_native_runtime(base, {})
    assert load_benchmark(base)["agentx"]["launch_overrides"]["append_args"] == args.split(" ")

    candidate = build_variant_yaml(
        GridRecipe(base_yaml_path=base),
        GridVariant("candidate", "--max-num-seqs 32", {}),
        output_subdir=tmp_path / "candidate",
    )
    argv = load_benchmark(candidate)["agentx"]["launch_overrides"]["append_args"]
    assert _json_values(argv) == _json_values(args.split(" "))
    assert argv[argv.index("--max-num-seqs") + 1] == "32"
    again = build_variant_yaml(
        GridRecipe(base_yaml_path=candidate), GridVariant("again", "", {}), output_subdir=tmp_path / "again"
    )
    assert load_benchmark(again)["agentx"]["launch_overrides"]["append_args"] == argv


@pytest.mark.parametrize(
    "args",
    ["--foo a'b", '--default-chat-template-kwargs {"system":"it\'s"}'],
    ids=["plain", "json"],
)
def test_a_value_with_a_single_quote_survives_repeated_native_composition(vllm_source, tmp_path, args):
    from hyperloom.rounds.agentx_point import apply_native_runtime

    argv = args.split(" ")
    base = materialize_benchmark_config(
        vllm_source,
        tmp_path / "base",
        launch=LaunchLayer(extra_server_args=args),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    for _ in range(2):
        bind_source_evidence(base, [])
        apply_native_runtime(base, {})
        assert load_benchmark(base)["agentx"]["launch_overrides"]["append_args"] == argv
    candidate = build_variant_yaml(
        GridRecipe(base_yaml_path=base),
        GridVariant("candidate", "--max-num-seqs 32", {}),
        output_subdir=tmp_path / "candidate",
    )
    assert load_benchmark(candidate)["agentx"]["launch_overrides"]["append_args"] == [*argv, "--max-num-seqs", "32"]


@pytest.mark.parametrize("token", ["my model", "", "'quoted'"], ids=["space", "empty", "quoted"])
def test_an_accepted_token_that_is_not_one_argv_token_is_refused_by_name(vllm_source, tmp_path, token):
    from hyperloom.inference_optimizer.breakdown.stop_reasons import ARGV_INVALID

    config = yaml.safe_load(vllm_source.read_text())
    config["benchmark"]["agentx"]["launch_overrides"] = {"version": 1, "append_args": ["--served-model-name", token]}
    vllm_source.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError) as refused:
        materialize_benchmark_config(vllm_source, tmp_path / "base", options=MaterializeOptions(shape=WorkloadShape()))
    assert refused.value.error_class == ARGV_INVALID
    assert f"launch_overrides.append_args token {token!r}" in str(refused.value)


@pytest.mark.parametrize(
    "args",
    [
        "--speculative-config {1:2}",
        '--speculative-config {"method":"mtp"',
        '--compilation-config {"cudagraph_mode": "FULL AND PIECEWISE"}',
        "--hf-overrides=[1,",
        '--served-model-name "my model"',
        "--foo ''",
        "--host [::1]",
        "--chat-template '{% for m in messages %}{{ m.content }}{% endfor %}'",
        "--served-model-name my\\ model",
    ],
)
def test_server_args_that_cannot_become_argv_are_refused_as_argv_invalid(vllm_source, tmp_path, args):
    from hyperloom.inference_optimizer.breakdown.stop_reasons import ARGV_INVALID

    with pytest.raises(ValueError) as refused:
        materialize_benchmark_config(
            vllm_source,
            tmp_path / "base",
            launch=LaunchLayer(extra_server_args=args),
            options=MaterializeOptions(shape=WorkloadShape()),
        )
    assert refused.value.error_class == ARGV_INVALID
    base = materialize_benchmark_config(
        vllm_source, tmp_path / "accepted", options=MaterializeOptions(shape=WorkloadShape())
    )
    with pytest.raises(ValueError) as refused:
        build_variant_yaml(
            GridRecipe(base_yaml_path=base), GridVariant("candidate", args, {}), output_subdir=tmp_path / "candidate"
        )
    assert refused.value.error_class == ARGV_INVALID
    offending = args.split(" ", 1)[1] if " " in args else args.partition("=")[2]
    assert offending in str(refused.value)


def _draft_spec_args(tmp_path, *, heads=16, **overrides):
    """A drafting launch as one argv-splittable string, against a checkpoint declaring ``heads`` query heads."""
    model = tmp_path / f"drafter-{heads}"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(json.dumps({"num_attention_heads": heads}), encoding="utf-8")
    config = {
        "model": str(model),
        "method": "dspark",
        "num_speculative_tokens": 2,
        "attention_backend": "ROCM_AITER_MLA",
        "kv_cache_dtype": "fp8",
        **overrides,
    }
    return "--speculative-config " + json.dumps(config, separators=(",", ":"))


def test_a_native_variant_drafting_without_a_kernel_is_refused_before_it_is_written(vllm_source, tmp_path):
    from hyperloom.inference_optimizer.speculative_capability import CAPABILITY_UNSUPPORTED

    base = materialize_benchmark_config(
        vllm_source, tmp_path / "base", options=MaterializeOptions(shape=WorkloadShape())
    )
    output_subdir = tmp_path / "candidate"
    with pytest.raises(ValueError) as refused:
        build_variant_yaml(
            GridRecipe(base_yaml_path=base),
            GridVariant("spec_aiter_fp8_k2", _draft_spec_args(tmp_path), {}),
            output_subdir=output_subdir,
        )
    assert refused.value.error_class == CAPABILITY_UNSUPPORTED
    assert "16 query heads per rank" in str(refused.value)
    # The refusal lands before materialization, so the native path leaves no launch for a round to pick up.
    assert not list(output_subdir.rglob("config.yaml"))
    # A draft the pinned stack ships a kernel for is composed as any other variant is.
    runnable = _draft_spec_args(tmp_path, heads=64)
    candidate = build_variant_yaml(
        GridRecipe(base_yaml_path=base), GridVariant("spec_64", runnable, {}), output_subdir=tmp_path / "runnable"
    )
    assert load_benchmark(candidate)["agentx"]["launch_overrides"]["append_args"] == runnable.split(" ")


def test_a_native_variant_outside_the_recipes_draft_bounds_is_refused_before_it_is_written(source, tmp_path):
    from hyperloom.inference_optimizer.speculative_capability import CAPABILITY_UNSUPPORTED, DRAFT_LIMITS_KEY

    config = yaml.safe_load(source.read_text())
    config["benchmark"][DRAFT_LIMITS_KEY] = {"draft_tokens": {"max": 4}}
    source.write_text(yaml.safe_dump(config))
    base = materialize_benchmark_config(source, tmp_path / "base", options=MaterializeOptions(shape=WorkloadShape()))
    # The declaration survives materialization, so the round and every variant built from it judge against it.
    assert load_benchmark(base)[DRAFT_LIMITS_KEY] == {"draft_tokens": {"max": 4}}
    output_subdir = tmp_path / "candidate"
    with pytest.raises(ValueError) as refused:
        build_variant_yaml(
            GridRecipe(base_yaml_path=base),
            GridVariant("spec_steps5", "--speculative-num-steps 5 --speculative-num-draft-tokens 6", {}),
            output_subdir=output_subdir,
        )
    assert refused.value.error_class == CAPABILITY_UNSUPPORTED
    assert "at most 4" in str(refused.value) and "spells 6" in str(refused.value)
    assert not list(output_subdir.rglob("config.yaml"))
    within = "--speculative-num-steps 3 --speculative-num-draft-tokens 4"
    candidate = build_variant_yaml(
        GridRecipe(base_yaml_path=base), GridVariant("spec_steps3", within, {}), output_subdir=tmp_path / "within"
    )
    assert load_benchmark(candidate)["agentx"]["launch_overrides"]["append_args"] == within.split(" ")


def test_a_malformed_draft_bound_stops_the_session_before_it_starts(source):
    config = yaml.safe_load(source.read_text())
    config["benchmark"]["speculative_draft_limits"] = {"draft_tokens": {"max": 0}}
    source.write_text(yaml.safe_dump(config))
    args = _build_parser().parse_args(["optimize", "--benchmark-config", str(source)])
    with pytest.raises(ValueError, match="draft_tokens.max must be a positive integer"):
        configure_benchmark(args)


def test_a_native_variant_is_judged_at_the_tensor_parallel_size_its_launch_carries(vllm_source, tmp_path):
    from hyperloom.inference_optimizer.speculative_capability import CAPABILITY_UNSUPPORTED

    # The recipe spells TP only in the environment; the launcher appends it to argv, so the draft is sharded.
    config = yaml.safe_load(vllm_source.read_text())
    config["benchmark"]["envs"]["TP"] = "8"
    vllm_source.write_text(yaml.safe_dump(config))
    base = materialize_benchmark_config(
        vllm_source, tmp_path / "base", options=MaterializeOptions(shape=WorkloadShape())
    )
    args = _draft_spec_args(tmp_path, heads=128)
    with pytest.raises(ValueError) as refused:
        build_variant_yaml(
            GridRecipe(base_yaml_path=base),
            GridVariant("spec_aiter_fp8_k2_tp8", args, {}),
            output_subdir=tmp_path / "candidate",
        )
    assert refused.value.error_class == CAPABILITY_UNSUPPORTED
    assert "16 query heads per rank" in str(refused.value)
    # The same 128-head draft on one rank is a shape the pinned build carries.
    one_rank = build_variant_yaml(
        GridRecipe(base_yaml_path=base),
        GridVariant("spec_aiter_fp8_k2_tp1", args, {"TP": "1"}),
        output_subdir=tmp_path / "one_rank",
    )
    assert load_benchmark(one_rank)["agentx"]["launch_overrides"]["env"]["TP"] == "1"


def test_vllm_attempt_launches_its_server_with_the_python_of_its_runtime(source, tmp_path):
    from hyperloom.rounds.agentx_point import apply_native_runtime

    config = yaml.safe_load(source.read_text())
    config["benchmark"]["framework"] = "vllm"
    source.write_text(yaml.safe_dump(config))
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    for name in ("python", "vllm"):
        executable = bin_dir / name
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
    rendered = materialize_benchmark_config(
        source, tmp_path / "candidate", options=MaterializeOptions(shape=WorkloadShape())
    )
    apply_native_runtime(rendered, {"framework_bin": str(bin_dir / "vllm")})
    assert load_benchmark(rendered)["agentx"]["launch_overrides"]["executable"] == str(bin_dir / "python")
