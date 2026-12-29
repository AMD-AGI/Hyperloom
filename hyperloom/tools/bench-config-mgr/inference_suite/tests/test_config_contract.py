# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of ``config.yaml``: round trip, unknown keys refused, probe required."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from inference_suite.contracts import (
    AGENTX_DEFAULT_DURATION_SEC,
    CONFIG_SCHEMA,
    DEFAULT_PRE_READY_SILENCE_SEC,
    AgentxWorkload,
    BaseRef,
    ClientCommand,
    ConfigError,
    Deadlines,
    EvalConfig,
    EvalProbe,
    FixedWorkload,
    GpuTelemetry,
    LaunchDelta,
    Lifecycle,
    LifecycleMode,
    MlperfWorkload,
    ProfileConfig,
    PromptDataset,
    RunPaths,
    ScriptableWorkload,
    ServerConfig,
    SuiteConfig,
    Telemetry,
    WorkloadKind,
)
from inference_suite.tests.test_base_launch_contract import _base

_SHA = "c" * 64
_FIXED = FixedWorkload(
    concurrency=64,
    isl=1024,
    osl=1024,
    random_range_ratio=0.8,
    num_prompts=640,
    num_warmups=128,
    seed=0,
    warmup_seed=1,
    tokenizer_mode="auto",
    trust_remote_code=True,
)
_AGENTX = AgentxWorkload(
    concurrency=8,
    dataset="agentx-v1",
    warmup_requests_per_lane=2,
    seed=42,
    warmup_seed=43,
    failed_request_threshold=0.1,
    client_env={"AIPERF_EXPERIMENTAL_FAST": "0"},
    duration_sec=600,
)

_MLPERF = MlperfWorkload(
    concurrency=16,
    trajectories=150,
    flow="smoke_test",
    model="glm",
    hardware="mi355x",
    dataset="/data/agentic_combined_v6.jsonl",
    tokenizer="/data/tokenizer",
    endpoints_dir="/opt/mlperf-endpoints",
)


def _eval(**changes) -> EvalConfig:
    probe = EvalProbe(enabled=True, min_samples=20, length_ratio=0.9)
    return replace(EvalConfig(enabled=True, num_fewshot=5, concurrency=32, probe=probe, limit=200), **changes)


def _config(base_digest: str | None = None, **changes) -> SuiteConfig:
    config = SuiteConfig(
        server=ServerConfig(
            base=BaseRef(path="/s/base_launch.json", digest=base_digest or _base().digest()),
            model_path="/models/GLM-5.3",
            served_model_name="glm",
            host="127.0.0.1",
            port=30000,
            gpus=(0, 1, 2, 3, 4, 5, 6, 7),
            framework_python="/opt/venv/bin/python",
            user=LaunchDelta(args_add=("--context-length=65536",), env_unset=("SGLANG_X",)),
            source_files={"patch.py": _SHA},
            absent_source_files=("gone.py",),
            import_packages=("aiter",),
            env_inherit=("HF_HOME", "E2B_SANDBOX_ID"),
        ),
        workload=WorkloadKind.AGENTX,
        agentx=_AGENTX,
        eval=_eval(enabled=False),
        telemetry=Telemetry(GpuTelemetry(enabled=True, interval_sec=0.5), kv=True),
        lifecycle=Lifecycle(mode=LifecycleMode.OWN),
        deadlines=Deadlines(boot_sec=1800, round_sec=3600, eval_sec=1200, silence_sec=600),
        paths=RunPaths(run_dir="/s/runs/r1", tool_cache="/s/tools", tool_manifest_sha256=_SHA),
        profile=ProfileConfig(enabled=True, agentx_open_after_sec=0, agentx_duration_sec=30),
    )
    return replace(config, **changes)


def _eval_round(**changes) -> SuiteConfig:
    return _config(workload=WorkloadKind.NONE, agentx=None, eval=_eval(), profile=ProfileConfig(False), **changes)


@pytest.mark.parametrize(
    "config",
    [_config(), _eval_round(), _config(server=replace(_config().server, cpus=(32, 33)))],
    ids=["agentx-profile", "accuracy-round", "pinned-server"],
)
def test_round_trip_through_json(config):
    document = json.loads(json.dumps(config.to_document()))

    assert document["schema"] == CONFIG_SCHEMA
    assert document["eval"]["max_tokens_cap"] == 4096
    assert document["deadlines"]["pre_ready_silence_sec"] == DEFAULT_PRE_READY_SILENCE_SEC
    assert SuiteConfig.from_document(document) == config
    assert SuiteConfig.from_document(document).to_document() == document


def test_an_unpinned_server_writes_no_cpus_key_so_a_build_without_it_reads_the_config():
    assert "cpus" not in _config().to_document()["server"]


_SCRIPT = ScriptableWorkload(params={"XDIT_NUM_STEPS": 28, "XDIT_GUIDANCE_SCALE": 4.0})


def test_a_fixed_workload_round_trips_its_prompt_dataset_and_a_random_one_writes_none():
    dataset = replace(_FIXED, dataset=PromptDataset("/data/prompts.jsonl"))
    document = json.loads(json.dumps(dataset.to_document()))
    assert document["dataset"] == {"path": "/data/prompts.jsonl"}
    assert FixedWorkload.from_document(document) == dataset
    assert "dataset" not in _FIXED.to_document()


def test_round_trip_fixed_and_scriptable():
    fixed = _config(workload=WorkloadKind.FIXED, agentx=None, fixed=_FIXED, profile=ProfileConfig(False))
    scriptable = _config(
        workload=WorkloadKind.SCRIPTABLE, agentx=None, scriptable=_SCRIPT, profile=ProfileConfig(False)
    )
    for config in (fixed, scriptable):
        assert SuiteConfig.from_document(json.loads(json.dumps(config.to_document()))) == config


def test_a_scriptable_round_runs_no_eval():
    with pytest.raises(ConfigError, match="a scriptable round runs no eval"):
        _config(
            workload=WorkloadKind.SCRIPTABLE,
            agentx=None,
            scriptable=_SCRIPT,
            profile=ProfileConfig(False),
            eval=_eval(),
        )


def _mlperf_config(**changes) -> SuiteConfig:
    return _config(
        **{
            "workload": WorkloadKind.MLPERF,
            "agentx": None,
            "mlperf": _MLPERF,
            "profile": ProfileConfig(False),
            **changes,
        }
    )


def test_round_trip_mlperf():
    config = _mlperf_config()
    document = json.loads(json.dumps(config.to_document()))

    assert document["workload"] == {"kind": "mlperf"}
    assert document["mlperf"]["endpoints_dir"] == "/opt/mlperf-endpoints"
    assert SuiteConfig.from_document(document) == config
    document["mlperf"]["surprise"] = 1
    with pytest.raises(ConfigError, match="unknown key 'surprise'"):
        SuiteConfig.from_document(document)


def test_the_mlperf_harness_requests_the_model_the_server_serves():
    with pytest.raises(ConfigError, match="requests 'kimi-k3', the server serves 'glm'"):
        _mlperf_config(mlperf=replace(_MLPERF, model="kimi-k3"))


@pytest.mark.parametrize("name", ["flow", "model", "hardware", "dataset", "tokenizer", "endpoints_dir"])
def test_every_mlperf_knob_is_explicit(name):
    with pytest.raises(ConfigError, match=f"the MLPerf {name}"):
        replace(_MLPERF, **{name: ""})


def test_an_mlperf_round_is_not_profiled():
    with pytest.raises(ConfigError, match="a mlperf profile needs a fixed, AgentX or scriptable workload"):
        _mlperf_config(profile=ProfileConfig(enabled=True, agentx_open_after_sec=0, agentx_duration_sec=30))


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("server",),
        ("server", "user"),
        ("server", "user", "args"),
        ("server", "env"),
        ("agentx",),
        ("profile",),
        ("eval",),
        ("eval", "probe"),
        ("telemetry",),
        ("telemetry", "gpu"),
        ("telemetry", "kv"),
        ("lifecycle",),
        ("deadlines",),
        ("paths",),
        ("workload",),
    ],
)
def test_unknown_key_is_refused_at_every_level(path):
    document = copy.deepcopy(_config().to_document())
    target = document
    for key in path:
        target = target[key]
    target["surprise"] = 1

    with pytest.raises(ConfigError, match="unknown key 'surprise'"):
        SuiteConfig.from_document(document)


def test_pinned_args_round_trip_normalized_and_an_unpinned_server_writes_no_key():
    server = replace(_config().server, pinned_args=("--max-model-len=131072", "--enforce-eager"))
    document = json.loads(json.dumps(_config(server=server).to_document()))

    assert document["server"]["pinned_args"] == ["--max-model-len", "131072", "--enforce-eager"]
    assert SuiteConfig.from_document(document).server == server
    assert "pinned_args" not in _config().to_document()["server"]


@pytest.mark.parametrize(
    "pinned, match",
    [
        (("131072", "--max-model-len"), "must start with a flag"),
        (("-tp", "8"), "must name a long flag"),
        (("--max-model-len", "1", "--max_model_len=2"), "pin --max-model-len more than once"),
    ],
)
def test_malformed_pinned_args_are_refused(pinned, match):
    with pytest.raises(ConfigError, match=match):
        replace(_config().server, pinned_args=pinned)


def test_pinned_unset_flags_round_trip_and_a_server_without_them_writes_no_key():
    server = replace(_config().server, pinned_args=("--max-model-len", "131072"), pinned_unset=("--max-num-seqs",))
    document = json.loads(json.dumps(_config(server=server).to_document()))

    assert document["server"]["pinned_unset"] == ["--max-num-seqs"]
    assert SuiteConfig.from_document(document).server == server
    assert "pinned_unset" not in _config().to_document()["server"]


@pytest.mark.parametrize(
    "unset, match",
    [
        (("--max-num-seqs=64",), "one long option without a value or a key"),
        (("-n",), "one long option without a value or a key"),
        (("--compilation-config.mode",), "one long option without a value or a key"),
        (("--max-num-seqs", "--max_num_seqs"), "pins --max-num-seqs more than once"),
        (("--max-model-len",), "pins --max-model-len more than once"),
    ],
    ids=["value", "short", "dotted-key", "twice", "also-at-a-value"],
)
def test_malformed_pinned_unset_flags_are_refused(unset, match):
    with pytest.raises(ConfigError, match=match):
        replace(_config().server, pinned_args=("--max-model-len", "131072"), pinned_unset=unset)


@pytest.mark.parametrize("interval", [1.6, 3.0])
def test_a_gpu_sampling_interval_too_long_to_keep_the_energy_window_valid_is_refused(interval):
    with pytest.raises(ConfigError, match="GPU power sampling interval"):
        GpuTelemetry(enabled=True, interval_sec=interval)


def test_unknown_schema_is_refused():
    with pytest.raises(ConfigError, match="schema"):
        SuiteConfig.from_document({**_config().to_document(), "schema": "inference-suite-config/2"})


def test_base_with_another_digest_is_refused():
    with pytest.raises(ConfigError, match="base_digest_mismatch"):
        _config(base_digest="sha256:" + "0" * 64).check_base(_base())


def test_base_of_another_workload_is_refused():
    config = _config(workload=WorkloadKind.FIXED, agentx=None, fixed=_FIXED, profile=ProfileConfig(False))
    with pytest.raises(ConfigError, match="fixed round needs a fixed base"):
        config.check_base(_base())


@pytest.mark.parametrize("missing", ["min_samples", "length_ratio", "enabled"])
def test_eval_probe_fields_are_required(missing):
    document = _config().to_document()
    del document["eval"]["probe"][missing]
    with pytest.raises(ConfigError, match=f"the eval probe must set {missing}"):
        SuiteConfig.from_document(document)


@pytest.mark.parametrize(
    ("section", "missing", "match"),
    [
        ("deadlines", "boot_sec", "the boot_sec deadline"),
        ("deadlines", "silence_sec", "the silence_sec deadline"),
        ("profile", "enabled", "the profile's enabled"),
        ("telemetry", "kv", "the KV telemetry"),
    ],
)
def test_required_deadline_and_profile_keys_are_config_errors(section, missing, match):
    document = _config().to_document()
    del document[section][missing]
    with pytest.raises(ConfigError, match=match):
        SuiteConfig.from_document(document)


def test_the_kv_telemetry_switch_round_trips():
    config = _config(telemetry=replace(_config().telemetry, kv=False))

    assert config.to_document()["telemetry"]["kv"] == {"enabled": False}
    assert SuiteConfig.from_document(config.to_document()).telemetry.kv is False
    with pytest.raises(ConfigError, match="the KV telemetry's enabled"):
        replace(config.telemetry, kv="yes")


def test_defaulted_deadline_keys_may_be_omitted():
    document = _config().to_document()
    del document["deadlines"]["pre_ready_silence_sec"]
    del document["deadlines"]["deadline_unix"]
    assert SuiteConfig.from_document(document).deadlines == replace(
        _config().deadlines, pre_ready_silence_sec=DEFAULT_PRE_READY_SILENCE_SEC, deadline_unix=None
    )


def test_a_boot_budget_round_trips_and_is_written_only_when_set():
    config = _config()
    assert "boot_budget_sec" not in config.to_document()["deadlines"]
    assert SuiteConfig.from_document(config.to_document()).deadlines.boot_budget_sec is None

    budgeted = replace(config, deadlines=replace(config.deadlines, boot_budget_sec=14400.0))
    assert budgeted.to_document()["deadlines"]["boot_budget_sec"] == 14400.0
    assert SuiteConfig.from_document(budgeted.to_document()).deadlines == budgeted.deadlines


@pytest.mark.parametrize("budget", [0, -1, "14400", True])
def test_a_boot_budget_that_is_not_a_positive_number_is_refused(budget):
    with pytest.raises(ConfigError, match="the boot budget"):
        replace(_config().deadlines, boot_budget_sec=budget)


def test_eval_probe_is_required():
    document = _config().to_document()
    del document["eval"]["probe"]
    with pytest.raises(ConfigError, match="must set probe"):
        SuiteConfig.from_document(document)
    document["eval"] = None
    with pytest.raises(ConfigError, match="must set eval"):
        SuiteConfig.from_document(document)
    with pytest.raises(ConfigError, match="probe must be set"):
        EvalConfig(enabled=True, num_fewshot=5, concurrency=8, probe=None)


def test_workload_section_must_match_the_kind():
    with pytest.raises(ConfigError, match="sets \\['fixed'\\]"):
        _config(workload=WorkloadKind.FIXED, profile=ProfileConfig(False))
    with pytest.raises(ConfigError, match="boots a server or runs eval"):
        _config(workload=WorkloadKind.NONE, agentx=None, profile=ProfileConfig(False))
    _config(workload=WorkloadKind.NONE, agentx=None, profile=ProfileConfig(False), lifecycle=Lifecycle("boot", "/p"))


def test_profile_owns_its_server_and_names_its_window():
    with pytest.raises(ConfigError, match="owns its server"):
        _config(lifecycle=Lifecycle(LifecycleMode.REUSE, pid_dir="/p"))
    with pytest.raises(ConfigError, match="agentx profile needs agentx_duration_sec"):
        _config(profile=ProfileConfig(enabled=True, agentx_open_after_sec=0))
    with pytest.raises(ConfigError, match="disabled profile"):
        ProfileConfig(enabled=False, max_iters=3)


@pytest.mark.parametrize(("mode", "pid_dir"), [("boot", None), ("reuse", None), ("own", "/p"), ("external", "/p")])
def test_pid_dir_is_set_exactly_for_boot_and_reuse(mode, pid_dir):
    with pytest.raises(ConfigError, match="pid_dir"):
        Lifecycle(mode, pid_dir)


@pytest.mark.parametrize(
    ("client_env", "match"),
    [
        ({"AIPERF_EXPERIMENTAL_FAST": "1"}, "AIPERF_EXPERIMENTAL_FAST=0"),
        ({}, "AIPERF_EXPERIMENTAL_FAST=0"),
        ({"AIPERF_EXPERIMENTAL_FAST": "0", "HF_TOKEN": "x"}, "AIPERF_\\* only"),
    ],
)
def test_agentx_client_env_is_aiperf_only_with_fast_mode_off(client_env, match):
    with pytest.raises(ConfigError, match=match):
        replace(_AGENTX, client_env=client_env)


def test_agentx_replays_an_hour_unless_told_otherwise():
    fields = {key: value for key, value in _AGENTX.to_document().items() if key != "duration_sec"}
    assert AgentxWorkload(**fields).duration_sec == AGENTX_DEFAULT_DURATION_SEC == 3600
    assert AgentxWorkload.from_document(_AGENTX.to_document()) == _AGENTX


@pytest.mark.parametrize("duration", [0, -1, 600.0, True, "600", None])
def test_agentx_duration_is_a_positive_whole_second_count(duration):
    with pytest.raises(ConfigError, match="duration_sec"):
        replace(_AGENTX, duration_sec=duration)


def test_agentx_workload_carries_no_request_count():
    with pytest.raises(ConfigError, match="num_prompts"):
        AgentxWorkload.from_document({**_AGENTX.to_document(), "num_prompts": 40})


@pytest.mark.parametrize("name", ["XDIT_QUALITY_LPIPS_MAX", "XDIT_QUALITY_SSIM_MIN", "quality_threshold"])
def test_scriptable_params_carry_no_threshold(name):
    with pytest.raises(ConfigError, match="threshold"):
        ScriptableWorkload(params={name: 0.1})


@pytest.mark.parametrize(
    ("name", "match"), [("RESULT_DIR", "set by the round"), ("not-an-env", "environment variable name")]
)
def test_scriptable_params_are_env_names_the_round_does_not_set(name, match):
    with pytest.raises(ConfigError, match=match):
        ScriptableWorkload(params={name: 1})


def test_layers_refuse_contradictions():
    with pytest.raises(ConfigError, match="both sets and unsets"):
        LaunchDelta(env_set={"A": "1"}, env_unset=("A",))
    with pytest.raises(ConfigError, match="must name a flag"):
        LaunchDelta(args_remove=("tp",))
    with pytest.raises(ConfigError, match="both present and absent"):
        replace(_config().server, source_files={"a.py": _SHA}, absent_source_files=("a.py",))


def test_added_args_are_normalized():
    assert LaunchDelta(args_add=("--tp=8",)).args_add == ("--tp", "8")


def test_only_reuse_and_external_rounds_find_their_server_running() -> None:
    assert {mode for mode in LifecycleMode if mode.finds_server} == {LifecycleMode.REUSE, LifecycleMode.EXTERNAL}


def test_a_round_without_a_pre_ready_silence_bound_waits_1800_s_for_a_cold_jit_boot():
    deadlines = Deadlines(boot_sec=60, round_sec=60, eval_sec=60, silence_sec=60)

    assert deadlines.pre_ready_silence_sec == DEFAULT_PRE_READY_SILENCE_SEC == 1800


_CLIENT = ClientCommand(program="/opt/bench/client", args=("--suite", "smoke"))


@pytest.mark.parametrize("evaluate", [False, True])
def test_a_client_command_round_trips_in_the_fixed_document(evaluate):
    client = replace(_CLIENT, evaluate=evaluate)
    config = _config(
        workload=WorkloadKind.FIXED,
        agentx=None,
        fixed=replace(_FIXED, num_warmups=0, client=client),
        profile=ProfileConfig(False),
    )
    document = json.loads(json.dumps(config.to_document()))

    assert document["fixed"]["client"] == {
        "program": "/opt/bench/client",
        "args": ["--suite", "smoke"],
        "evaluate": evaluate,
    }
    assert SuiteConfig.from_document(document) == config
    assert client.argv == ("/opt/bench/client", "--suite", "smoke")


def test_a_client_command_document_without_evaluate_scores_nothing():
    document = {"program": "/opt/bench/client", "args": ["--suite", "smoke"]}

    assert ClientCommand.from_document(document) == _CLIENT and not _CLIENT.evaluate


def test_a_fixed_workload_without_a_client_command_writes_the_document_it_always_wrote():
    assert _FIXED.to_document() == {
        "concurrency": _FIXED.concurrency,
        "isl": _FIXED.isl,
        "osl": _FIXED.osl,
        "random_range_ratio": _FIXED.random_range_ratio,
        "num_prompts": _FIXED.num_prompts,
        "num_warmups": _FIXED.num_warmups,
        "seed": _FIXED.seed,
        "warmup_seed": _FIXED.warmup_seed,
        "tokenizer_mode": _FIXED.tokenizer_mode,
        "trust_remote_code": _FIXED.trust_remote_code,
    }
    assert FixedWorkload.from_document(_FIXED.to_document()) == _FIXED


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: replace(_FIXED, client=_CLIENT), "runs its own"),
        (lambda: replace(_FIXED, num_warmups=0, client={"program": "/x"}), "must be a ClientCommand"),
        (
            lambda: replace(_FIXED, num_warmups=0, client=_CLIENT, dataset=PromptDataset("/data/prompts.jsonl")),
            "sends no prompt dataset",
        ),
        (lambda: replace(_CLIENT, program="client"), "absolute path"),
        (lambda: replace(_CLIENT, args=["--suite"]), "tuple of strings"),
        (lambda: replace(_CLIENT, evaluate="yes"), "evaluate"),
        (lambda: ClientCommand.from_document({**_CLIENT.to_document(), "cwd": "/tmp"}), "unknown key"),
    ],
)
def test_a_client_command_names_an_absolute_program_and_sends_its_own_warmups_and_prompts(build, match):
    with pytest.raises(ConfigError, match=match):
        build()
