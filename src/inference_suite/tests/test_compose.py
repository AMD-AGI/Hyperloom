# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of ``compose`` and ``launch.json``: layer order, flag sources, golden and runner keys, forced acceptance."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace

import pytest

from inference_suite.argv import pin_touch
from inference_suite.compose import (
    GPU_MASK_ENV,
    READY_MARGIN_SEC,
    READY_TIMEOUT_SEC,
    Refusal,
    RoundFacts,
    compose,
    ready_timeout_sec,
    runner_owned,
)
from inference_suite.contracts import FailedStep, GoldenUse, LaunchDelta, ProfileConfig, RunnerLayer, WorkloadKind
from inference_suite.contracts.launch import (
    LAUNCH_SCHEMA,
    ClientInvocation,
    EvalInvocation,
    Launch,
    LaunchError,
    LayerSource,
    Removal,
    VersionCheck,
)
from inference_suite.frameworks import Framework, framework_facts
from inference_suite.recipe.image_version import recipe_image_facts
from inference_suite.contracts.base_launch import Workload
from inference_suite.tests.test_base_launch_contract import _base
from inference_suite.tests.test_config_contract import _FIXED, _SHA, _accuracy_round, _config

_FACTS = RoundFacts(
    config_sha256="d" * 64,
    installed_version="0.5.23.post1",
    version_check=VersionCheck.PASSED,
    tool_pins={"inferencex": "e" * 40},
    client=ClientInvocation(argv=("python", "-m", "bench"), env={"AIPERF_X": "1"}, seed=0, warmup_seed=1),
    eval=EvalInvocation(
        argv=("python", "-I", "-c", "main()", "/src", "request.json"), definition_digest="sha256:" + _SHA
    ),
)


def _compose(base=None, boot_budget_sec=None, **server_changes) -> Launch | Refusal:
    base = base or _base()
    config = _config()
    server = replace(config.server, base=replace(config.server.base, digest=base.digest()), **server_changes)
    deadlines = replace(config.deadlines, boot_budget_sec=boot_budget_sec)
    return compose(_config(server=server, deadlines=deadlines), base, _FACTS)


def _launch(base=None, **server_changes) -> Launch:
    launch = _compose(base, **server_changes)
    assert isinstance(launch, Launch), launch
    return launch


def _refusal(base=None, **server_changes) -> Refusal:
    refusal = _compose(base, **server_changes)
    assert isinstance(refusal, Refusal), refusal
    return refusal


def _sources(launch: Launch) -> list[tuple[str, tuple[str, ...], str, tuple[str, ...]]]:
    return [(arg.flag, arg.values, arg.source.value, tuple(s.value for s in arg.overrode)) for arg in launch.args]


def test_layers_apply_in_the_fixed_order():
    launch = _launch(
        user=LaunchDelta(args_add=("--chunked-prefill-size", "4096", "--tp", "4"), env_set={"SGLANG_USE_AITER": "0"}),
        candidate=LaunchDelta(
            args_add=("--chunked-prefill-size", "8192", "--watchdog-timeout", "300"),
            args_remove=("--disable-radix-cache",),
        ),
        runner=RunnerLayer(env_prepend={"PYTHONPATH": "/farm"}, args_floor={"--watchdog-timeout": 600}),
    )

    assert _sources(launch) == [
        ("--json-model-override-args", ('{"a":1}',), "base", ()),
        ("--tp", ("4",), "user", ("base",)),
        ("--chunked-prefill-size", ("8192",), "candidate", ("user",)),
        ("--speculative-algorithm", ("EAGLE",), "golden", ()),
        ("--speculative-num-steps", ("3",), "golden", ()),
        ("--model-path", ("/models/GLM-5.3",), "guard", ()),
        ("--host", ("127.0.0.1",), "guard", ()),
        ("--port", ("30000",), "guard", ()),
        ("--served-model-name", ("glm",), "guard", ()),
        ("--watchdog-timeout", ("600",), "runner", ("candidate",)),
        ("--enable-metrics", (), "runner", ()),
    ]
    assert launch.removed == (Removal("--disable-radix-cache", LayerSource.CANDIDATE),)
    assert launch.argv[:3] == ("/opt/venv/bin/python", "-m", "sglang.launch_server")
    assert launch.env["SGLANG_USE_AITER"] == "0"
    assert launch.env["PYTHONPATH"] == "/farm"
    assert launch.env[GPU_MASK_ENV] == "0,1,2,3,4,5,6,7"
    assert {entry.name: entry.source for entry in launch.env_sources}["SGLANG_SIMULATE_ACC_LEN"] is LayerSource.GOLDEN


def test_every_base_group_is_kept_overridden_or_removed():
    launch = _launch()
    removed = {removal.name for removal in launch.removed}
    accounted = {arg.flag for arg in launch.args if LayerSource.BASE in (arg.source, *arg.overrode)}

    assert {"--tp", "--json-model-override-args", "--disable-radix-cache"} <= accounted | removed


def test_a_removal_scoped_to_a_value_keeps_other_values():
    kept = _launch(candidate=LaunchDelta(args_remove=("--tp 4",)))
    dropped = _launch(candidate=LaunchDelta(args_remove=("--tp=8",)))

    assert ("--tp", ("8",), "base", ()) in _sources(kept)
    assert not kept.removed
    assert "--tp" not in dropped.argv
    assert dropped.removed == (Removal("--tp", LayerSource.CANDIDATE),)


def test_a_runner_floor_only_raises():
    launch = _launch(
        candidate=LaunchDelta(args_add=("--watchdog-timeout", "1200")),
        runner=RunnerLayer(args_floor={"--watchdog-timeout": 600}),
    )

    assert ("--watchdog-timeout", ("1200",), "candidate", ()) in _sources(launch)


def test_the_runner_prepends_to_a_path_the_layers_below_set():
    launch = _launch(
        user=LaunchDelta(env_set={"PYTHONPATH": "/user"}), runner=RunnerLayer(env_prepend={"PYTHONPATH": "/farm"})
    )

    entry = {entry.name: entry for entry in launch.env_sources}["PYTHONPATH"]
    assert (entry.value, entry.source, entry.overrode) == ("/farm:/user", LayerSource.RUNNER, (LayerSource.USER,))


@pytest.mark.parametrize(
    "delta, named",
    [
        (LaunchDelta(args_add=("--speculative-num-steps", "5")), "--speculative-num-steps"),
        (
            LaunchDelta(args_add=("--speculative-config", '{"enable_adaptive_verification": true}')),
            "--speculative-config.enable_adaptive_verification",
        ),
        (LaunchDelta(args_remove=("--speculative-algorithm",)), "--speculative-algorithm"),
        (LaunchDelta(env_set={"SGLANG_SIMULATE_ACC_LEN": "4"}), "SGLANG_SIMULATE_ACC_LEN"),
    ],
)
@pytest.mark.parametrize("layer", ["user", "candidate"])
def test_a_layer_touching_a_golden_key_is_refused(delta, named, layer):
    refusal = _refusal(**{layer: delta})

    assert refusal.step is FailedStep.GOLDEN_OWNED_TOUCHED
    assert refusal.source is LayerSource(layer)
    assert named in refusal.detail


def test_without_a_golden_layer_the_draft_is_open():
    launch = _launch(base=_base(golden_al=None), candidate=LaunchDelta(args_add=("--speculative-num-steps", "5")))

    assert ("--speculative-num-steps", ("5",), "candidate", ()) in _sources(launch)
    assert launch.forced_acceptance is False


@pytest.mark.parametrize(
    "delta, named",
    [
        (LaunchDelta(args_add=("--port", "1")), "--port"),
        (LaunchDelta(args_add=("--model-path", "/other")), "--model-path"),
        (LaunchDelta(env_set={GPU_MASK_ENV: "0"}), GPU_MASK_ENV),
        (LaunchDelta(args_add=("--enable-metrics",)), "--enable-metrics"),
        (LaunchDelta(args_remove=("--enable-metrics",)), "--enable-metrics"),
    ],
)
def test_a_candidate_setting_a_runner_owned_key_is_refused(delta, named):
    refusal = _refusal(candidate=delta)

    assert (refusal.step, refusal.source) == (FailedStep.CONFIG_INVALID, LayerSource.CANDIDATE)
    assert named in refusal.detail


@pytest.mark.parametrize("framework", ["sglang", "vllm"])
def test_runner_owned_names_every_key_the_composer_refuses(framework):
    base = (
        _base()
        if framework == "sglang"
        else _base(framework=framework, entrypoint=("vllm", "serve"), args=("--tensor-parallel-size", "8"))
    )
    owned = runner_owned(base)
    config = _config()
    server = replace(config.server, base=replace(config.server.base, digest=base.digest()))

    for flag in owned.args:
        user = LaunchDelta(args_add=(flag,))
        refusal = compose(replace(config, server=replace(server, user=user)), base, _FACTS)
        assert isinstance(refusal, Refusal) and flag in refusal.detail, flag
    assert GPU_MASK_ENV in owned.env
    if framework == "sglang":
        assert "enable-metrics" in owned.flags()


@pytest.mark.parametrize(
    "pinned",
    [
        ("--context-length", "65536", "--tp", "8"),
        ("--context_length=65536",),
        ("--json-model-override-args", '{"a": 1}'),
    ],
)
def test_a_launch_that_serves_its_pins_as_given_composes(pinned):
    launch = _launch(pinned_args=pinned)

    assert "--context-length" in launch.argv


@pytest.mark.parametrize(
    "pinned, changes, source, detail",
    [
        (
            ("--context-length", "131072"),
            {},
            LayerSource.USER,
            "--context-length 131072 is pinned; the user layer sets --context-length 65536",
        ),
        (
            ("--context-length", "65536"),
            {"candidate": LaunchDelta(args_add=("--context-length", "4096"))},
            LayerSource.CANDIDATE,
            "--context-length 65536 is pinned; the candidate layer sets --context-length 4096",
        ),
        (
            ("--disable-radix-cache",),
            {},
            LayerSource.CANDIDATE,
            "--disable-radix-cache is pinned; the candidate layer removes --disable-radix-cache",
        ),
        (
            ("--watchdog-timeout", "300"),
            {"candidate": LaunchDelta(args_add=("--watchdog-timeout", "300"))},
            LayerSource.RUNNER,
            "--watchdog-timeout 300 is pinned; the runner layer sets --watchdog-timeout 600",
        ),
        (
            ("--max-running-requests", "64"),
            {},
            LayerSource.BASE,
            "--max-running-requests 64 is pinned; no layer sets --max-running-requests",
        ),
    ],
    ids=["user-value", "candidate-value", "candidate-removal", "runner-floor", "never-set"],
)
def test_a_launch_that_breaks_a_pin_is_refused_naming_the_layer(pinned, changes, source, detail):
    refusal = _refusal(pinned_args=pinned, **changes)

    assert (refusal.step, refusal.source, refusal.detail) == (FailedStep.PINNED_ARG_CHANGED, source, detail)


def test_a_launch_that_leaves_an_unset_pin_unset_composes():
    launch = _launch(pinned_unset=("--max-running-requests",))

    assert "--max-running-requests" not in launch.argv


def test_the_runners_metrics_flag_is_no_abbreviation_of_a_flag_pinned_unset():
    """The runner adds SGLang's --enable-metrics to every round that scrapes /metrics, a prefix of another option."""
    launch = _launch(pinned_unset=("--enable-metrics-for-all-schedulers",))

    assert "--enable-metrics" in launch.argv


@pytest.mark.parametrize(
    "unset, changes, source, detail",
    [
        (
            "--max-running-requests",
            {"base": _base(args=("--tp", "8", "--max-running-requests", "64"))},
            LayerSource.BASE,
            "--max-running-requests is pinned unset; the base layer sets --max-running-requests 64",
        ),
        (
            "--max-running-requests",
            {"candidate": LaunchDelta(args_add=("--max-running-requests", "64"))},
            LayerSource.CANDIDATE,
            "--max-running-requests is pinned unset; the candidate layer sets --max-running-requests 64",
        ),
        (
            "--watchdog-timeout",
            {},
            LayerSource.RUNNER,
            "--watchdog-timeout is pinned unset; the runner layer sets --watchdog-timeout 600",
        ),
    ],
    ids=["base", "candidate", "runner-floor"],
)
def test_a_launch_that_sets_an_unset_pin_is_refused_naming_the_layer(unset, changes, source, detail):
    refusal = _refusal(pinned_unset=(unset,), **changes)

    assert (refusal.step, refusal.source, refusal.detail) == (FailedStep.PINNED_ARG_CHANGED, source, detail)


@pytest.mark.parametrize(
    "pinned, added",
    [
        ("--enable-prefix-caching", "--no-enable-prefix-caching"),
        ("--no-enable-prefix-caching", "--enable-prefix-caching"),
    ],
    ids=["negation-added", "switch-added"],
)
def test_a_pinned_switch_is_broken_by_its_negation_added_after_it(pinned, added):
    base = _base(args=("--tp", "8", pinned))

    refusal = _refusal(base, pinned_args=(pinned,), candidate=LaunchDelta(args_add=(added,)))

    assert (refusal.step, refusal.source) == (FailedStep.PINNED_ARG_CHANGED, LayerSource.CANDIDATE)
    assert refusal.detail == f"{pinned} is pinned; the candidate layer sets {added}"


def test_a_pinned_switch_stands_when_the_last_of_it_and_its_negation_is_the_pin():
    base = _base(args=("--tp", "8", "--no-enable-prefix-caching"))
    candidate = LaunchDelta(args_add=("--enable-prefix-caching",))

    assert isinstance(_compose(base, pinned_args=("--enable-prefix-caching",), candidate=candidate), Launch)


def test_the_last_copy_of_a_repeated_base_flag_is_the_one_a_pin_checks():
    base = _base(args=("--tp", "4", "--tp", "8"))

    assert isinstance(_compose(base, pinned_args=("--tp", "8")), Launch)
    assert _refusal(base, pinned_args=("--tp", "4")).source is LayerSource.BASE


def test_unsetting_an_environment_variable_is_not_removing_the_pinned_flag_it_spells():
    refusal = _refusal(
        base=_base(env={"MAX_RUNNING_REQUESTS": "1"}),
        pinned_args=("--max-running-requests", "64"),
        user=LaunchDelta(env_unset=("MAX_RUNNING_REQUESTS",)),
    )

    assert "no layer sets" in refusal.detail


def test_a_base_naming_a_guard_flag_is_refused():
    refusal = _refusal(base=_base(args=("--model-path", "/m")))

    assert (refusal.step, refusal.source) == (FailedStep.CONFIG_INVALID, LayerSource.BASE)


def test_a_base_setting_the_metrics_flag_is_refused():
    refusal = _refusal(base=_base(args=("--tp", "8", "--enable-metrics")))

    assert (refusal.step, refusal.source) == (FailedStep.CONFIG_INVALID, LayerSource.BASE)
    assert "--enable-metrics" in refusal.detail


def _kv_launch(framework: str, kv: bool) -> Launch:
    base = _base()
    if framework != "sglang":
        base = _base(framework=framework, entrypoint=("vllm", "serve"), args=("--tensor-parallel-size", "8"))
    config = _config()
    server = replace(config.server, base=replace(config.server.base, digest=base.digest()))
    launch = compose(replace(config, server=server, telemetry=replace(config.telemetry, kv=kv)), base, _FACTS)
    assert isinstance(launch, Launch), launch
    return launch


def test_kv_telemetry_has_the_runner_turn_on_the_sglang_metrics_endpoint():
    on, off = _kv_launch("sglang", kv=True), _kv_launch("sglang", kv=False)

    assert ("--enable-metrics", (), "runner", ()) in _sources(on)
    assert "--enable-metrics" in on.argv
    assert "--enable-metrics" not in off.argv


def test_vllm_serves_its_metrics_without_a_flag():
    assert _kv_launch("vllm", kv=True).argv == _kv_launch("vllm", kv=False).argv


def test_a_base_with_another_digest_is_refused():
    refusal = compose(_config(base_digest="sha256:" + "0" * 64), _base(), _FACTS)

    assert isinstance(refusal, Refusal)
    assert refusal.step is FailedStep.BASE_DIGEST_MISMATCH


def test_an_applied_golden_layer_forces_acceptance():
    launch = _launch()
    document = launch.to_document()

    assert document["forced_acceptance"] is True
    assert document["golden"] == _base().golden_al.to_document()


def test_the_accuracy_round_leaves_golden_out_and_forces_nothing():
    base = _base()
    config = _accuracy_round()
    config = replace(config, server=replace(config.server, base=replace(config.server.base, digest=base.digest())))
    launch = compose(config, base, replace(_FACTS, client=None))

    assert isinstance(launch, Launch)
    assert launch.golden_use is GoldenUse.EXCLUDE
    assert launch.forced_acceptance is False
    assert launch.to_document()["golden"] is None
    assert "--speculative-algorithm" not in launch.argv
    assert "SGLANG_SIMULATE_ACC_LEN" not in launch.env


@pytest.mark.parametrize(
    "framework, entrypoint, server",
    [
        ("sglang", ("python3", "-m", "sglang.launch_server"), ("-m", "sglang.launch_server")),
        ("vllm", ("vllm", "serve"), ("-m", "vllm.entrypoints.cli.main", "serve")),
    ],
)
def test_the_server_runs_under_the_interpreter_the_round_probes(framework, entrypoint, server):
    base = _base(framework=framework, entrypoint=entrypoint, args=("--tensor-parallel-size", "8"))
    launch = _launch(base, framework_python="/envs/serve/bin/python")

    assert launch.argv[: 1 + len(server)] == ("/envs/serve/bin/python", *server)
    assert launch.argv[0] == launch.framework.python
    assert launch.to_document()["argv"] == list(launch.argv)
    assert launch.base == base and launch.to_document()["base_digest"] == base.digest()


def test_a_base_whose_entrypoint_is_not_its_framework_server_is_refused():
    refusal = _refusal(base=_base(entrypoint=("/other/bin/python", "-m", "sglang.launch_server")))

    assert (refusal.step, refusal.source) == (FailedStep.CONFIG_INVALID, LayerSource.BASE)
    assert "server.framework_python" in refusal.detail


def test_a_launch_document_without_an_entrypoint_is_refused():
    document = _launch().to_document()
    del document["entrypoint"]

    with pytest.raises(LaunchError, match="entrypoint"):
        Launch.from_document(json.loads(json.dumps(document)))


def test_round_trip_through_json_keeps_the_launch_and_its_digest():
    launch = _launch()
    document = json.loads(json.dumps(launch.to_document()))

    again = Launch.from_document(document)
    assert again == launch
    assert again.digest() == launch.digest()
    assert document["schema"] == LAUNCH_SCHEMA
    assert document["base_digest"] == _base().digest()
    assert document["tools"]["staging_manifest_sha256"] == _SHA


def test_import_roots_round_trip_outside_the_digest_and_a_launch_recorded_before_them_reads_with_none():
    launch = _launch()
    roots = {"sglang": "/site/sglang", "aiter": "/site/aiter"}
    probed = replace(launch, framework=replace(launch.framework, import_roots=roots))
    document = json.loads(json.dumps(probed.to_document()))

    assert Launch.from_document(document) == probed
    assert probed.digest() == launch.digest()
    del document["framework"]["import_roots"]
    assert Launch.from_document(document).framework.import_roots == {}


@pytest.mark.parametrize(
    "key, value",
    [("argv", ["python3"]), ("forced_acceptance", False), ("env", {}), ("digest", "sha256:" + "0" * 64)],
)
def test_a_document_whose_derived_fields_disagree_is_refused(key, value):
    document = copy.deepcopy(_launch().to_document())
    document[key] = value

    with pytest.raises(LaunchError, match=key):
        Launch.from_document(document)


def test_unknown_keys_are_refused():
    document = copy.deepcopy(_launch().to_document())
    document["dropped"] = []

    with pytest.raises(LaunchError, match="unknown key"):
        Launch.from_document(document)


def test_the_digest_keeps_argv_order_and_covers_the_client():
    launch = _launch(candidate=LaunchDelta(args_add=("--a", "--b")))
    swapped = _launch(candidate=LaunchDelta(args_add=("--b", "--a")))

    assert launch.digest() != swapped.digest()
    assert launch.digest() != replace(launch, client=replace(launch.client, seed=5)).digest()
    assert launch.digest() == replace(launch, config_sha256="f" * 64).digest()


def test_the_version_check_follows_whether_the_base_names_a_recipe_version():
    with pytest.raises(LaunchError, match="not_applicable"):
        compose(_config(), _base(), replace(_FACTS, version_check=VersionCheck.NOT_APPLICABLE))


_ASSUMED_BASE = _base(image=recipe_image_facts("lmsysorg/sglang-rocm:muse-spark-open", "v0.5.23"))


def test_a_version_not_held_because_it_is_assumed_needs_a_base_whose_version_is_assumed():
    assumed = replace(_FACTS, version_check=VersionCheck.ASSUMED_NOT_HELD)
    launch = compose(_assumed_config(), _ASSUMED_BASE, assumed)
    assert isinstance(launch, Launch)
    assert launch.framework.recipe_min_version == "0.5.23"
    assert Launch.from_document(json.loads(json.dumps(launch.to_document()))) == launch
    with pytest.raises(LaunchError, match="assumed"):
        compose(_config(), _base(), assumed)


def test_a_launch_that_held_an_assumed_version_before_it_was_exempt_still_reads():
    launch = compose(_assumed_config(), _ASSUMED_BASE, _FACTS)
    assert isinstance(launch, Launch) and launch.framework.version_check is VersionCheck.PASSED
    assert Launch.from_document(json.loads(json.dumps(launch.to_document()))) == launch


def _assumed_config():
    server = _config().server
    return _config(server=replace(server, base=replace(server.base, digest=_ASSUMED_BASE.digest())))


def test_the_guard_masks_the_servers_cards_for_rocr_and_numbers_them_from_zero_for_hip():
    """ROCr opens every GPU it enumerates, whatever HIP's mask, and keeps memory on each: a server under a HIP mask
    alone would hold every card of the machine, a parallel test's included. So the guard selects the cards for ROCr,
    by their machine numbers, and HIP takes all of what ROCr then numbers from 0."""
    launch = _launch(gpus=(4, 5, 6, 7))

    assert launch.env["ROCR_VISIBLE_DEVICES"] == "4,5,6,7"
    assert launch.env["HIP_VISIBLE_DEVICES"] == "0,1,2,3"
    assert "CUDA_VISIBLE_DEVICES" not in launch.env
    assert launch.env[GPU_MASK_ENV] == "4,5,6,7"
    guard = {entry.name for entry in launch.env_sources if entry.source is LayerSource.GUARD}
    assert {"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"} <= guard


@pytest.mark.parametrize(
    "name",
    [
        "ROCR_VISIBLE_DEVICES",
        "HSA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ],
)
@pytest.mark.parametrize("layer", ["user", "candidate"])
def test_no_layer_may_set_a_device_mask_beside_the_guards(name, layer):
    refusal = _refusal(**{layer: LaunchDelta(env_set={name: "0"})})

    assert (refusal.step, refusal.source) == (FailedStep.CONFIG_INVALID, LayerSource(layer))
    assert name in refusal.detail
    assert name in runner_owned(_base()).env


_VLLM_BASE = _base(framework="vllm", entrypoint=("vllm", "serve"), args=("--tensor-parallel-size", "8"))


@pytest.mark.parametrize(
    "base, name",
    [(_base(), "SGLANG_WARMUP_TIMEOUT"), (_VLLM_BASE, "VLLM_ENGINE_READY_TIMEOUT_S")],
)
def test_the_guard_holds_the_frameworks_own_ready_timeout_past_any_round_without_a_boot_budget(base, name):
    """A framework that gives up on its own start after a timeout of its own (600 s unset) would exit before the round's
    boot deadline, which leaves aiter builds out and names the step; the guard puts that timeout past the default boot
    limit of any round."""
    launch = _launch(base)

    entry = {entry.name: entry for entry in launch.env_sources}[name]
    assert (entry.value, entry.source) == ("10800", LayerSource.GUARD)
    assert READY_TIMEOUT_SEC == 10800


@pytest.mark.parametrize(
    "base, name",
    [(_base(), "SGLANG_WARMUP_TIMEOUT"), (_VLLM_BASE, "VLLM_ENGINE_READY_TIMEOUT_S")],
)
@pytest.mark.parametrize(("budget", "expected"), [(14400, 18000), (21600, 25200), (14399.5, 18000)])
def test_the_guard_holds_the_frameworks_own_ready_timeout_past_a_boot_budget_above_it(base, name, budget, expected):
    """A test given a boot budget past 10800 s would otherwise watch a server that gave up on its own start first: the
    guard follows the budget, with the headroom it keeps over the default boot limit."""
    launch = _launch(base, boot_budget_sec=budget)

    entry = {entry.name: entry for entry in launch.env_sources}[name]
    assert (entry.value, entry.source) == (str(expected), LayerSource.GUARD)
    assert int(entry.value) >= budget + READY_MARGIN_SEC


@pytest.mark.parametrize("budget", [None, 60, 3600, 7200, 10800 - READY_MARGIN_SEC])
def test_a_boot_budget_within_the_default_keeps_the_ready_timeout(budget):
    """A budget only lengthens: one whose margin fits under 10800 s leaves the launch as it was without one."""
    assert ready_timeout_sec(budget) == READY_TIMEOUT_SEC
    entry = {entry.name: entry for entry in _launch(_VLLM_BASE, boot_budget_sec=budget).env_sources}
    assert entry["VLLM_ENGINE_READY_TIMEOUT_S"].value == str(READY_TIMEOUT_SEC)


def test_a_boot_budget_just_past_the_default_raises_the_ready_timeout():
    assert ready_timeout_sec(10800 - READY_MARGIN_SEC + 1) == READY_TIMEOUT_SEC + 1


def test_a_base_that_raises_the_ready_timeout_is_kept_and_the_guard_replaces_its_value():
    """Recipes raise it for a slow start (InferenceX's vLLM ones to 3600 s or 7200 s); a base frozen with it still
    composes, so a session holding one resumes."""
    base = replace(_VLLM_BASE, env={**_VLLM_BASE.env, "VLLM_ENGINE_READY_TIMEOUT_S": "7200"})
    launch = _launch(base)

    entry = {entry.name: entry for entry in launch.env_sources}["VLLM_ENGINE_READY_TIMEOUT_S"]
    assert (entry.value, entry.source, entry.overrode) == (
        str(READY_TIMEOUT_SEC),
        LayerSource.GUARD,
        (LayerSource.BASE,),
    )


@pytest.mark.parametrize("layer", ["user", "candidate"])
def test_the_guard_replaces_a_ready_timeout_any_layer_sets(layer):
    """A round's user layer re-states its base's environment, so a layer that sets the ready timeout is not refused:
    the guard's value replaces it, and the launch records whose value it replaced."""
    launch = _launch(_VLLM_BASE, **{layer: LaunchDelta(env_set={"VLLM_ENGINE_READY_TIMEOUT_S": "600"})})

    entry = {entry.name: entry for entry in launch.env_sources}["VLLM_ENGINE_READY_TIMEOUT_S"]
    assert (entry.value, entry.source, entry.overrode) == (
        str(READY_TIMEOUT_SEC),
        LayerSource.GUARD,
        (LayerSource(layer),),
    )
    assert "VLLM_ENGINE_READY_TIMEOUT_S" not in runner_owned(_VLLM_BASE).env


@pytest.mark.parametrize("candidate", [LaunchDelta(), LaunchDelta(env_set={"SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "1"})])
def test_the_guard_turns_off_the_core_dumps_sglang_waits_for_before_it_exits_a_crash(candidate):
    """SGLang's crash handler asks its schedulers for GPU core dumps and waits 60 s for them before it exits; a round's
    processes write no core dump, so the wait would only hold the cards of a server that already died."""
    sources = {entry.name: entry for entry in _launch(candidate=candidate).env_sources}
    entry = sources["SGLANG_CUDA_COREDUMP_BEFORE_CRASH"]

    assert (entry.value, entry.source) == ("0", LayerSource.GUARD)
    assert "SGLANG_CUDA_COREDUMP_BEFORE_CRASH" not in {entry.name for entry in _launch(_VLLM_BASE).env_sources}


def _llamacpp_compose(model_path, args=("-ngl", "99"), **server_changes) -> Launch | Refusal:
    query = replace(_base().query, framework="llamacpp", workload=Workload.FIXED, tp=None, isl=1024, osl=512)
    base = _base(query=query, framework="llamacpp", entrypoint=("llama-server",), args=args, golden_al=None)
    config = _config(workload=WorkloadKind.FIXED, agentx=None, fixed=_FIXED, profile=ProfileConfig(False))
    base_ref = replace(config.server.base, digest=base.digest())
    server = replace(config.server, base=base_ref, model_path=str(model_path), **server_changes)
    return compose(replace(config, server=server), base, _FACTS)


def test_a_native_server_runs_as_its_entrypoint_on_the_one_model_file_of_its_directory(tmp_path):
    (tmp_path / "Qwen-Q8_0.gguf").write_text("")
    (tmp_path / "tokenizer.json").write_text("{}")
    launch = _llamacpp_compose(tmp_path)

    assert isinstance(launch, Launch), launch
    assert launch.argv[0] == "llama-server"
    assert ("--model", (str(tmp_path / "Qwen-Q8_0.gguf"),), "guard", ()) in _sources(launch)
    assert ("--alias", ("glm",), "guard", ()) in _sources(launch)


def test_short_flags_that_differ_only_in_case_are_two_flags(tmp_path):
    """llama-server's ``-c`` is the context size and ``-C`` the CPU mask."""
    (tmp_path / "Qwen-Q8_0.gguf").write_text("")
    launch = _llamacpp_compose(tmp_path, ("-ngl", "99", "-c", "8192"), user=LaunchDelta(args_add=("-C", "ff")))

    assert isinstance(launch, Launch), launch
    assert {("-c", ("8192",), "base", ()), ("-C", ("ff",), "user", ())} <= set(_sources(launch))


@pytest.mark.parametrize("files", [(), ("a.gguf", "b.gguf")])
def test_a_model_directory_without_one_model_file_is_refused(tmp_path, files):
    for name in files:
        (tmp_path / name).write_text("")
    refusal = _llamacpp_compose(tmp_path)

    assert isinstance(refusal, Refusal)
    assert (refusal.step, refusal.source) == (FailedStep.CONFIG_INVALID, LayerSource.GUARD)


def test_a_pinned_context_flag_is_served_by_any_of_its_spellings(tmp_path):
    (tmp_path / "Qwen-Q8_0.gguf").write_text("")

    launch = _llamacpp_compose(tmp_path, args=("-ngl", "99", "-c", "8192"), pinned_args=("--ctx-size", "8192"))

    assert isinstance(launch, Launch), launch


@pytest.mark.parametrize(
    "context, candidate, detail",
    [
        (
            ("--ctx-size", "8192"),
            LaunchDelta(args_add=("-c", "4096")),
            "--ctx-size 8192 is pinned; the candidate layer sets -c 4096",
        ),
        (
            ("-c", "8192"),
            # A removal spec must start with a long flag, so a layer drops -c by naming both spellings.
            LaunchDelta(args_remove=("--ctx-size -c",)),
            "--ctx-size 8192 is pinned; the candidate layer removes -c",
        ),
    ],
    ids=["other-spelling-added", "other-spelling-removed"],
)
def test_a_pinned_context_flag_is_broken_by_any_of_its_spellings(tmp_path, context, candidate, detail):
    (tmp_path / "Qwen-Q8_0.gguf").write_text("")

    refusal = _llamacpp_compose(
        tmp_path, args=("-ngl", "99", *context), pinned_args=("--ctx-size", "8192"), candidate=candidate
    )

    assert isinstance(refusal, Refusal), refusal
    assert (refusal.step, refusal.source) == (FailedStep.PINNED_ARG_CHANGED, LayerSource.CANDIDATE)
    assert refusal.detail == detail


_SWITCH = ("--enable-x",)
_SEQS = ("--max-num-seqs", "64")
_COMPILATION = ("--compilation-config", '{"cudagraph_mode":"FULL"}')
_CTX_PIN = ("--ctx-size", "8192")
_TP_PIN = ("--tensor-parallel-size", "8")
_LEVEL_PIN = ("--optimization-level", "0")
_QUANT_PIN = ("--quantization", "fp8")
_EP_OFF_PIN = ("--no-enable-expert-parallel",)
_EP_DISABLE_PIN = ("--disable-expert-parallel",)
_EPLB_PIN = ("--eplb-config", '{"num_redundant_experts":0}')
_DP_SYNC_PIN = ("--dp-sync-interval", "1")


@dataclass(frozen=True)
class _Unset:
    """A flag the shared table pins unset rather than at a value."""

    flag: str


_SEQS_UNSET = _Unset("--max-num-seqs")
_SWITCH_UNSET = _Unset("--enable-x")
_COMPILATION_UNSET = _Unset("--compilation-config")
_CTX_UNSET = _Unset("--ctx-size")
_QUANT_UNSET = _Unset("--quantization")
_LEVEL_UNSET = _Unset("--optimization-level")
_VLLM_PINS = (
    _TP_PIN,
    _LEVEL_PIN,
    _QUANT_PIN,
    _EP_OFF_PIN,
    _EP_DISABLE_PIN,
    _EPLB_PIN,
    _DP_SYNC_PIN,
    _QUANT_UNSET,
    _LEVEL_UNSET,
)


@pytest.mark.parametrize(
    ("pinned", "base_args", "added", "removed", "composed_keeps", "touch_keeps"),
    [
        pytest.param(_SEQS, _SEQS, ("--max-num-seqs", "128"), (), False, False, id="other-value"),
        pytest.param(_SEQS, _SEQS, _SEQS, (), True, True, id="same-value-restated"),
        pytest.param(_SWITCH, _SWITCH, _SWITCH, (), True, True, id="switch-restated"),
        pytest.param(_SWITCH, _SWITCH, ("--enable-x", "1"), (), False, False, id="switch-followed-by-a-value"),
        pytest.param(_SWITCH, _SWITCH, ("--no-enable-x",), (), False, False, id="negation-added"),
        pytest.param(("--no-enable-x",), ("--no-enable-x",), _SWITCH, (), False, False, id="switch-added-on-negation"),
        pytest.param(_SWITCH, _SWITCH, ("--no-enable-x", "--enable-x"), (), True, True, id="negation-then-switch"),
        # vLLM pairs --enable-x with --disable-x: each undoes the other.
        pytest.param(_SWITCH, _SWITCH, ("--disable-x",), (), False, False, id="paired-disable-added"),
        pytest.param(("--disable-x",), ("--disable-x",), _SWITCH, (), False, False, id="paired-enable-added"),
        pytest.param(_SWITCH, _SWITCH, ("--disable-x", "--enable-x"), (), True, True, id="paired-disable-then-switch"),
        pytest.param(
            _COMPILATION,
            _COMPILATION,
            ("--compilation-config.cudagraph_mode", "PIECEWISE"),
            (),
            False,
            False,
            id="dotted-sub-key",
        ),
        pytest.param(("--x.y", "a"), ("--x.y", "a"), ("--x", '{"y":"b"}'), (), True, True, id="dotted-pin-exact"),
        pytest.param(_CTX_PIN, ("-c", "8192"), ("-c", "4096"), (), False, False, id="alias-other-value"),
        pytest.param(_CTX_PIN, _CTX_PIN, ("-c", "8192"), (), True, True, id="alias-same-value"),
        pytest.param(_CTX_PIN, ("-c", "8192"), ("-C", "ff"), (), True, True, id="cpu-mask-beside-c"),
        # compose files --c under -c's canonical name and drops the launch's copy, and no server reads --c as -c.
        pytest.param(_CTX_PIN, ("-c", "8192"), ("--c", "8192"), (), False, False, id="double-dash-letter-beside-c"),
        pytest.param(_SEQS, _SEQS, (), ("--max-num-seqs",), False, False, id="removal"),
        pytest.param(_SEQS, _SEQS, _SEQS, ("--max-num-seqs",), True, True, id="removal-plus-restate"),
        pytest.param(_CTX_PIN, _CTX_PIN, ("-c", "8192"), ("--ctx-size",), True, True, id="replaced-in-other-spelling"),
        pytest.param(_CTX_PIN, _CTX_PIN, ("-c", "4096"), ("--ctx-size",), False, False, id="replaced-other-value"),
        # Neither can the change rule see that the launch spells it -c, which a --ctx-size removal leaves.
        pytest.param(_CTX_PIN, ("-c", "8192"), (), ("--ctx-size",), True, False, id="other-spelling-removed"),
        # argparse serves an unambiguous prefix of a long option as that option.
        pytest.param(_SEQS, _SEQS, ("--max-num-se", "128"), (), False, False, id="abbreviation-other-value"),
        pytest.param(_SEQS, _SEQS, ("--max-num-se", "64"), (), True, True, id="abbreviation-same-value"),
        pytest.param(_SEQS, _SEQS, ("--max-num-se", "64"), ("--max-num-seqs",), False, False, id="abbreviation-alone"),
        pytest.param(_SWITCH, _SWITCH, ("--enable",), (), True, True, id="abbreviated-switch"),
        pytest.param(_SWITCH, _SWITCH, ("--no-enable",), (), False, False, id="abbreviated-negation"),
        pytest.param(_SWITCH, _SWITCH, ("--disable",), (), False, False, id="abbreviated-paired-disable"),
        pytest.param(
            _COMPILATION,
            _COMPILATION,
            ("--compilation-conf.cudagraph_mode", "PIECEWISE"),
            (),
            False,
            False,
            id="abbreviated-dotted-sub-key",
        ),
        # Another option sharing the prefix cannot be told from an abbreviation: a launch it serves is refused.
        pytest.param(
            ("--tokenizer-mode", "slow"),
            ("--tokenizer-mode", "slow"),
            ("--tokenizer", "/t"),
            (),
            False,
            False,
            id="another-option-sharing-the-prefix",
        ),
        pytest.param(_CTX_PIN, _CTX_PIN, ("-ct", "4096"), (), True, True, id="single-dash-prefix"),
        pytest.param(_TP_PIN, _TP_PIN, ("-tp", "4"), (), False, False, id="short-alias-other-value"),
        pytest.param(_TP_PIN, _TP_PIN, ("-tp", "8"), (), True, True, id="short-alias-same-value"),
        pytest.param(_QUANT_PIN, (*_TP_PIN, *_QUANT_PIN), ("-q", "mxfp4"), (), False, False, id="one-letter-alias"),
        # vLLM reads -O<n> as --optimization-level <n>.
        pytest.param(_LEVEL_PIN, (*_TP_PIN, *_LEVEL_PIN), ("-O3",), (), False, False, id="attached-level"),
        pytest.param(_LEVEL_PIN, (*_TP_PIN, *_LEVEL_PIN), ("-O0",), (), True, True, id="attached-same-level"),
        # vLLM's -ep spells --enable-expert-parallel, so it undoes either negation.
        pytest.param(
            _EP_OFF_PIN, (*_TP_PIN, *_EP_OFF_PIN), ("-ep",), (), False, False, id="alias-of-the-negated-switch"
        ),
        pytest.param(
            _EP_DISABLE_PIN, (*_TP_PIN, *_EP_DISABLE_PIN), ("-ep",), (), False, False, id="alias-of-the-paired-switch"
        ),
        pytest.param(
            _EP_DISABLE_PIN,
            (*_TP_PIN, *_EP_DISABLE_PIN),
            ("-ep", *_EP_DISABLE_PIN),
            (),
            True,
            True,
            id="alias-of-the-paired-switch-then-pin",
        ),
        # vLLM's -ep is a short option, but --ep abbreviates --eplb-config, its one long option starting so.
        pytest.param(
            _EPLB_PIN,
            (*_TP_PIN, *_EPLB_PIN),
            ("--ep", '{"num_redundant_experts":1}'),
            (),
            False,
            False,
            id="long-prefix-spelled-like-a-short-alias",
        ),
        pytest.param(_EPLB_PIN, (*_TP_PIN, *_EPLB_PIN), ("-ep",), (), True, True, id="short-alias-sharing-the-prefix"),
        pytest.param(
            _DP_SYNC_PIN, (*_TP_PIN, *_DP_SYNC_PIN), ("--dp", "2"), (), False, False, id="dp-abbreviates-dp-sync"
        ),
        # A flag pinned unset is broken by any group that may set it, whatever it carries.
        pytest.param(_SEQS_UNSET, (), _SEQS, (), False, False, id="unset-spelled"),
        pytest.param(_QUANT_UNSET, _TP_PIN, ("-q", "fp8"), (), False, False, id="unset-short-alias"),
        pytest.param(_CTX_UNSET, (), ("-c", "4096"), (), False, False, id="unset-one-letter-alias"),
        pytest.param(_SWITCH_UNSET, (), _SWITCH, (), False, False, id="unset-switch"),
        pytest.param(_SWITCH_UNSET, (), ("--no-enable-x",), (), False, False, id="unset-negation"),
        pytest.param(_SWITCH_UNSET, (), ("--disable-x",), (), False, False, id="unset-paired-disable"),
        pytest.param(
            _COMPILATION_UNSET,
            (),
            ("--compilation-config.cudagraph_mode", "PIECEWISE"),
            (),
            False,
            False,
            id="unset-dotted-sub-key",
        ),
        pytest.param(_SEQS_UNSET, (), ("--max-num-se", "64"), (), False, False, id="unset-abbreviation"),
        pytest.param(_SWITCH_UNSET, (), ("--enable",), (), False, False, id="unset-abbreviated-switch"),
        pytest.param(_LEVEL_UNSET, _TP_PIN, ("-O3",), (), False, False, id="unset-attached-number"),
        pytest.param(_SEQS_UNSET, (), ("--max-num-batched-tokens", "8192"), (), True, True, id="unset-left-unset"),
        pytest.param(_SEQS_UNSET, (), (), ("--max-num-seqs",), True, True, id="unset-removed"),
    ],
)
def test_compose_and_pin_touch_decide_a_pin_alike(
    tmp_path, pinned, base_args, added, removed, composed_keeps, touch_keeps
):
    """One rule decides a pin on a whole launch (every round's composition) and on a change (a kept step): they may
    differ only where the change rule cannot see the launch, and then only by refusing what the launch would keep.

    Once kept, the change is part of the launch the next round composes as its user layer, under the framework's own
    options."""
    kept = LaunchDelta(args_add=added, args_remove=removed)
    served, unset = ((), (pinned.flag,)) if isinstance(pinned, _Unset) else (pinned, ())
    pins = {"pinned_args": served, "pinned_unset": unset, "user": kept}
    if pinned in (_CTX_PIN, _CTX_UNSET):
        (tmp_path / "Qwen-Q8_0.gguf").write_text("")
        framework = Framework.LLAMACPP
        composed = _llamacpp_compose(tmp_path, args=("-ngl", "99", *base_args), **pins)
    elif pinned in _VLLM_PINS:
        base = _base(framework="vllm", entrypoint=("vllm", "serve"), args=base_args)
        framework = Framework.VLLM
        composed = _compose(base, **pins)
    else:
        base = _base(args=("--tp", "8", *base_args))
        framework = Framework(base.framework)
        composed = _compose(base, **pins)

    touched = pin_touch(served, unset, added, removed, framework_facts(framework).options())

    assert isinstance(composed, Launch) is composed_keeps, composed
    assert (touched is None) is touch_keeps, touched
    assert composed_keeps or not touch_keeps
    if not composed_keeps:
        assert composed.step is FailedStep.PINNED_ARG_CHANGED


def test_an_abbreviated_pinned_flag_is_named_as_the_layer_wrote_it():
    refusal = _refusal(
        pinned_args=("--context-length", "65536"), candidate=LaunchDelta(args_add=("--context-len", "4096"))
    )

    assert refusal.detail == "--context-length 65536 is pinned; the candidate layer sets --context-len 4096"


def test_an_option_the_guard_sets_is_no_abbreviation_of_a_pinned_flag():
    """vLLM's guard sets --model on every round, a prefix of --model-impl."""
    base = _base(
        framework="vllm", entrypoint=("vllm", "serve"), args=("--tensor-parallel-size", "8", "--model-impl", "vllm")
    )

    assert isinstance(_compose(base, pinned_args=("--model-impl", "vllm")), Launch)
