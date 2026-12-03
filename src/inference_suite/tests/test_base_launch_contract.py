# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of ``base_launch.json``: round trip, the digest rule, and the layers a base may not set."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from inference_suite.contracts import (
    BaseLaunch,
    BaseLaunchError,
    ClientLaunch,
    GoldenAcceptance,
    GoldenCurve,
    ImageFacts,
    LaunchModel,
    LaunchPoint,
    LaunchQuery,
    LaunchSource,
    PointAlternative,
    Redacted,
    RunnerOwned,
    SourceApi,
    SourceKind,
    Topology,
    UpstreamRevision,
    UpstreamSource,
    VersionBasis,
    Workload,
)
from inference_suite.golden import golden_owned_settings

_COMMIT = "a" * 40
_SHA = "b" * 64


_UPSTREAM = (
    UpstreamRevision(UpstreamSource.INFERENCEX, "https://github.com/SemiAnalysisAI/InferenceX", _COMMIT),
    UpstreamRevision(UpstreamSource.HF_MODEL, "https://huggingface.co/api/models/zai-org/GLM-5.3", "c" * 40),
    UpstreamRevision(UpstreamSource.VLLM_RECIPES, "https://recipes.example/x.json", _SHA),
)


def _golden(**changes) -> GoldenAcceptance:
    golden = GoldenAcceptance(
        value=3.48,
        method="match-expected",
        token_mode="real-draft-token",
        spec_method="EAGLE",
        draft_length=3,
        curve=GoldenCurve(
            repo="https://github.com/SemiAnalysisAI/InferenceX", commit=_COMMIT, path="al.json", sha256=_SHA
        ),
        draft_model="lmsys/draft",
        args=("--speculative-algorithm", "EAGLE", "--speculative-num-steps=3"),
        env={"SGLANG_SIMULATE_ACC_LEN": "3.48"},
    )
    return replace(golden, **changes)


def _base(**changes) -> BaseLaunch:
    base = BaseLaunch(
        query=LaunchQuery(
            model_id="zai-org/GLM-5.3",
            framework="sglang",
            board="mi355x",
            workload=Workload.AGENTX,
            concurrencies=(8, 64),
            tp=8,
        ),
        source=LaunchSource(
            kind=SourceKind.INFERENCEX,
            repo="https://github.com/SemiAnalysisAI/InferenceX",
            commit=_COMMIT,
            entry="glm5.3-fp8-mi355x-sglang-agentic",
            files={"amd-master.yaml": _SHA},
            tools={"srtctl": _COMMIT},
            api=SourceApi(url="https://recipes.example/x.json", response_sha256=_SHA, fetched_unix=1),
        ),
        point=LaunchPoint(
            conc=64, exact=True, alternatives=(PointAlternative(topology=Topology(tp=4), locator="tp4"),)
        ),
        image=ImageFacts(
            run="rocm/sgl-dev:local",
            recipe="lmsysorg/sglang:v0.5.23-rocm700-mi35x",
            framework_version="0.5.23",
            version_basis=VersionBasis.TAG,
        ),
        framework="sglang",
        entrypoint=("python3", "-m", "sglang.launch_server"),
        model=LaunchModel("zai-org/GLM-5.3", "/data/models/GLM-5.3"),
        topology=Topology(tp=8),
        args=("--tp", "8", '--json-model-override-args={"a": 1}', "--disable-radix-cache"),
        env={"SGLANG_USE_AITER": "1", "HF_TOKEN": Redacted(_SHA)},
        client=ClientLaunch(tool="aiperf", commit=_COMMIT, args=("--seed", "7"), env={"AIPERF_EXPERIMENTAL_FAST": "0"}),
        resolved_unix=1_700_000_000,
        golden_al=_golden(),
        runner_owned=RunnerOwned(args=("--host", "--port"), env=("HIP_VISIBLE_DEVICES",)),
        stripped=("--host",),
        warnings=("no exact point",),
        upstream=_UPSTREAM,
    )
    return replace(base, **changes)


def test_the_client_command_quotes_each_argument():
    client = ClientLaunch(tool="aiperf", commit=_COMMIT, args=("--extra-inputs", '{"a": 1}'))
    assert client.command == "aiperf --extra-inputs '{\"a\":1}'"


@pytest.mark.parametrize("command", ["aiperf --seed 8", None])
def test_a_client_command_its_tool_and_args_do_not_render_is_refused(command):
    document = _base().to_document()
    document["client"]["command"] = command
    with pytest.raises(BaseLaunchError, match="client command"):
        BaseLaunch.from_document(document)


def test_digest_keeps_argv_order():
    first = _base(args=("--tp", "4", "--tensor-parallel-size", "8"), topology=Topology(tp=8))
    second = _base(args=("--tensor-parallel-size", "8", "--tp", "4"), topology=Topology(tp=8))
    assert first.digest() != second.digest()


@pytest.mark.parametrize(
    ("args", "env", "named"),
    [
        (("--speculative-num-steps", "3"), {}, "--speculative-num-steps"),
        (("--speculative-config", '{"method":"eagle"}'), {}, "--speculative-config.method"),
        (("--speculative-config.num_speculative_tokens", "3"), {}, "--speculative-config.num_speculative_tokens"),
        ((), {"SGLANG_SIMULATE_ACC_LEN": "3"}, "SGLANG_SIMULATE_ACC_LEN"),
    ],
)
def test_args_or_env_setting_a_golden_key_are_refused_when_a_golden_layer_exists(args, env, named):
    with pytest.raises(BaseLaunchError, match=f"golden-owned {named}"):
        _base(args=("--tp", "8", *args), env=env)


def test_a_base_without_golden_may_carry_its_own_draft():
    base = _base(golden_al=None, args=("--tp", "8", "--speculative-num-steps", "3"))
    assert golden_owned_settings([("speculative-num-steps", "3")], {}) == {"--speculative-num-steps": "3"}
    assert BaseLaunch.from_document(base.to_document()) == base


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"args": ("--tp", "8", "--port", "30000")}, "--port"),
        ({"args": ("--tp", "8", "--Port=30000")}, "--port"),
        ({"env": {"HIP_VISIBLE_DEVICES": "0"}}, "HIP_VISIBLE_DEVICES"),
        ({"golden_al": _golden(args=("--speculative-num-steps", "3", "--host", "0.0.0.0"))}, "--host"),
    ],
)
def test_args_or_env_setting_a_runner_owned_key_are_refused(changes, named):
    with pytest.raises(BaseLaunchError, match=f"runner-owned {named}"):
        _base(**changes)


def test_agentx_refuses_the_default_table_and_frameworks_without_agentx_recipes():
    with pytest.raises(BaseLaunchError, match="default table"):
        _base(
            source=LaunchSource(kind=SourceKind.DEFAULT_TABLE),
            image=ImageFacts(run=None, recipe=None, framework_version=None, version_basis=VersionBasis.NOT_APPLICABLE),
        )
    with pytest.raises(BaseLaunchError, match="AgentX base runs"):
        _base(framework="xdit")


def test_an_image_without_a_version_in_its_tag_assumes_the_latest_release():
    image = ImageFacts(
        run="rocm/vllm:local",
        recipe="vllm/vllm-openai-rocm:nightly",
        framework_version="0.11.2",
        version_basis=VersionBasis.ASSUMED_LATEST,
        assumed_release="v0.11.2",
    )
    base = _base(image=image)
    assert BaseLaunch.from_document(base.to_document()).image == image
    assert base.digest() == _base().digest()
    with pytest.raises(BaseLaunchError, match="names the release"):
        replace(image, assumed_release=None)
    with pytest.raises(BaseLaunchError, match="framework version must match"):
        replace(image, framework_version="nightly")


def test_version_basis_follows_whether_the_source_names_an_image():
    with pytest.raises(BaseLaunchError, match="not_applicable exactly when"):
        _base(
            image=ImageFacts(run=None, recipe=None, framework_version=None, version_basis=VersionBasis.NOT_APPLICABLE)
        )
    with pytest.raises(BaseLaunchError, match="no recipe framework version"):
        ImageFacts(run=None, recipe=None, framework_version="0.5.23", version_basis=VersionBasis.NOT_APPLICABLE)


def test_a_source_names_repo_and_commit_together():
    with pytest.raises(BaseLaunchError, match="together"):
        LaunchSource(kind=SourceKind.INFERENCEX, repo="https://github.com/x/y")


def test_a_wrong_schema_is_refused():
    document = copy.deepcopy(_base().to_document())
    document["schema"] = "hyperloom-base-launch/2"
    with pytest.raises(BaseLaunchError, match="schema"):
        BaseLaunch.from_document(document)


def _scriptable(**changes) -> BaseLaunch:
    base = _base(
        query=LaunchQuery(
            model_id="black-forest-labs/FLUX.1-dev",
            framework="xdit",
            board="mi355x",
            workload=Workload.SCRIPTABLE,
            concurrencies=(1,),
        ),
        source=LaunchSource(kind=SourceKind.DEFAULT_TABLE, path="/pkg/xdit.sh", files={"xdit": _SHA}),
        point=LaunchPoint(conc=1, exact=True),
        image=ImageFacts(run=None, recipe=None, framework_version=None, version_basis=VersionBasis.NOT_APPLICABLE),
        framework="xdit",
        entrypoint=("bash", "xdit"),
        model=LaunchModel("black-forest-labs/FLUX.1-dev", "/models/FLUX.1-dev"),
        args=(),
        env={},
        client=None,
        golden_al=None,
        runner_owned=RunnerOwned(),
        stripped=(),
        warnings=(),
    )
    return replace(base, **changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"client": ClientLaunch(tool="aiperf", commit=_COMMIT)}, "runs no client"),
        ({"args": ("--steps", "4")}, "no args, env or golden layer"),
        ({"env": {"XDIT_HEIGHT": "768"}}, "no args, env or golden layer"),
        ({"golden_al": _golden(args=(), env={})}, "no args, env or golden layer"),
        ({"source": LaunchSource(kind=SourceKind.DEFAULT_TABLE)}, "sha256 of its script"),
    ],
)
def test_a_scriptable_base_runs_its_script_alone(changes, message):
    with pytest.raises(BaseLaunchError, match=message):
        _scriptable(**changes)


def test_a_serving_base_runs_a_client():
    with pytest.raises(BaseLaunchError, match="runs no client"):
        _base(client=None)


def test_a_scriptable_query_names_no_sequence_shape():
    with pytest.raises(BaseLaunchError, match="any other query neither"):
        replace(_scriptable().query, isl=1024, osl=128)


@pytest.mark.parametrize(
    ("source", "revision"),
    [(UpstreamSource.INFERENCEX, "main"), (UpstreamSource.HF_MODEL, _SHA), (UpstreamSource.VLLM_RECIPES, _COMMIT)],
)
def test_an_upstream_revision_of_the_wrong_form_is_refused(source, revision):
    with pytest.raises(BaseLaunchError):
        UpstreamRevision(source, "https://example/x", revision)


@pytest.mark.parametrize(
    ("concs", "launched"),
    [((4, 8, 16), (4, 4)), ((4, 8), (4, 32))],
)
def test_a_point_whose_source_launches_repeat_or_name_another_concurrency_is_refused(concs, launched):
    from inference_suite.contracts import LaunchPoint, SourcePointLaunch

    with pytest.raises(BaseLaunchError, match="at most once"):
        LaunchPoint(16, True, source_concs=concs, source_launches=tuple(SourcePointLaunch(c, (), {}) for c in launched))
