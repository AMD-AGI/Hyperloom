# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of ``base_launch.json``: round trip, the digest rule, and the layers a base may not set."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace

import pytest

from inference_suite.contracts import (
    BASE_LAUNCH_SCHEMA,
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
from inference_suite.contracts.base_launch import document_digest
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


def test_round_trip_through_json_keeps_the_base_and_its_digest():
    base = _base()
    document = json.loads(json.dumps(base.to_document()))

    assert document["schema"] == BASE_LAUNCH_SCHEMA
    assert document["digest"].startswith("sha256:")
    assert document["env"]["HF_TOKEN"] == {"sha256": _SHA}
    assert BaseLaunch.from_document(document) == base
    assert BaseLaunch.from_document(document).to_document() == document


def test_round_trip_without_golden_or_image():
    base = _base(
        query=replace(_base().query, workload=Workload.FIXED, isl=8192, osl=1024),
        source=LaunchSource(kind=SourceKind.DEFAULT_TABLE),
        image=ImageFacts(run=None, recipe=None, framework_version=None, version_basis=VersionBasis.NOT_APPLICABLE),
        golden_al=None,
    )
    assert BaseLaunch.from_document(base.to_document()) == base


def test_the_fields_an_agent_reads_are_written_where_it_reads_them_and_round_trip():
    document = json.loads(json.dumps(_base().to_document()))

    assert document["model"] == {"id": "zai-org/GLM-5.3", "path": "/data/models/GLM-5.3"}
    assert document["client"]["command"] == "aiperf --seed 7"
    assert (document["client"]["tool"], document["client"]["commit"]) == ("aiperf", _COMMIT)
    assert document["runner_owned"] == {"args": ["--host", "--port"], "env": ["HIP_VISIBLE_DEVICES"]}
    read = BaseLaunch.from_document(document)
    assert (read.model, read.client.command, read.runner_owned) == (
        LaunchModel("zai-org/GLM-5.3", "/data/models/GLM-5.3"),
        "aiperf --seed 7",
        RunnerOwned(args=("--host", "--port"), env=("HIP_VISIBLE_DEVICES",)),
    )


def test_the_client_command_quotes_each_argument():
    client = ClientLaunch(tool="aiperf", commit=_COMMIT, args=("--extra-inputs", '{"a": 1}'))
    assert client.command == "aiperf --extra-inputs '{\"a\":1}'"


@pytest.mark.parametrize("command", ["aiperf --seed 8", None])
def test_a_client_command_its_tool_and_args_do_not_render_is_refused(command):
    document = _base().to_document()
    document["client"]["command"] = command
    with pytest.raises(BaseLaunchError, match="client command"):
        BaseLaunch.from_document(document)


def _documented_digest(document: dict) -> str:
    """The digest by its written rule: what runs, the model by its id, the client without its rendered command."""
    keys = ("schema", "framework", "entrypoint", "topology", "args", "env", "golden_al")
    identity = {key: document[key] for key in keys}
    identity["model"] = {"id": document["model"]["id"]}
    identity["client"] = {key: value for key, value in document["client"].items() if key != "command"}
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def test_a_hand_written_base_with_a_model_path_and_a_client_command_reads_and_round_trips():
    written = {
        "schema": "hyperloom-base-launch/1",
        "source": {
            "kind": "inferencex",
            "repo": "https://github.com/SemiAnalysisAI/InferenceX",
            "commit": _COMMIT,
            "entry": "qwen3.8next-fp4-mi355x-sglang-agentic-mtp",
            "files": {"benchmarks/qwen3.8.yaml": _SHA},
        },
        "image": {"run": "sha256:" + _SHA, "recipe": "lmsysorg/sglang:nightly"},
        "framework": "sglang",
        "entrypoint": ["python3", "-m", "sglang.launch_server"],
        "model": {"id": "amd/Qwen3.8-Next-MXFP4", "path": "/data/models/Qwen3.8-Next-MXFP4"},
        "args": ["--tensor-parallel-size", "1", "--mem-fraction-static", "0.8"],
        "env": {"SGLANG_USE_AITER": "1"},
        "golden_al": {"value": 2.32, "method": "match-expected", "token_mode": "real-draft-token"},
        "client": {"command": "inferencex --seed 7"},
        "runner_owned": {
            "args": ["--host", "--port", "--model-path", "--served-model-name", "--watchdog-timeout"],
            "env": ["ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "PORT", "HF_HOME"],
        },
    }
    curve = {"repo": "https://github.com/SemiAnalysisAI/InferenceX", "commit": _COMMIT, "path": "al.json"}
    beside = {
        "query": {
            "model_id": "amd/Qwen3.8-Next-MXFP4",
            "framework": "sglang",
            "board": "mi355x",
            "workload": "agentx",
            "concurrencies": [12],
            "tp": None,
            "ep": None,
            "isl": None,
            "osl": None,
            "gfx": None,
            "memory_mib": None,
        },
        "source": {**written["source"], "api": None, "path": None, "locator": None, "strategy": None, "tools": {}},
        "point": {"conc": 12, "exact": True, "alternatives": [], "source_concs": [], "source_launches": []},
        "image": {
            **written["image"],
            "framework_version": "0.5.23",
            "version_basis": "assumed_latest",
            "assumed_release": "v0.5.23",
        },
        "topology": {"tp": 1, "ep": 1},
        "golden_al": {
            **written["golden_al"],
            "thinking_mode": "thinking_on",
            "spec_method": "EAGLE",
            "draft_model": None,
            "draft_length": 3,
            "curve": {**curve, "sha256": _SHA},
            "args": [],
            "env": {},
        },
        "client": {"tool": "inferencex", "commit": _COMMIT, "args": ["--seed", "7"], "env": {}, **written["client"]},
        "stripped": [],
        "warnings": [],
        "resolved_unix": 1_762_380_274,
        "upstream": [],
    }
    document = {**written, **beside}
    document["digest"] = _documented_digest(document)

    base = BaseLaunch.from_document(document)

    assert base.model == LaunchModel("amd/Qwen3.8-Next-MXFP4", "/data/models/Qwen3.8-Next-MXFP4")
    assert base.client.command == "inferencex --seed 7"
    assert base.runner_owned.env == tuple(written["runner_owned"]["env"])
    assert base.to_document() == document


def test_a_document_whose_digest_does_not_match_is_refused():
    document = _base().to_document()
    document["args"] = [*document["args"], "--enable-foo"]
    with pytest.raises(BaseLaunchError, match="base_digest_mismatch"):
        BaseLaunch.from_document(document)


def test_unknown_keys_are_refused():
    document = _base().to_document()
    document["extra"] = 1
    with pytest.raises(BaseLaunchError, match="unknown key 'extra'"):
        BaseLaunch.from_document(document)
    nested = _base().to_document()
    nested["golden_al"]["drift"] = 0
    with pytest.raises(BaseLaunchError, match="unknown key 'drift'"):
        BaseLaunch.from_document(nested)


def test_digest_reads_flag_equals_value_and_json_spacing_as_one_launch():
    spaced = _base(args=("--tp=8", "--json-model-override-args", '{"a":1}', "--disable-radix-cache"))
    assert spaced.digest() == _base().digest()
    assert spaced.args == _base().args


def test_the_digest_bytes_are_pinned():
    """A digest is persisted beside a run and compared across rounds: its bytes may not drift."""
    assert _base().digest() == "sha256:855fe6c16e4c93ef2b2eff2db4cf8e65b252f81c7a4335f4470fc00a9cca44af"
    assert (
        document_digest({"b": [1, 2.5, None], "a": "\u00e9"})
        == "sha256:d764fee2563da33e3d57334755404e635da33c995824b0adfabc4b6e1af4f608"
    )


def test_digest_keeps_argv_order():
    first = _base(args=("--tp", "4", "--tensor-parallel-size", "8"), topology=Topology(tp=8))
    second = _base(args=("--tensor-parallel-size", "8", "--tp", "4"), topology=Topology(tp=8))
    assert first.digest() != second.digest()


def test_digest_sorts_env_and_hashes_a_redacted_value():
    reordered = _base(env={"HF_TOKEN": Redacted(_SHA), "SGLANG_USE_AITER": "1"})
    assert reordered.digest() == _base().digest()
    assert _base(env={"SGLANG_USE_AITER": "1", "HF_TOKEN": Redacted("c" * 64)}).digest() != _base().digest()


def test_digest_leaves_out_provenance_and_covers_what_runs():
    base = _base()
    provenance = _base(
        source=replace(base.source, entry="another-entry"),
        point=replace(base.point, conc=128, exact=False),
        image=replace(base.image, run="rocm/other:latest"),
        query=replace(base.query, concurrencies=(128,)),
        model=LaunchModel(base.model.id, "/elsewhere/GLM-5.3"),
        runner_owned=RunnerOwned(args=("--host",)),
        stripped=(),
        warnings=(),
        resolved_unix=1,
    )
    assert provenance.digest() == base.digest()
    for changed in (
        _base(entrypoint=("sglang", "serve")),
        _base(model=LaunchModel("zai-org/GLM-5.3-FP8", base.model.path)),
        _base(golden_al=_golden(value=3.5)),
        _base(client=replace(base.client, args=("--seed", "8"))),
        _base(env={"SGLANG_USE_AITER": "0", "HF_TOKEN": Redacted(_SHA)}),
    ):
        assert changed.digest() != base.digest()


@pytest.mark.parametrize(
    ("args", "env", "named"),
    [
        (("--speculative-num-steps", "3"), {}, "--speculative-num-steps"),
        (("--speculative-algo", "EAGLE"), {}, "--speculative-algorithm"),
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
        ({"args": ("--tp", "8", "--port=30000")}, "--port"),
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


def test_an_operator_topology_must_be_the_one_launched():
    with pytest.raises(BaseLaunchError, match="asks for tp 8"):
        _base(topology=Topology(tp=4))


@pytest.mark.parametrize(
    ("framework", "args", "cards"),
    [
        ("sglang", ("--tp", "8"), 8),
        ("sglang", ("--tp", "8", "--dp-size", "2"), 16),
        ("sglang", ("--tp", "8", "--data-parallel-size", "8", "--enable-dp-attention"), 8),
        ("vllm", ("--tensor-parallel-size", "8"), 8),
        ("vllm", ("--tensor-parallel-size", "8", "--data-parallel-size", "2"), 16),
        ("vllm", ("-tp", "8", "-dp=2", "--enable-expert-parallel"), 16),
    ],
)
def test_a_launch_occupies_tp_cards_per_data_parallel_replica_that_holds_its_own(framework, args, cards):
    base = _base(query=replace(_base().query, framework=framework), framework=framework, args=args, golden_al=None)

    assert base.cards == cards


@pytest.mark.parametrize(
    ("workload", "isl", "osl"),
    [(Workload.FIXED, None, None), (Workload.FIXED, 8192, None), (Workload.AGENTX, 8192, 1024)],
)
def test_a_fixed_query_names_its_sequence_shape_and_an_agentx_query_none(workload, isl, osl):
    with pytest.raises(BaseLaunchError, match="a fixed query names its isl and osl"):
        replace(_base().query, workload=workload, isl=isl, osl=osl)


@pytest.mark.parametrize(
    ("recipe", "version"),
    [
        ("lmsysorg/sglang:v0.5.3rc0-rocm700-mi35x", "0.5.3rc0"),
        ("vllm/vllm-openai-rocm:v0.10.2rc1", "0.10.2rc1"),
        ("vllm/vllm-openai-rocm:v0.11.0b2", "0.11.0b2"),
        ("lmsysorg/sglang:v0.5.4a1", "0.5.4a1"),
        ("vllm/vllm-openai-rocm:v0.10.2.post1", "0.10.2.post1"),
        ("vllm/vllm-openai-rocm:v0.12.0.dev3", "0.12.0.dev3"),
        ("vllm/vllm-openai:v0.10.1.1", "0.10.1.1"),
    ],
)
def test_a_pre_release_or_post_release_tag_is_a_tag_version(recipe, version):
    image = ImageFacts(run=None, recipe=recipe, framework_version=version, version_basis=VersionBasis.TAG)
    assert BaseLaunch.from_document(_base(image=image).to_document()).image == image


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


def test_a_scriptable_base_round_trips_with_no_client_and_its_digest_follows_the_script_content():
    base = _scriptable()
    document = json.loads(json.dumps(base.to_document()))

    assert document["client"] is None and document["entrypoint"] == ["bash", "xdit"]
    assert BaseLaunch.from_document(document) == base
    changed = replace(base, source=replace(base.source, files={"xdit": "c" * 64}))
    assert changed.digest() != base.digest()
    assert replace(base, source=replace(base.source, path="/elsewhere/xdit.sh")).digest() == base.digest()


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


def test_a_query_records_the_card_it_was_asked_on_and_one_written_before_reads_none():
    query = replace(_base().query, gfx="gfx942", memory_mib=262128)
    document = json.loads(json.dumps(query.to_document()))

    assert (document["gfx"], document["memory_mib"]) == ("gfx942", 262128)
    assert LaunchQuery.from_document(document) == query
    del document["gfx"], document["memory_mib"]
    assert LaunchQuery.from_document(document) == replace(query, gfx=None, memory_mib=None)
    assert _base(query=query).digest() == _base().digest()


@pytest.mark.parametrize(("field", "value"), [("gfx", ""), ("gfx", " gfx942"), ("memory_mib", 0), ("memory_mib", "1")])
def test_a_query_refuses_a_card_fact_of_the_wrong_shape(field, value):
    with pytest.raises(BaseLaunchError, match=f"the query's {field}"):
        replace(_base().query, **{field: value})


def test_a_scriptable_query_names_no_sequence_shape():
    with pytest.raises(BaseLaunchError, match="any other query neither"):
        replace(_scriptable().query, isl=1024, osl=128)


def test_upstream_revisions_round_trip_and_stay_out_of_the_digest():
    document = json.loads(json.dumps(_base().to_document()))

    assert document["upstream"][1] == {
        "source": "hf_model",
        "location": "https://huggingface.co/api/models/zai-org/GLM-5.3",
        "revision": "c" * 40,
    }
    assert BaseLaunch.from_document(document).upstream == _UPSTREAM
    assert _base(upstream=()).digest() == _base().digest()


def test_unexpressed_entries_round_trip_stay_out_of_the_digest_and_out_of_a_document_that_names_none():
    named = _base(unexpressed=("patch", "setup_commands"))
    document = json.loads(json.dumps(named.to_document()))

    assert document["unexpressed"] == ["patch", "setup_commands"]
    assert BaseLaunch.from_document(document) == named
    assert named.digest() == _base().digest()
    assert "unexpressed" not in _base().to_document()


def test_a_base_document_without_upstream_revisions_is_refused():
    document = _base().to_document()
    del document["upstream"]

    with pytest.raises(BaseLaunchError, match="upstream"):
        BaseLaunch.from_document(document)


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
