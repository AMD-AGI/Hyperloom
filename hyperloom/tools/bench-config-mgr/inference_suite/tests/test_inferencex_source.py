# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""InferenceX as a recipe source, against snapshots recorded from InferenceX itself.

``ce35bc935.json.gz`` records InferenceX main at ce35bc935: its master and runner configs, ``select_recipe``,
``acceptance_length`` and ``build_overrides`` for every AMD single-node point, srtctl's (acfb4dc)
``_config_to_cli_args`` on each selected worker's args, and a digest of each point InferenceX's own matrix generator
and launcher produce. ``a1e8f975.json.gz`` records the head of InferenceX PR #4593 for the GLM-5.3 MXFP4 AgentX
entry it adds.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import subprocess
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest
import yaml

from inference_suite.contracts import LaunchQuery, SourceKind, Workload
from inference_suite.frameworks import Framework, framework_facts
from inference_suite.pins import INFERENCEX_CLIENT_COMMIT, INFERENCEX_REPO_URL
from inference_suite.recipe import inferencex
from inference_suite.recipe.inferencex import (
    MASTER,
    PROJECT,
    RUNNERS,
    agentx_trace,
    InferencexPoint,
    inferencex_launches,
    served_points,
    srtctl_cli_args,
)
from inference_suite.recipe.model import (
    InferencexSnapshot,
    RepoBundle,
    RecipeSourceError,
    SourceLaunch,
    SourceMiss,
    runner_owned,
)
from inference_suite.tests.recorded import RECORDED

_FIXTURES = RECORDED / "inferencex"
_DSR1 = "deepseek-ai/DeepSeek-R1-0528"
_GLM53 = "amd/GLM-5.3-Quark-MXFP4-AttnFP8"


@cache
def _recording(name: str) -> dict:
    return json.loads(gzip.decompress((_FIXTURES / name).read_bytes()))


def _main() -> InferencexSnapshot:
    return InferencexSnapshot.from_document(_recording("ce35bc935.json.gz")["snapshot"])


def _pr4593() -> InferencexSnapshot:
    return InferencexSnapshot.from_document(_recording("a1e8f975.json.gz")["snapshot"])


def _fixed(model: str = _DSR1, *, concurrencies=(64,), board: str = "mi355x", **changes) -> LaunchQuery:
    query = {"framework": "sglang", "isl": 8192, "osl": 1024, **changes}
    return LaunchQuery(
        model_id=model, board=board, workload=Workload.FIXED, concurrencies=tuple(concurrencies), **query
    )


def _agentx(model: str, *, concurrencies, framework: str = "sglang", board: str = "mi355x") -> LaunchQuery:
    return LaunchQuery(
        model_id=model, framework=framework, board=board, workload=Workload.AGENTX, concurrencies=concurrencies
    )


def every_point(bundle: RepoBundle) -> tuple[InferencexPoint, ...]:
    """Every point of ``bundle``, as the queries for each model and framework its master config names see them on each
    board its runner config labels.

    The queries are hundreds and read the same two documents, so the documents are parsed once for all of them."""
    documents = {path: yaml.safe_load(bundle.text(path)) for path in (MASTER, RUNNERS)}
    boards = [label for label in documents[RUNNERS]["labels"] if ":" not in label]
    served: dict[str, InferencexPoint] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inferencex, "_yaml_mapping", lambda _bundle, path: documents[path])
        for model, framework in sorted({(each["model"], each["framework"]) for each in documents[MASTER].values()}):
            for board in boards:
                query = _fixed(model, framework=framework, board=board)
                served.update((point.key, point) for point in served_points(query, bundle).points)
    for path, document in documents.items():
        assert document == yaml.safe_load(bundle.text(path)), f"a query changed {path} for the queries after it"
    return tuple(served.values())


def _launches(query: LaunchQuery, snapshot: InferencexSnapshot | None = None) -> tuple[SourceLaunch, ...]:
    found = inferencex_launches(query, snapshot or _main())
    assert not isinstance(found, SourceMiss), found
    return found


def _point_digest(recipe: str, environment: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps({"recipe": recipe, "environment": environment}, sort_keys=True).encode()
    ).hexdigest()


def test_points_and_their_launcher_environment_match_inferencex_own_matrix():
    points = every_point(_main().bundle)

    assert len(points) == 321
    # The launcher adds IS_MULTINODE only after ce35bc935, which predates it and ignores it.
    environments = [
        {key: value for key, value in point.environment().items() if key != "IS_MULTINODE"} for point in points
    ]
    assert sorted(_point_digest(point.recipe, environment) for point, environment in zip(points, environments)) == (
        sorted(_recording("ce35bc935.json.gz")["upstream_points"])
    )


def test_a_point_environment_names_one_single_node_worker_for_inferencex_worker_resources():
    for point in every_point(_main().bundle):
        environment = point.environment()

        assert environment["IS_MULTINODE"] == "false", point.key
        assert environment["GPU_COUNT"] == str(point.tp * point.pp * point.pcp), point.key


def test_an_agentic_block_without_dram_utilization_leaves_the_offload_dram_to_inferencex_launch():
    bundle = _main().bundle
    master = yaml.safe_load(bundle.text(MASTER))
    for entry in master.values():
        for block in entry["scenarios"].get("agentic-coding") or ():
            block.pop("dram-utilization", None)
    stripped = replace(bundle, files={**bundle.files, MASTER: yaml.safe_dump(master)})
    points = [point for point in every_point(stripped) if point.kv_offloading == "dram"]

    assert points
    assert all("TOTAL_CPU_DRAM_GB" not in point.environment() for point in points)
    assert all(point.environment()["KV_OFFLOADING"] == "dram" for point in points)


def test_every_point_binds_exactly_one_variant_as_recorded():
    snapshot = _main()
    points = every_point(snapshot.bundle)

    assert {point.key for point in points} == set(snapshot.selections)
    assert not snapshot.rejections
    for point in points:
        assert snapshot.selections[point.key].variant.startswith(point.recipe), point.key


def test_argv_renders_role_args_as_srtctl_does():
    recorded = _recording("ce35bc935.json.gz")["srtctl_args"]
    for key, selection in _main().selections.items():
        engine = selection.recipe["engine"]
        engine = engine["type"] if isinstance(engine, dict) else engine

        rules = framework_facts(Framework(engine)).srtctl

        assert list(srtctl_cli_args(rules, selection.recipe["roles"]["agg"]["args"])) == recorded[key], key


def _recipe_launches(engine: str, args: dict, *, gpus: int = 8, frontend: dict | None = None):
    """The DeepSeek-R1 TP8 fixed query's answer when every point it serves selects an ``engine`` worker of ``args``."""
    snapshot, query = _main(), _fixed(tp=8)
    keys = {point.key for point in served_points(query, snapshot.bundle).points}
    recipe = {"engine": engine, "roles": {"agg": {"args": args, "gpus": gpus}}, "frontend": frontend or {}}
    selections = {
        key: replace(selection, recipe=recipe, golden_overrides=()) if key in keys else selection
        for key, selection in snapshot.selections.items()
    }
    return inferencex_launches(query, replace(snapshot, selections=selections))


@pytest.mark.parametrize(
    ("args", "tp"),
    [
        ({"max_num_seqs": 4}, "8"),
        ({"pipeline_parallel_size": 2, "max_num_seqs": 4}, "4"),
        ({"prefill-context-parallel-size": 2, "pipeline_parallel_size": 2}, "2"),
        ({"pipeline_parallel_size": None, "prefill_context_parallel_size": False}, "8"),
    ],
)
def test_an_atom_worker_takes_the_gpus_its_stages_leave_as_its_tp_and_keeps_its_keys_spelling(args, tp):
    [launch] = _launches_of(_recipe_launches("atom", args))
    kept = tuple(
        token
        for key, value in sorted(args.items())
        if value is not None and value is not False
        for token in (f"--{key}", str(value))
    )

    assert launch.entrypoint == ("python3", "-m", "atom.entrypoints.openai_server")
    assert launch.args == ("-tp", tp, *kept)


@pytest.mark.parametrize(("gpus", "stages"), [(8, 3), (6, 4), (8, 0)])
def test_an_atom_worker_its_gpus_cannot_split_into_its_stages_is_refused(gpus, stages):
    with pytest.raises(RecipeSourceError, match=f"an ATOM worker of {gpus} GPUs cannot split into {stages} stages"):
        _recipe_launches("atom", {"pipeline_parallel_size": stages}, gpus=gpus)


@pytest.mark.parametrize("key", ["kv_transfer_config", "kv-transfer-config"])
def test_a_vllm_worker_takes_its_kv_transfer_config_as_json_text_and_its_other_keys_dashed(key):
    config = {"kv_connector": "MoRIIOConnector", "kv_role": "kv_both"}
    [launch] = _launches_of(_recipe_launches("vllm", {key: config, "max_num_seqs": 4}))

    assert launch.entrypoint == ("vllm", "serve")
    assert launch.args == ("--kv-transfer-config", json.dumps(config), "--max-num-seqs", "4")


@pytest.mark.parametrize(
    ("engine", "key"),
    [
        ("vllm", "connector"),
        ("atom", "tp"),
        ("atom", "tensor_parallel_size"),
        ("atom", "kv_transfer_config"),
        ("atom", "extra-kv-connectors"),
    ],
)
def test_an_arg_srtctl_renders_from_its_job_topology_is_not_reproduced(engine, key):
    miss = _recipe_launches(engine, {key: 1})

    assert isinstance(miss, SourceMiss), miss
    assert f"srtctl renders {key} from its job topology" in miss.reason


def test_an_sglang_worker_reproduces_the_args_srtctl_renders_from_its_topology_for_the_others():
    [launch] = _launches_of(_recipe_launches("sglang", {"tp": 8, "connector": "x"}))

    assert launch.args == ("--connector", "x", "--tp", "8")


@pytest.mark.parametrize(
    ("engine", "frontend"), [("sglang", "atomesh"), ("vllm", "sglang"), ("atom", "sglang"), ("atom", "vllm")]
)
def test_a_worker_behind_another_engines_frontend_is_not_reproduced(engine, frontend):
    miss = _recipe_launches(engine, {}, frontend={"type": frontend})

    assert isinstance(miss, SourceMiss), miss
    assert f"it serves through the {frontend} frontend" in miss.reason


@pytest.mark.parametrize("engine", ["llamacpp", "xdit", "custom", "trt", "SGLANG"])
def test_an_engine_srtctl_does_not_start_is_not_reproduced(engine):
    miss = _recipe_launches(engine, {"tp": 8})

    assert isinstance(miss, SourceMiss), miss
    assert f"it runs engine {engine}" in miss.reason


def _launches_of(found):
    assert not isinstance(found, SourceMiss), found
    return found


@pytest.mark.parametrize(
    ("framework", "own"),
    [
        (
            Framework.SGLANG,
            {"model-path", "port", "enable-metrics", "nccl-port", "grpc-http-sidecar-port", "smg-http-sidecar-port"},
        ),
        (Framework.VLLM, {"model", "port", "headless", "master-addr", "nnodes", "node-rank"}),
        (Framework.ATOM, {"model", "server-port"}),
    ],
    ids=("sglang", "vllm", "atom"),
)
def test_a_recipe_keeps_none_of_the_flags_the_runner_sets_on_every_round(framework, own):
    assert runner_owned(framework) == {"host", "served-model-name", *own}


def test_dsr1_fixed_launch_is_the_selected_variant_without_runner_owned_flags():
    [tp8] = _launches(_fixed(tp=8))

    assert tp8.source.kind is SourceKind.INFERENCEX
    assert tp8.source.commit == "ce35bc935c592818bb7afd15aeefdf3a45aae799"
    assert tp8.source.entry == "dsr1-fp8-mi355x-sglang"
    assert (
        tp8.source.locator
        == "benchmarks/single_node/srt-slurm-recipes/dsr1/sglang/mi355x-fp8/8k1k.yaml:zip_override_tp8_ep1[4]"
    )
    assert tp8.source.tools == {"srt-slurm": "acfb4dcc3bd48fd6a1e7b615e849e7954c0c3852"}
    assert f"{PROJECT}/benchmarks/single_node/srt-slurm-recipes/dsr1/sglang/mi355x-fp8/8k1k.yaml" in tp8.source.files
    assert tp8.entrypoint == ("python3", "-m", "sglang.launch_server")
    assert tp8.image.startswith("lmsysorg/sglang:v0.5.22-rocm720-mi35x@sha256:")
    assert (tp8.topology.tp, tp8.topology.ep, tp8.conc, tp8.exact) == (8, 1, 64, True)
    assert tp8.args == (
        *("--attention-backend", "aiter", "--chunked-prefill-size", "196608", "--cuda-graph-max-bs-decode", "64"),
        *("--data-parallel-size", "1", "--disable-radix-cache", "--expert-parallel-size", "1"),
        *("--kv-cache-dtype", "fp8_e4m3", "--max-prefill-tokens", "196608", "--mem-fraction-static", "0.8"),
        *("--num-continuous-decode-steps", "8", "--tensor-parallel-size", "8", "--trust-remote-code"),
    )
    assert tp8.stripped == ("--enable-metrics", "--served-model-name")
    assert tp8.env == {"RCCL_MSCCL_ENABLE": "0", "ROCM_QUICK_REDUCE_QUANTIZATION": "INT4", "SGLANG_USE_AITER": "1"}
    assert tp8.golden is None
    assert tp8.warnings == ()


def test_a_bare_repo_name_is_read_as_given_by_the_single_node_source():
    bundle = _main().bundle

    assert served_points(_fixed("DeepSeek-R1-0528", tp=8), bundle).points == ()
    assert agentx_trace(bundle, ("DeepSeek-R1-0528",)) == _FULL_CORPUS


def test_dsr1_c64_is_served_by_both_tp_arms():
    launches = _launches(_fixed())

    assert sorted((launch.topology.tp, launch.conc) for launch in launches) == [(4, 64), (8, 64)]
    assert {launch.source.entry for launch in launches} == {"dsr1-fp8-mi355x-sglang"}


def test_a_concurrency_between_points_takes_the_nearest_larger_point_of_each_arm():
    launches = _launches(_fixed(concurrencies=(8, 48)))

    assert sorted((launch.topology.tp, launch.conc, launch.exact) for launch in launches) == [
        (4, 64, False),
        (8, 64, False),
    ]
    assert all("no point at concurrency 48" in launch.warnings[0] for launch in launches)


def test_fixed_workload_skips_speculative_entries():
    launches = _launches(_fixed(concurrencies=(4,)))
    assert {launch.source.entry for launch in launches} == {"dsr1-fp8-mi355x-sglang"}

    miss = inferencex_launches(_fixed("amd/DeepSeek-R1-0528-MXFP4", concurrencies=(4,)), _main())
    assert isinstance(miss, SourceMiss)
    assert "a fixed workload runs no speculative decoding" in miss.reason


def test_fixed_workload_needs_the_same_sequence_shape():
    miss = inferencex_launches(_fixed(isl=1024, osl=1024), _main())

    assert isinstance(miss, SourceMiss)
    assert "runs 8192/1024, not 1024/1024" in miss.reason


def test_an_operator_topology_keeps_only_its_arm():
    miss = inferencex_launches(_fixed(tp=2), _main())

    assert isinstance(miss, SourceMiss)
    assert "it runs tp 4, not 2" in miss.reason


def test_null_in_an_override_deletes_the_base_setting():
    model = "amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8"
    [c1] = [launch for launch in _launches(_agentx(model, concurrencies=(1,))) if launch.exact]

    assert c1.source.locator.endswith("agentic.yaml:override_c1")
    assert "--enable-amd-monokernel" in c1.args
    assert "--enable-linear-replayssm-spec" not in c1.args
    assert "--ple-offload-embedding" not in c1.args


def test_agentx_launch_carries_the_recorded_golden_acceptance():
    model = "amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8"
    [c1] = [launch for launch in _launches(_agentx(model, concurrencies=(1,))) if launch.exact]

    assert c1.golden.value == 2.32
    assert (
        c1.golden.curve.path
        == f"{PROJECT}/infx/golden_al_distribution/qwen3.8-flash-next-fp8__mtp__native__default-default.yaml"
    )
    assert c1.env["SGLANG_SIMULATE_ACC_LEN"] == "2.32"
    assert c1.env["SGLANG_SIMULATE_ACC_METHOD"] == "match-expected"
    assert c1.client_env["AIPERF_REQUIRED_SERVER_METRIC_PREFIX"] == "sglang:"
    assert "CONC" not in c1.client_env


def test_an_atom_agentic_entry_serves_agentx_and_its_replay_requires_atoms_metrics():
    points = [point for point in every_point(_main().bundle) if point.framework == "atom"]
    agentic = next(point for point in points if point.scenario.value == "agentic-coding")
    query = _agentx(agentic.model, concurrencies=(agentic.conc,), framework="atom", board=agentic.board)

    launches = inferencex_launches(query, _main())

    assert not isinstance(launches, SourceMiss), launches
    assert {launch.framework for launch in launches} == {"atom"}
    assert all(launch.golden is not None and launch.golden.value for launch in launches)
    assert all(launch.client_env["AIPERF_REQUIRED_SERVER_METRIC_PREFIX"] == "atom:" for launch in launches)


def test_main_snapshot_does_not_see_an_unmerged_entry():
    miss = inferencex_launches(_agentx(_GLM53, concurrencies=(8,)), _main())

    assert isinstance(miss, SourceMiss)
    assert miss.kind is SourceKind.INFERENCEX
    assert f"no entry serves {_GLM53}" in miss.reason


def test_pr4593_snapshot_serves_glm53_agentx_c8_with_golden_3_48():
    [c8] = _launches(_agentx(_GLM53, concurrencies=(8,)), _pr4593())

    assert c8.source.commit == "a1e8f9751644d3f3788a561c2f36b3bd8dccd4a8"
    assert c8.source.entry == "glm5.3-fp4-mi355x-sglang-agentic-mtp"
    assert (c8.topology.tp, c8.topology.ep, c8.conc, c8.exact) == (4, 4, 8, True)
    assert c8.kv_offloading == "dram"
    assert c8.golden.value == 3.48
    assert c8.golden.curve.path.endswith("glm-5.3-nvfp4__mtp__native__default-default.yaml")
    assert c8.env["SGLANG_SIMULATE_ACC_LEN"] == "3.48"


def test_a_cluster_runner_stands_for_its_board_and_a_point_serves_that_board_alone():
    points = {point.runner: point.board for point in every_point(_main().bundle)}
    assert points["cluster:mi355x-amds"] == "mi355x"
    assert points["cluster:mi325x-amd"] == "mi325x"
    assert points["cluster:mi300x-amd"] == "mi300x"

    [mi355x] = _launches(_fixed(board="mi355x", tp=8))
    assert mi355x.warnings == ()
    twin = inferencex_launches(_fixed(board="mi350x", tp=8), _main())
    assert twin == SourceMiss(SourceKind.INFERENCEX, f"no entry serves {_DSR1} with sglang on a mi350x")


def test_a_snapshot_without_the_point_selection_is_refused():
    snapshot = _pr4593()

    with pytest.raises(RecipeSourceError, match="records no selection"):
        inferencex_launches(_fixed(), snapshot)


def test_snapshot_round_trips_through_its_document():
    snapshot = _pr4593()

    assert InferencexSnapshot.from_document(json.loads(json.dumps(snapshot.to_document()))) == snapshot


def test_vllm_agentx_launch_serves_its_model_and_simulates_the_golden_acceptance():
    launches = _launches(
        _agentx("deepseek-ai/DeepSeek-V4.1-Flash", concurrencies=(1,), framework="vllm", board="mi300x")
    )

    for launch in launches:
        spec = json.loads(launch.args[launch.args.index("--speculative-config") + 1])
        assert launch.entrypoint == ("vllm", "serve")
        assert launch.stripped == ("--served-model-name",)
        assert (spec["rejection_sample_method"], spec["synthetic_acceptance_length"]) == ("synthetic", 3.51)
        assert launch.golden.value == 3.51


def test_a_launch_needing_a_router_frontend_is_not_reproduced():
    miss = inferencex_launches(_agentx("deepseek-ai/DeepSeek-V4.1-Flash", concurrencies=(64,)), _main())

    assert isinstance(miss, SourceMiss)
    assert "search-space[2]: it serves through the sglang-router frontend" in miss.reason
    assert "search-space[0]: it has no point at concurrency 64 or above" in miss.reason


_FULL_CORPUS = "semianalysis_cc_traces_weka_062126"


@pytest.mark.parametrize(
    ("model", "corpus"),
    [
        ("amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4", _FULL_CORPUS),
        ("zai-org/GLM-5.3", _FULL_CORPUS),
        ("org/a-model-inferencex-does-not-name", _FULL_CORPUS),
        (_DSR1, f"{_FULL_CORPUS}_256k"),
        ("Qwen/Qwen3.5-397B-A17B-FP8", f"{_FULL_CORPUS}_256k"),
        ("amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8", f"{_FULL_CORPUS}_256k"),
    ],
)
def test_only_the_families_inferencex_caps_replay_the_256k_corpus(model, corpus):
    assert agentx_trace(_main().bundle, (model,)) == corpus


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(("git", *args), cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.mark.upstream_sources
def test_the_capped_families_are_inferencex_clients_at_its_pin(tmp_path: Path) -> None:
    if subprocess.run(("git", "ls-remote", "--exit-code", INFERENCEX_REPO_URL, "HEAD"), capture_output=True).returncode:
        pytest.skip(f"{INFERENCEX_REPO_URL} is not reachable")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "fetch", "-q", "--depth=1", "--filter=blob:none", INFERENCEX_REPO_URL, INFERENCEX_CLIENT_COMMIT)
    source = _git(tmp_path, "show", f"FETCH_HEAD:{PROJECT}/infx/bench/agentic/traces.py")
    constants = {
        target.id: ast.literal_eval(statement.value)
        for statement in ast.parse(source).body
        if isinstance(statement, ast.Assign) and isinstance(statement.value, (ast.Constant, ast.Tuple))
        for target in statement.targets
        if isinstance(target, ast.Name)
    }

    assert constants["CAPPED_FAMILIES"] == inferencex._CAPPED_FAMILIES
    assert (constants["UNCAPPED"], constants["CAPPED"]) == (inferencex._UNCAPPED_TRACE, inferencex._CAPPED_TRACE)


def _with_entries(snapshot: InferencexSnapshot, **entries: dict) -> InferencexSnapshot:
    """``snapshot`` with ``entries`` added to its master config, each a copy of the first DeepSeek-R1 entry."""
    bundle = snapshot.bundle
    master = yaml.safe_load(bundle.text(MASTER))
    template = next(entry for entry in master.values() if entry["model"] == _DSR1)
    master.update({name: {**template, **changes} for name, changes in entries.items()})
    files = {**bundle.files, MASTER: yaml.safe_dump(master)}
    return replace(snapshot, bundle=RepoBundle(bundle.repo, bundle.commit, files))


@pytest.mark.parametrize("directory", ["DeepSeek-V4.1-Flash", "deepseek-v4.1-flash"])
def test_a_checkpoint_named_by_its_directory_takes_the_id_inferencex_names_it_by(directory):
    assert inferencex.inferencex_model_id(directory, _main().bundle) == "deepseek-ai/DeepSeek-V4.1-Flash"


@pytest.mark.parametrize("model", ["deepseek-ai/DeepSeek-V4.1-Flash", "a-checkpoint-inferencex-does-not-name"])
def test_a_hugging_face_id_or_a_directory_inferencex_does_not_name_takes_no_id(model):
    assert inferencex.inferencex_model_id(model, _main().bundle) is None


def test_a_directory_two_organisations_name_a_model_by_takes_no_id():
    snapshot = _with_entries(_main(), fork={"model": "someone/DeepSeek-R1-0528"})

    assert inferencex.inferencex_model_id("DeepSeek-R1-0528", snapshot.bundle) is None


def test_an_entry_of_another_model_that_cannot_be_placed_does_not_stop_this_one():
    snapshot = _with_entries(_main(), drifted={"model": "org/drifted", "runner": "cluster:nowhere"})

    assert _launches(_fixed(), snapshot)


def test_an_entry_of_the_model_that_cannot_be_placed_is_its_miss():
    snapshot = _with_entries(
        _main(),
        drifted={"model": "org/drifted", "runner": "cluster:nowhere"},
        shapeless={"model": "org/drifted", "scenarios": {"fixed-seq-len": [{"isl": 8192, "osl": 1024}]}},
    )

    miss = inferencex_launches(_fixed("org/drifted"), snapshot)

    assert isinstance(miss, SourceMiss)
    assert "drifted: InferenceX's config does not place it: runner cluster:nowhere is on 0 board labels" in miss.reason
    assert "shapeless: InferenceX's config does not place it" in miss.reason
