# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Resolving a base launch from recorded source snapshots: priority, point and topology choice, the golden layer,
the default table and the recipe image's framework version.

Every test runs with subprocesses and sockets refused, so resolving is shown to read the snapshot alone. The
snapshots are the source fixtures the other recipe tests read. The GLM-5.3 cookbook answer names a curve the main
InferenceX fixture carries; it stands for whatever ``golden_length`` records there.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import socket
import subprocess
from functools import cache
from pathlib import Path

import pytest

from hyperloom_common.checkout import checkout_of
from inference_suite.argv import argv_flag_occurrences
from inference_suite.contracts import (
    BaseLaunch,
    BaseLaunchError,
    LaunchQuery,
    Redacted,
    SourceKind,
    Topology,
    UpstreamRevision,
    UpstreamSource,
    VersionBasis,
    Workload,
)
from inference_suite.frameworks import Framework, framework_facts
from inference_suite.golden import golden_owned_settings
from inference_suite.pins import INFERENCEX_CLIENT_COMMIT, INFERENCEX_TOOL
from inference_suite.recipe.defaults import TABLE, TABLE_PATH, default_table
from inference_suite.recipe.golden_curve import GoldenLength, golden_requests
from inference_suite.recipe.image_version import recipe_image_facts, tag_version
from inference_suite.recipe.model import (
    InferencexSnapshot,
    RecipeSourceError,
    RepoBundle,
    SourceLaunch,
    TopologySpelling,
)
from inference_suite.recipe import resolve
from inference_suite.recipe.resolve import Miss, SourceSnapshot, UnreadSource, resolve_base
from inference_suite.recipe.sglang_cookbook import sglang_cookbook_launches
from inference_suite.recipe.user_file import UserFileError, parse_user_file
from inference_suite.recipe.vllm_recipes import VllmRecipesSnapshot, rendering_url
from inference_suite.tests.recorded import RECORDED

_FIXTURES = RECORDED
_FETCHED = 1_793_000_000
_RELEASES = {"sglang": "v0.5.23", "vllm": "v0.32.1", "atom": "v0.1.3"}
_DSR1 = "deepseek-ai/DeepSeek-R1-0528"
_GLM53_MXFP4 = "amd/GLM-5.3-Quark-MXFP4-AttnFP8"
_GLM53_FLASH_CURVE = "glm-5.3-flash__mtp__native__default-default"


@pytest.fixture(autouse=True)
def _no_io(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("resolving ran a subprocess or opened a connection")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _load(*parts: str) -> dict:
    return json.loads(gzip.decompress(_FIXTURES.joinpath(*parts).read_bytes()))


@cache
def _inferencex(commit: str) -> InferencexSnapshot:
    return InferencexSnapshot.from_document(_load("inferencex", f"{commit}.json.gz")["snapshot"])


@cache
def _snapshot(inferencex: str = "ce35bc935") -> SourceSnapshot:
    return SourceSnapshot(
        _inferencex(inferencex),
        _FETCHED,
        sglang_cookbook=RepoBundle.from_document(_load("sglang", "c843608d39.json.gz")),
        vllm_recipes=VllmRecipesSnapshot.from_document(_load("vllm_recipes", "20261106.json.gz")),
        atom_catalog=RepoBundle.from_document(_load("atom", "b90ae9990.json.gz")),
        latest_releases=_RELEASES,
    )


def _fixed(model: str = _DSR1, *, framework="sglang", board="mi355x", concurrencies=(64,), isl=8192, osl=1024, **kw):
    return LaunchQuery(model, framework, board, Workload.FIXED, tuple(concurrencies), isl=isl, osl=osl, **kw)


def _agentx(model: str, *, framework: str = "sglang", board: str = "mi355x", concurrencies=(8,), **kw) -> LaunchQuery:
    return LaunchQuery(model, framework, board, Workload.AGENTX, tuple(concurrencies), **kw)


def _base(query: LaunchQuery, snapshot: SourceSnapshot | None = None, gpus: int = 8) -> BaseLaunch:
    base = resolve_base(query, snapshot or _snapshot(), gpus=gpus)
    assert isinstance(base, BaseLaunch), base
    return base


def _miss(query: LaunchQuery, snapshot: SourceSnapshot | None = None, gpus: int = 8) -> Miss:
    miss = resolve_base(query, snapshot or _snapshot(), gpus=gpus)
    assert isinstance(miss, Miss), miss
    return miss


def _drafts(base: BaseLaunch) -> bool:
    return bool(golden_owned_settings(argv_flag_occurrences(base.args), base.env))


def test_inferencex_wins_and_its_base_round_trips_through_its_document():
    base = _base(_fixed())

    assert base.source.kind is SourceKind.INFERENCEX
    assert base.source.entry == "dsr1-fp8-mi355x-sglang"
    assert (base.topology, base.point.conc, base.point.exact) == (Topology(8), 64, True)
    assert (base.image.framework_version, base.image.version_basis) == ("0.5.22", VersionBasis.TAG)
    assert (base.client.tool, base.client.commit) == (INFERENCEX_TOOL, INFERENCEX_CLIENT_COMMIT)
    assert base.resolved_unix == _FETCHED
    assert "--served-model-name" in base.runner_owned.args
    assert "--enable-metrics" in base.runner_owned.args and "--enable-metrics" not in base.args
    assert "HIP_VISIBLE_DEVICES" in base.runner_owned.env
    assert (base.model.id, base.model.path) == (_fixed().model_id, None)
    assert BaseLaunch.from_document(json.loads(json.dumps(base.to_document()))) == base


def test_the_cookbook_serves_what_inferencex_does_not_and_names_the_miss():
    base = _base(_fixed(framework="vllm", isl=1024, osl=1024))

    assert base.source.kind is SourceKind.VLLM_RECIPES
    assert base.warnings[0].startswith("inferencex holds no launch: no entry serves deepseek-ai/DeepSeek-R1-0528")


def test_the_client_commit_is_the_pin_whatever_inferencex_main_is_at():
    query = _agentx(_GLM53_MXFP4)
    commits = {_inferencex(commit).bundle.commit for commit in ("ce35bc935", "a1e8f975")}
    clients = {_base(query, _snapshot(commit)).client.commit for commit in ("ce35bc935", "a1e8f975")}

    assert len(commits) == 2
    assert clients == {INFERENCEX_CLIENT_COMMIT}


def test_a_shell_user_file_wins_over_every_recipe():
    script = (
        b"export SGLANG_USE_AITER=1\nexport HF_TOKEN=$TOKEN\nexport HIP_VISIBLE_DEVICES=0,1,2,3\n"
        b"export HSA_VISIBLE_DEVICES=0\nexport GPU_DEVICE_ORDINAL=0\n"
        b"python3 -m sglang.launch_server --model-path /models/r1 --tp 4 --mem-fraction-static 0.7 --port 30000\n"
    )
    user_file = parse_user_file("launch.sh", script, framework="sglang")
    base = _base(_fixed(), dataclasses.replace(_snapshot(), user_file=user_file))

    assert base.source.kind is SourceKind.USER_FILE
    assert base.source.files == {"launch.sh": user_file.sha256}
    assert (base.args, base.env, base.topology) == (
        ("--tp", "4", "--mem-fraction-static", "0.7"),
        {"SGLANG_USE_AITER": "1"},
        Topology(4),
    )
    assert base.image.version_basis is VersionBasis.NOT_APPLICABLE
    assert {"--port", "HIP_VISIBLE_DEVICES", "HSA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"} <= set(base.stripped)
    assert base.warnings == ("launch.sh exports HF_TOKEN from shell variables; the base carries none of them",)


def test_a_shell_user_file_records_a_literal_credential_export_as_its_sha256_only():
    token = "hf_" + "x" * 34
    script = (f"export HF_TOKEN={token}\nexport FOO_TOKEN_LAYOUT=1\npython3 -m sglang.launch_server --tp 4\n").encode()
    user_file = parse_user_file("launch.sh", script, framework="sglang")
    base = _base(_fixed(), dataclasses.replace(_snapshot(), user_file=user_file))

    assert token not in json.dumps(base.to_document())
    assert base.env == {
        "HF_TOKEN": Redacted(hashlib.sha256(token.encode()).hexdigest()),
        "FOO_TOKEN_LAYOUT": "1",
    }
    assert any("HF_TOKEN" in warning and "host" in warning for warning in base.warnings)


def test_a_shell_user_file_records_a_token_id_or_a_signed_url_export_as_written():
    """A log masks a ``--*-token`` flag's argument and a URL's signature, but neither is a credential to refuse."""
    url = "https://bucket.example/w.safetensors?sig=abc123"
    gen_args = "--pad-token-id 0 --image-token 32000 --stop-token 2"
    script = f"export WEIGHTS_URL='{url}'\nexport GEN_ARGS='{gen_args}'\npython3 -m sglang.launch_server --tp 4\n"
    user_file = parse_user_file("launch.sh", script.encode(), framework="sglang")
    base = _base(_fixed(), dataclasses.replace(_snapshot(), user_file=user_file))

    assert base.env == {"WEIGHTS_URL": url, "GEN_ARGS": gen_args}


@pytest.mark.parametrize(
    ("framework", "launch", "flag"),
    [
        ("vllm", "vllm serve /models/m --tensor-parallel-size 4 --hf-token hf_secret", "--hf-token"),
        ("vllm", "vllm serve /models/m --tensor-parallel-size 4 --api-key=sk-secret", "--api-key"),
        ("vllm", "vllm serve /models/m --tensor-parallel-size 4 --api-key $VLLM_API_KEY", "--api-key"),
        ("sglang", "python3 -m sglang.launch_server --model-path /models/m --tp 4 --api-key sk-secret", "--api-key"),
    ],
)
def test_a_shell_user_file_passing_a_credential_flag_is_refused_before_the_base_records_it(framework, launch, flag):
    with pytest.raises(UserFileError, match=f"{flag}.*export") as refused:
        parse_user_file("launch.sh", f"{launch}\n".encode(), framework=framework)

    assert "secret" not in str(refused.value)


def test_a_shell_user_file_with_a_bare_hf_token_flag_records_it():
    user_file = parse_user_file(
        "launch.sh", b"vllm serve /models/m --tensor-parallel-size 8 --hf-token\n", framework="vllm"
    )
    base = _base(_fixed(framework="vllm"), dataclasses.replace(_snapshot(), user_file=user_file))

    assert "--hf-token" in base.args


def test_a_shell_user_file_setting_the_runner_owned_metrics_switch_is_refused():
    user_file = parse_user_file(
        "launch.sh", b"python3 -m sglang.launch_server --tp 4 --enable-metrics\n", framework="sglang"
    )

    with pytest.raises(BaseLaunchError, match="runner-owned --enable-metrics"):
        _base(_fixed(), dataclasses.replace(_snapshot(), user_file=user_file))


def test_a_frozen_base_as_user_file_keeps_its_digest_under_the_new_query():
    frozen = _base(_fixed())
    content = json.dumps(frozen.to_document()).encode()
    user_file = parse_user_file("base_launch.json", content, framework="sglang")
    query = _fixed(concurrencies=(4, 64))

    base = _base(query, dataclasses.replace(_snapshot(), user_file=user_file))

    assert base.digest() == frozen.digest()
    assert base.query == query
    assert base.source == frozen.source


def _frozen_user_file(frozen: BaseLaunch) -> SourceSnapshot:
    user_file = parse_user_file("base_launch.json", json.dumps(frozen.to_document()).encode(), framework="sglang")
    return dataclasses.replace(_snapshot(), user_file=user_file)


@pytest.mark.parametrize(
    ("query", "named"),
    [
        (_fixed("Qwen/Qwen3-8B"), "model 'deepseek-ai/DeepSeek-R1-0528', but the session asks for 'Qwen/Qwen3-8B'"),
        (_agentx(_DSR1), "workload 'fixed', but the session asks for 'agentx'"),
        (_fixed(board="mi300x"), "board 'mi355x', but the session asks for 'mi300x'"),
        (_fixed(framework="vllm"), "framework 'sglang', but the session asks for 'vllm'"),
    ],
)
def test_a_frozen_base_resolved_for_another_session_is_a_miss_naming_both_values(query, named):
    miss = _miss(query, _frozen_user_file(_base(_fixed())))

    assert miss.reasons() == (f"user_file: base_launch.json was resolved for {named}",)


def _directory_base() -> tuple[LaunchQuery, BaseLaunch]:
    query = _agentx("DeepSeek-V4.1-Flash", framework="vllm", board="mi300x", concurrencies=(1,))
    return query, _base(query, dataclasses.replace(_snapshot(), model_id="deepseek-ai/DeepSeek-V4.1-Flash"))


def test_a_frozen_base_resolved_for_a_checkpoint_directory_serves_that_directory():
    query, frozen = _directory_base()
    user_file = parse_user_file("base_launch.json", json.dumps(frozen.to_document()).encode(), framework="vllm")

    base = _base(query, dataclasses.replace(_snapshot(), user_file=user_file))

    assert base.digest() == frozen.digest()
    assert base.model.id == "deepseek-ai/DeepSeek-V4.1-Flash"


def test_a_frozen_base_resolved_for_an_org_repo_id_does_not_serve_a_directory_of_that_name():
    miss = _miss(_fixed("DeepSeek-R1-0528"), _frozen_user_file(_base(_fixed())))

    assert miss.reasons() == (
        "user_file: base_launch.json was resolved for model 'deepseek-ai/DeepSeek-R1-0528', "
        "but the session asks for 'DeepSeek-R1-0528'",
    )


_MI355X_CARD = {"gfx": "gfx950", "memory_mib": 294912}


def test_a_frozen_base_serves_another_board_whose_query_records_the_same_card():
    frozen = _base(_fixed(**_MI355X_CARD))

    rebound = _base(_fixed(board="mi350x", **_MI355X_CARD), _frozen_user_file(frozen))

    assert rebound.digest() == frozen.digest()
    assert rebound.query.board == "mi350x"


@pytest.mark.parametrize(
    ("frozen_card", "session_card"),
    [
        ({}, _MI355X_CARD),
        (_MI355X_CARD, {**_MI355X_CARD, "memory_mib": 262128}),
        (_MI355X_CARD, {**_MI355X_CARD, "gfx": "gfx942"}),
    ],
)
def test_a_frozen_base_refuses_another_board_unless_both_queries_record_the_same_card(frozen_card, session_card):
    frozen = _base(_fixed(**frozen_card))

    miss = _miss(_fixed(board="mi350x", **session_card), _frozen_user_file(frozen))

    assert miss.reasons() == (
        "user_file: base_launch.json was resolved for board 'mi355x', but the session asks for 'mi350x'",
    )


def test_a_shell_user_file_needing_more_gpus_than_the_session_sees_is_a_miss_naming_both():
    user_file = parse_user_file("launch.sh", b"python3 -m sglang.launch_server --tp 4\n", framework="sglang")

    miss = _miss(_fixed(), dataclasses.replace(_snapshot(), user_file=user_file), gpus=2)

    assert miss.reasons() == ("user_file: its launch needs 4 GPUs, more than the 2 here",)


def test_a_frozen_base_as_user_file_needing_more_gpus_than_the_session_sees_is_a_miss():
    frozen = _base(_fixed(), gpus=8)
    user_file = parse_user_file("base_launch.json", json.dumps(frozen.to_document()).encode(), framework="sglang")

    miss = _miss(_fixed(), dataclasses.replace(_snapshot(), user_file=user_file), gpus=frozen.cards - 1)

    assert miss.reasons() == (
        f"user_file: its launch needs {frozen.cards} GPUs, more than the {frozen.cards - 1} here",
    )


def test_fixed_never_runs_speculative_decoding():
    mtp_only = _base(_fixed("amd/DeepSeek-R1-0528-MXFP4", concurrencies=(4,)))
    assert mtp_only.source.kind is SourceKind.DEFAULT_TABLE
    assert "a fixed workload runs no speculative decoding" in mtp_only.warnings[0]

    for query in (_fixed(concurrencies=(4,)), _fixed(framework="atom", isl=1024, osl=1024)):
        base = _base(query)
        assert base.golden_al is None and not _drafts(base), base.source


def test_agentx_with_no_recipe_is_a_miss_naming_every_source():
    miss = _miss(_agentx("Qwen/Qwen3-8B"))

    assert [item.kind for item in miss.misses] == [SourceKind.INFERENCEX, SourceKind.SGLANG_COOKBOOK]
    assert miss.reasons()[0] == "inferencex: no entry serves Qwen/Qwen3-8B with sglang on a mi355x"


def test_an_atom_agentx_base_takes_its_forced_acceptance_as_the_golden_layer():
    base = _base(_agentx("Qwen/Qwen3.5-397B-A17B-FP8", framework="atom", concurrencies=(8,)), gpus=4)

    golden = base.golden_al
    assert (base.framework, base.source.kind) == ("atom", SourceKind.INFERENCEX)
    # ATOM streams "synthetic " for every token it forces, so the layer is not named for the draft's own text.
    assert (golden.value, golden.method, golden.token_mode) == (3.39, "spec-decode-acceptance-length", "synthetic-text")
    assert (golden.spec_method, golden.draft_length, golden.draft_model) == ("mtp", 3, None)
    assert golden.args == (
        "--method",
        "mtp",
        "--num-speculative-tokens",
        "3",
        "--spec-decode-acceptance-length",
        "3.39",
    )
    assert not _drafts(base)
    # The runner names the served model every round, as it does for sglang and vLLM.
    assert "--served-model-name" not in base.args


def test_agentx_on_atom_is_a_miss_not_a_default():
    miss = _miss(_agentx(_DSR1, framework="atom"))

    assert [item.kind for item in miss.misses] == [SourceKind.INFERENCEX, SourceKind.ATOM_CATALOG]


def test_one_point_serves_the_whole_sweep():
    base = _base(_fixed(concurrencies=(8, 48)))

    assert (base.point.conc, base.point.exact) == (64, False)
    assert any("no point at concurrency 48" in warning for warning in base.warnings)


def test_an_inferencex_base_records_every_concurrency_of_its_arm():
    concs = _base(_fixed()).point.source_concs

    assert 64 in concs and len(concs) > 1
    assert list(concs) == sorted(set(concs))
    assert _base(_fixed(concurrencies=(min(concs),))).point.source_concs == concs


def test_an_inferencex_base_records_the_launch_of_every_concurrency_of_its_arm_its_own_as_it_launches():
    base = _base(_fixed())
    launches = {launch.conc: launch for launch in base.point.source_launches}

    assert tuple(launches) == base.point.source_concs
    own = launches[base.point.conc]
    assert own.args == base.args and dict(own.env) == {k: v for k, v in base.env.items() if isinstance(v, str)}


def test_an_entry_listing_each_concurrency_as_its_own_row_records_them_as_one_arm():
    """GLM-5.3-Flash on MI300X names one override per concurrency; the rows that also offload KV are another arm."""
    base = _base(_agentx("zai-org/GLM-5.3-Flash", board="mi300x", concurrencies=(16,), tp=4, ep=4), gpus=4)
    launches = {launch.conc: launch for launch in base.point.source_launches}

    assert base.point.source_concs == (1, 2, 4, 8, 12, 16) and tuple(launches) == base.point.source_concs
    caps = {conc: _flag_value(launch.args, "--max-running-requests") for conc, launch in launches.items()}
    assert caps[1] != caps[16]
    assert [alternative.locator.rsplit(":", 1)[1] for alternative in base.point.alternatives] == [
        "override_tp4_ep4_c24_hicache"
    ]


def _flag_value(args: tuple[str, ...], flag: str) -> str:
    return args[args.index(flag) + 1]


def test_tp_ambiguity_takes_the_largest_tp_the_gpus_fit_and_records_the_rest():
    eight = _base(_fixed(), gpus=8)
    assert eight.topology == Topology(8)
    assert [alternative.topology for alternative in eight.point.alternatives] == [Topology(4)]
    assert eight.point.alternatives[0].locator.endswith("8k1k.yaml:zip_override_tp4_ep1[1]")
    assert any("holds other launches that fit: tp 4 ep 1" in warning for warning in eight.warnings)

    four = _base(_fixed(), gpus=4)
    assert (four.topology, four.point.alternatives) == (Topology(4), ())

    two = _base(_fixed(), gpus=2)
    assert two.source.kind is SourceKind.DEFAULT_TABLE
    assert "inferencex holds no launch: its launches need [4, 8] GPUs, more than the 2 here" in two.warnings


def _only_launch(monkeypatch, framework: str, args: tuple[str, ...]) -> None:
    """Every source of ``framework`` holds one launch, at tp 2, running ``args``."""
    launch = SourceLaunch(
        source=_base(_fixed()).source,
        framework=framework,
        entrypoint=framework_facts(Framework(framework)).server_command.entrypoint,
        topology=Topology(2),
        conc=64,
        exact=True,
        image=None,
        args=args,
        env={},
    )
    monkeypatch.setattr(resolve, "_readers", lambda _framework: (lambda query, snapshot: [launch],))


def test_a_launch_fits_the_machine_by_the_cards_each_data_parallel_replica_holds(monkeypatch):
    _only_launch(monkeypatch, "vllm", ("--tensor-parallel-size", "2", "--data-parallel-size", "2"))

    assert _base(_fixed(framework="vllm"), gpus=4).source.kind is SourceKind.INFERENCEX
    two = _base(_fixed(framework="vllm"), gpus=2)
    assert two.source.kind is SourceKind.DEFAULT_TABLE
    assert "inferencex holds no launch: its launches need [4] GPUs, more than the 2 here" in two.warnings


def test_dp_attention_replicas_share_the_tp_cards_when_the_launch_is_fitted(monkeypatch):
    args = ("--tp", "2", "--dp-size", "2", "--enable-dp-attention")
    _only_launch(monkeypatch, "sglang", args)

    assert _base(_fixed(), gpus=2).source.kind is SourceKind.INFERENCEX


def test_an_operator_tp_keeps_only_its_arm():
    base = _base(_fixed(tp=4))

    assert (base.topology, base.point.alternatives) == (Topology(4), ())


def test_an_arm_offloading_no_kv_cache_wins_at_the_same_tp():
    base = _base(_agentx("zai-org/GLM-5.2-FP8"))

    assert base.source.locator.endswith("agentic.yaml:override_tp8_c10")
    assert [alternative.locator.rpartition(":")[2] for alternative in base.point.alternatives] == [
        "override_tp8_c8_hicache"
    ]


@pytest.mark.parametrize("board", ["mi350x", "mi300x"])
def test_a_recipe_serves_only_the_board_it_was_tuned_on(board):
    assert _base(_agentx("zai-org/GLM-5.2-FP8")).source.kind is SourceKind.INFERENCEX

    miss = _miss(_agentx("zai-org/GLM-5.2-FP8", board=board))

    assert miss.reasons()[0] == f"inferencex: no entry serves zai-org/GLM-5.2-FP8 with sglang on a {board}"


def test_an_inferencex_golden_acceptance_becomes_the_golden_layer():
    base = _base(_agentx("amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8", concurrencies=(1,)))
    golden = base.golden_al

    assert (golden.value, golden.method, golden.token_mode) == (2.32, "match-expected", "real-draft-token")
    assert (golden.spec_method, golden.draft_length, golden.draft_model) == ("nextn", 3, None)
    assert "--speculative-algorithm" in golden.args and "--speculative-algorithm" not in base.args
    assert golden.env["SGLANG_SIMULATE_ACC_LEN"] == "2.32"
    assert not _drafts(base)


def test_a_vllm_golden_layer_takes_the_whole_speculative_config():
    base = _base(_agentx("deepseek-ai/DeepSeek-V4.1-Flash", framework="vllm", board="mi300x", concurrencies=(1,)))
    golden = base.golden_al

    assert golden.args[0] == "--speculative-config"
    assert json.loads(golden.args[1])["synthetic_acceptance_length"] == 3.51
    assert (golden.method, golden.spec_method, golden.draft_length) == ("synthetic", "dspark", 5)
    assert not _drafts(base)


def test_a_checkpoint_named_by_its_directory_resolves_under_the_id_its_sources_were_read_by():
    query = _agentx("DeepSeek-V4.1-Flash", framework="vllm", board="mi300x", concurrencies=(1,))
    snapshot = dataclasses.replace(_snapshot(), model_id="deepseek-ai/DeepSeek-V4.1-Flash")

    base = _base(query, snapshot)

    assert base.model.id == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert base.query == query
    assert base.source.kind is SourceKind.INFERENCEX
    assert base.golden_al is not None


def _glm53_snapshot(answer: GoldenLength) -> SourceSnapshot:
    snapshot = _snapshot()
    query = _agentx(_GLM53_MXFP4)
    launches = sglang_cookbook_launches(query, snapshot.sglang_cookbook)
    (request,) = golden_requests(query, launches, snapshot.inferencex.bundle, "zai-org/GLM-5.3")
    return dataclasses.replace(snapshot, base_model="zai-org/GLM-5.3", golden_lengths={request.key: answer})


def test_a_cookbook_agentx_launch_takes_its_golden_from_the_recorded_answer():
    base = _base(_agentx(_GLM53_MXFP4), _glm53_snapshot(GoldenLength(3.48, curve=_GLM53_FLASH_CURVE)))

    assert base.source.kind is SourceKind.SGLANG_COOKBOOK
    assert (base.golden_al.value, base.golden_al.spec_method, base.golden_al.draft_length) == (3.48, "eagle", 5)
    assert base.golden_al.curve.path.endswith(f"{_GLM53_FLASH_CURVE}.yaml")
    assert base.golden_al.env["SGLANG_SIMULATE_ACC_LEN"] == "3.48"
    assert not _drafts(base)


def test_a_cookbook_agentx_launch_with_no_curve_runs_with_real_acceptance_and_says_why():
    base = _base(_agentx(_GLM53_MXFP4), _glm53_snapshot(GoldenLength(None, error="no committed curve")))

    assert base.golden_al is None
    assert _drafts(base)
    assert "the launch runs with no golden acceptance: InferenceX has no golden curve for it" in base.warnings[-1]


def test_inferencex_at_the_unmerged_entry_wins_over_the_cookbook():
    base = _base(_agentx(_GLM53_MXFP4), _snapshot("a1e8f975"))

    assert (base.source.kind, base.source.entry) == (SourceKind.INFERENCEX, "glm5.3-fp4-mi355x-sglang-agentic-mtp")
    assert base.golden_al.value == 3.48


@pytest.mark.parametrize(
    ("query", "snapshot", "corpus"),
    [
        (_agentx("amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8", concurrencies=(1,)), None, "_256k"),
        (_agentx(_GLM53_MXFP4), _snapshot("a1e8f975"), ""),
        (_agentx("deepseek-ai/DeepSeek-V4.1-Flash", framework="vllm", board="mi300x", concurrencies=(1,)), None, ""),
    ],
)
def test_an_agentx_base_names_the_corpus_inferencex_replays_for_its_model_family(query, snapshot, corpus):
    base = _base(query, snapshot)

    assert base.client.env["WEKA_LOADER_OVERRIDE"] == f"semianalysis_cc_traces_weka_062126{corpus}"


def test_a_cookbook_agentx_base_names_the_corpus_of_its_base_models_family():
    base = _base(_agentx(_GLM53_MXFP4), _glm53_snapshot(GoldenLength(3.48, curve=_GLM53_FLASH_CURVE)))

    assert base.source.kind is SourceKind.SGLANG_COOKBOOK
    assert base.client.env["WEKA_LOADER_OVERRIDE"] == "semianalysis_cc_traces_weka_062126"


_SHELL = b"python3 -m sglang.launch_server --tp-size 8\n"


@pytest.mark.parametrize(
    ("model", "corpus"),
    [("amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8", "_256k"), (_GLM53_MXFP4, "")],
)
def test_a_shell_user_file_agentx_base_names_the_corpus_inferencex_replays_for_its_model_family(model, corpus):
    user_file = parse_user_file("launch.sh", _SHELL, framework="sglang")
    snapshot = SourceSnapshot(_inferencex("a1e8f975"), _FETCHED, user_file=user_file)

    base = _base(_agentx(model), snapshot)

    assert base.source.kind is SourceKind.USER_FILE
    assert base.client.env == {"WEKA_LOADER_OVERRIDE": f"semianalysis_cc_traces_weka_062126{corpus}"}


def test_a_shell_user_file_agentx_query_whose_inferencex_could_not_be_read_is_a_miss_naming_it():
    user_file = parse_user_file("launch.sh", _SHELL, framework="sglang")
    snapshot = dataclasses.replace(_no_inferencex_snapshot(), user_file=user_file)

    miss = _miss(_agentx(_GLM53_MXFP4), snapshot)

    assert miss.reasons() == ("InferenceX could not be read: git clone exited 128: could not resolve host",)


def test_a_fixed_base_names_no_corpus():
    assert "WEKA_LOADER_OVERRIDE" not in _base(_fixed()).client.env


def test_a_recipe_image_without_a_version_assumes_the_latest_release():
    kimi = _base(_agentx("moonshotai/Kimi-K3.1-Pro", concurrencies=(32,)))
    assert (kimi.image.version_basis, kimi.image.framework_version) == (VersionBasis.ASSUMED_LATEST, "0.5.23")
    assert kimi.image.assumed_release == "v0.5.23"

    without_release = dataclasses.replace(_snapshot(), latest_releases={})
    with pytest.raises(RecipeSourceError, match="records no release version"):
        resolve_base(_agentx("moonshotai/Kimi-K3.1-Pro", concurrencies=(32,)), without_release, gpus=8)


@pytest.mark.parametrize(
    ("image", "version"),
    [
        ("lmsysorg/sglang:v0.5.22-rocm720-mi35x@sha256:" + "0" * 64, "0.5.22"),
        ("lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260929", "0.5.20"),
        ("vllm/vllm-openai-rocm:v0.32.0", "0.32.0"),
        ("rocm/sgl-dev:v0.5.9.post1-rocm700", "0.5.9.post1"),
        ("registry:5000/vllm:v1.2.3.4", None),
        ("vllm/vllm-openai-rocm:nightly-" + "a" * 40, None),
        ("lmsysorg/sglang:dev-kimi-k31-pro-mi35x", None),
        ("rocm/atom:rocm7.2_atom20260511", None),
        ("vllm/vllm-openai:latest", None),
        (None, None),
    ],
)
def test_the_tag_names_the_recipe_framework_version(image, version):
    assert tag_version(image) == version


def test_an_unversioned_image_needs_a_release_that_names_a_version():
    assert recipe_image_facts("x/y:latest", "v0.32.1").framework_version == "0.32.1"
    with pytest.raises(RecipeSourceError):
        recipe_image_facts("x/y:latest", "nightly")


_ROWS = [
    ("sglang", {"gfx942"}, "--trust-remote-code --mem-fraction-static 0.8",
     {"SGLANG_USE_AITER": "1", "SGLANG_AITER_MLA_PERSIST": "1"}),
    ("sglang", {"gfx950"}, "--trust-remote-code --mem-fraction-static 0.8",
     {"SGLANG_USE_AITER": "1"}),
    ("sglang", {"gfx1151"},
     "--trust-remote-code --mem-fraction-static 0.5 --attention-backend triton --disable-decode-cuda-graph --disable-prefill-cuda-graph",
     {"SGLANG_USE_AITER": "0"}),
    ("sglang", {"gfx1100", "gfx1201"},
     "--trust-remote-code --mem-fraction-static 0.9 --attention-backend triton",
     {"SGLANG_USE_AITER": "0"}),
    ("sglang", set(), "--trust-remote-code", {}),
    ("vllm", {"gfx942", "gfx950"}, "--trust-remote-code --gpu-memory-utilization 0.95",
     {"VLLM_ROCM_USE_AITER": "1"}),
    ("vllm", {"gfx1201"}, "--trust-remote-code --gpu-memory-utilization 0.9 --attention-backend ROCM_AITER_UNIFIED_ATTN",
     {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_RMSNORM": "0", "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE"}),
    ("vllm", {"gfx1100", "gfx1151"}, "--trust-remote-code --gpu-memory-utilization 0.95 --attention-backend ROCM_AITER_UNIFIED_ATTN",
     {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_RMSNORM": "0", "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE"}),
    ("vllm", set(), "--trust-remote-code", {}),
    ("atom", {"gfx942", "gfx950"}, "--trust-remote-code", {}),
    ("atom", set(), "--trust-remote-code", {}),
]  # fmt: skip


def test_each_default_row_carries_its_launch():
    rows = default_table().rows

    assert [(row.framework, set(row.gfx), " ".join(row.args), dict(row.env)) for row in rows] == _ROWS


@pytest.mark.parametrize("framework", ["sglang", "vllm", "atom"])
def test_each_framework_has_one_fallback_row_naming_no_architecture(framework):
    fallbacks = [row for row in default_table().rows if row.framework == framework and not row.gfx]

    assert [(row.args, dict(row.env)) for row in fallbacks] == [(("--trust-remote-code",), {})]
    assert default_table().row(framework, "gfx9999") == fallbacks[0]
    assert default_table().row(framework, None) == fallbacks[0]


def test_the_default_table_leaves_dual_chunk_attention_and_the_moe_runner_to_the_host():
    for row in default_table().rows:
        assert not any("dual" in token or "moe-runner" in token for token in row.args), row
        assert not any("DUAL_CHUNK" in name or "MOE" in name for name in row.env), row


def test_the_default_tables_recorded_path_is_the_tables_place_in_the_checkout():
    # TABLE_PATH is written out, and a default-table base records it as its source. No code looks the table up
    # by it, so only this holds it to the file when the package's folder moves.
    package = Path(__file__).resolve().parents[1]
    table = package / "recipe" / TABLE

    assert table.is_file()
    assert table.relative_to(checkout_of(package)).as_posix() == TABLE_PATH


def test_a_fixed_query_no_recipe_serves_runs_the_default_row_with_its_topology():
    base = _base(_fixed("Qwen/Qwen3-8B", framework="vllm", isl=1024, osl=1024, tp=2, ep=2, gfx="gfx950"))

    assert (base.source.kind, base.source.path) == (SourceKind.DEFAULT_TABLE, TABLE_PATH)
    assert base.args == (
        *("--trust-remote-code", "--gpu-memory-utilization", "0.95"),
        *("--tensor-parallel-size", "2", "--enable-expert-parallel"),
    )
    assert base.env == {"VLLM_ROCM_USE_AITER": "1"}
    assert base.image.version_basis is VersionBasis.NOT_APPLICABLE
    assert base.warnings[-1] == "no recipe serves Qwen/Qwen3-8B; the default vllm launch for gfx950 runs it"


def test_a_fixed_query_no_recipe_at_a_pinned_inferencex_serves_is_a_miss_naming_each_source():
    query = _fixed("Qwen/Qwen3-8B", framework="vllm", isl=1024, osl=1024, tp=2, ep=2)
    pin = "8a76a78e410a412b74c43ebcb969a1bd2fa7549f"
    unpinned_misses = _base(query).source

    miss = _miss(query, dataclasses.replace(_snapshot(), inferencex_pin=pin))

    assert unpinned_misses.kind is SourceKind.DEFAULT_TABLE
    assert [reason.partition(":")[0] for reason in miss.reasons()] == ["inferencex", "vllm_recipes", "default_table"]
    assert miss.reasons()[-1] == f"default_table: not taken while InferenceX is pinned at commit {pin}"


@pytest.mark.parametrize(
    ("framework", "gfx", "tp_flag", "why"),
    [
        (
            "atom",
            "gfx1100",
            "-tp",
            "the default table has no atom launch tuned for gfx1100, so its fallback launch runs it",
        ),
        (
            "sglang",
            None,
            "--tensor-parallel-size",
            "the GPU's architecture is unknown, so the sglang fallback launch, tuned for none, runs it",
        ),
    ],
)
def test_an_architecture_the_table_names_no_row_for_runs_the_fallback_row_and_says_so(framework, gfx, tp_flag, why):
    base = _base(_fixed("Qwen/Qwen3-8B", framework=framework, board="w7900", isl=1024, osl=1024, gfx=gfx))

    assert base.source.kind is SourceKind.DEFAULT_TABLE
    assert base.args == ("--trust-remote-code", tp_flag, "1")
    assert base.env == {}
    assert base.warnings[-1] == f"no recipe serves Qwen/Qwen3-8B; {why}"


def test_no_default_row_or_no_topology_is_a_miss():
    no_row = _miss(_fixed("Qwen/Qwen3-8B", framework="xdit", isl=1024, osl=1024, gfx="gfx950"))
    assert no_row.reasons()[-1] == "default_table: it has no xdit row"

    split_experts = _miss(_fixed("Qwen/Qwen3-8B", framework="vllm", isl=1024, osl=1024, tp=4, ep=2))
    assert "its experts span all 4 TP ranks, so it runs no ep 2" in split_experts.reasons()[-1]


def test_a_default_row_needing_more_gpus_than_the_session_sees_is_a_miss_after_the_recipe_misses():
    miss = _miss(_fixed("Qwen/Qwen3-8B", framework="vllm", isl=1024, osl=1024, tp=4), gpus=2)

    assert len(miss.reasons()) > 1
    assert miss.reasons()[-1] == "default_table: its launch needs 4 GPUs, more than the 2 here"


def _unread_snapshot() -> SourceSnapshot:
    return SourceSnapshot(
        _inferencex("ce35bc935"),
        _FETCHED,
        unread=UnreadSource("the sglang cookbook", "git clone exited 128: could not resolve host"),
    )


def test_a_fixed_query_whose_source_could_not_be_read_runs_the_default_row_and_records_why():
    base = _base(_fixed(tp=8, gfx="gfx950"), _unread_snapshot())

    assert (base.source.kind, base.source.path) == (SourceKind.DEFAULT_TABLE, TABLE_PATH)
    assert base.client.commit == INFERENCEX_CLIENT_COMMIT
    assert base.warnings == (
        "the sglang cookbook could not be read, so no recipe was consulted (git clone exited 128: could not resolve "
        "host); the default sglang launch for gfx950 runs it",
    )
    assert BaseLaunch.from_document(json.loads(json.dumps(base.to_document()))).warnings == base.warnings


def test_an_agentx_query_whose_source_could_not_be_read_is_a_miss_naming_it():
    miss = _miss(_agentx("zai-org/GLM-5.3-FP8"), _unread_snapshot())

    assert miss.reasons() == ("the sglang cookbook could not be read: git clone exited 128: could not resolve host",)


def _no_inferencex_snapshot() -> SourceSnapshot:
    return SourceSnapshot(
        None, _FETCHED, unread=UnreadSource("InferenceX", "git clone exited 128: could not resolve host")
    )


def test_a_fixed_query_whose_inferencex_could_not_be_read_runs_the_default_row_with_the_pinned_client():
    base = _base(_fixed(tp=8), _no_inferencex_snapshot())

    assert base.source.kind is SourceKind.DEFAULT_TABLE
    assert (base.client.tool, base.client.commit) == (INFERENCEX_TOOL, INFERENCEX_CLIENT_COMMIT)
    assert base.warnings[-1].startswith("InferenceX could not be read, so no recipe was consulted")
    assert BaseLaunch.from_document(json.loads(json.dumps(base.to_document()))) == base


def test_an_agentx_query_whose_inferencex_could_not_be_read_is_a_miss_naming_it():
    miss = _miss(_agentx("zai-org/GLM-5.3-FP8"), _no_inferencex_snapshot())

    assert miss.reasons() == ("InferenceX could not be read: git clone exited 128: could not resolve host",)


def test_a_user_file_is_the_base_with_the_pinned_client_and_no_source_read():
    user_file = parse_user_file("launch.sh", b"python3 -m sglang.launch_server --tp-size 8\n", framework="sglang")
    base = _base(_fixed(), SourceSnapshot(None, _FETCHED, user_file=user_file))

    assert (base.source.kind, base.client.commit) == (SourceKind.USER_FILE, INFERENCEX_CLIENT_COMMIT)


def test_a_user_file_is_the_base_whatever_source_could_not_be_read():
    user_file = parse_user_file("launch.sh", b"python3 -m sglang.launch_server --tp-size 8\n", framework="sglang")
    snapshot = dataclasses.replace(_unread_snapshot(), user_file=user_file)

    assert _base(_fixed(), snapshot).source.kind is SourceKind.USER_FILE


@pytest.mark.parametrize(
    ("framework", "args", "topology"),
    [
        (Framework.SGLANG, ("--tp-size", "4", "--ep-size", "2"), Topology(4, 2)),
        (Framework.VLLM, ("-tp", "4", "--data-parallel-size", "2", "--enable-expert-parallel"), Topology(4, 8)),
        (Framework.VLLM, ("-tp", "4", "-ep"), Topology(4, 4)),
        (Framework.ATOM, ("-tp", "8", "--enable-expert-parallel"), Topology(8, 8)),
        (Framework.VLLM, ("--max-num-seqs", "8"), Topology(1, 1)),
    ],
)
def test_each_framework_reads_its_topology_spellings(framework, args, topology):
    assert TopologySpelling.of(framework).read(args) == topology


def test_a_snapshot_missing_the_framework_cookbook_is_refused():
    with pytest.raises(RecipeSourceError, match="carries no vLLM recipes"):
        resolve_base(
            _fixed(framework="vllm", isl=1024, osl=1024),
            dataclasses.replace(_snapshot(), vllm_recipes=None),
            gpus=8,
        )


def test_vllm_short_expert_parallel_reads_the_same_topology_from_a_recipe_and_the_default_table():
    url = rendering_url(_DSR1, "mi355x", "baseline")
    responses = dict(_snapshot().vllm_recipes.responses)
    rendered = json.loads(responses[url].body)
    rendered["argv"] = [*rendered["argv"][:3], "-tp", "4", "-ep"]
    responses[url] = dataclasses.replace(responses[url], body=json.dumps(rendered))
    recipe = _base(
        _fixed(framework="vllm", isl=1024, osl=1024),
        dataclasses.replace(_snapshot(), vllm_recipes=VllmRecipesSnapshot(responses)),
    )
    default = _base(_fixed("Qwen/Qwen3-8B", framework="vllm", isl=1024, osl=1024, tp=4, ep=4))

    assert (recipe.source.kind, default.source.kind) == (SourceKind.VLLM_RECIPES, SourceKind.DEFAULT_TABLE)
    for base in (recipe, default):
        assert base.topology == TopologySpelling.of(Framework.VLLM).read(base.args) == Topology(4, 4)


def test_a_base_records_the_revision_each_source_was_read_at():
    model_card = UpstreamRevision(
        UpstreamSource.HF_MODEL, "https://huggingface.co/api/models/zai-org/GLM-5.3", "d" * 40
    )
    snapshot = dataclasses.replace(_snapshot(), model_revision=model_card)

    upstream = _base(_fixed(), snapshot).upstream

    by_source = {(revision.source, revision.location): revision.revision for revision in upstream}
    for source, bundle in (
        (UpstreamSource.INFERENCEX, snapshot.inferencex.bundle),
        (UpstreamSource.SGLANG_COOKBOOK, snapshot.sglang_cookbook),
        (UpstreamSource.ATOM_CATALOG, snapshot.atom_catalog),
    ):
        assert by_source[(source, bundle.repo)] == bundle.commit
    assert model_card in upstream
    responses = snapshot.vllm_recipes.responses
    assert {
        location: revision
        for (source, location), revision in by_source.items()
        if source is UpstreamSource.VLLM_RECIPES
    } == {url: response.provenance().response_sha256 for url, response in responses.items()}


def test_a_frozen_base_keeps_the_revisions_it_was_resolved_at():
    frozen = dataclasses.replace(_base(_fixed()), upstream=_base(_fixed()).upstream[:1])

    assert _base(_fixed(), _frozen_user_file(frozen)).upstream == frozen.upstream


def test_a_llama_server_script_is_a_llamacpp_base_on_one_replica():
    script = (
        b"export GGML_CUDA_GRAPH_OPT=1\n"
        b"/opt/llama.cpp/bin/llama-server -m /models/q/q8.gguf -ngl 99 -fa on -c 16384 -np 4 "
        b"--host 0.0.0.0 --port 8080 --alias qwen --jinja > server.log 2>&1 &\n"
    )
    user_file = parse_user_file("launch.sh", script, framework="llamacpp")
    base = _base(_fixed(framework="llamacpp", tp=1), dataclasses.replace(_snapshot(), user_file=user_file), gpus=1)

    assert base.entrypoint == ("llama-server",)
    assert base.args == ("-ngl", "99", "-fa", "on", "-c", "16384", "-np", "4", "--jinja")
    assert base.topology == Topology(1)
    assert {"--host", "--port", "--alias"} <= set(base.stripped)
