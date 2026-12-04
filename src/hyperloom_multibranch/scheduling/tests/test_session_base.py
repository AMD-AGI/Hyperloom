# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session freezes the base launch its tests run on once, resolved as ``hyperloom optimize`` resolves it, and a
resumed session keeps the one it froze; the operator's ``--reference-script`` is the base, a base launch record frozen
without reading any recipe source. The operator's ``--server-args`` and ``--extra-env`` are laid over the base before
it is frozen. The component agents are served the frozen base unless given a launch file."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pytest

from hyperloom.inference_optimizer.cli import base_launch as cli_base_launch
from hyperloom.measure.tests.bundle_factory import base_launch
from hyperloom.inference_optimizer.framework_paths import OPERATOR_SCRIPTS_DIR_ENV
from hyperloom.inference_optimizer.session.base_launch import write_base_launch
from hyperloom.orchestrator.state.base_launch import FrozenBase, freeze_base, frozen_base
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from hyperloom_multibranch.scheduling.session_base import freeze_session_base, served_launch
from hyperloom_multibranch.scheduling.settings import (
    InferenceXShape,
    KernelOptimizer,
    OperatorLaunch,
    ScriptableShape,
    Workload,
)
from hyperloom_multibranch.specialist.component_agent import read_launch
from hyperloom_multibranch.tests.base_records import MODEL_ID, base_record, write_record
from inference_suite import InferencexCommitRefused, SourceSnapshot
from inference_suite.contracts import BaseLaunch, LaunchModel, Redacted, SourceKind
from inference_suite.contracts import Workload as LaunchWorkload
from inference_suite.recipe import sources
from inference_suite.recipe.resolve import UnreadSource

WORKLOAD = Workload(
    "/models/Llama-3.1-8B-Instruct", "sglang", 2, 16, "fp8", "mi355x", KernelOptimizer.FORGE, InferenceXShape(1024, 512)
)
AGENTX = replace(WORKLOAD, inferencex=None, ep=2)
#: The AgentX workload the record of :func:`base_record` serves.
RECORDED = Workload(MODEL_ID, "vllm", 2, 8, "fp8", "mi355x", KernelOptimizer.FORGE, None)


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, object]]:
    """Every ``(query, user_file)`` the sources were read for; they answer offline, so only the default table and the
    operator's file serve."""

    calls: list[tuple[object, object]] = []

    def fetch(query: object, *, user_file: object = None, inferencex_commit: str = "") -> SourceSnapshot:
        calls.append((query, user_file))
        return SourceSnapshot(None, 1_793_000_000, user_file=user_file, unread=UnreadSource("InferenceX", "offline"))

    monkeypatch.setattr(cli_base_launch, "fetch_sources", fetch)
    return calls


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """InferenceX cannot be read, as on a host without egress."""

    def unread(*_: object) -> NoReturn:
        raise AssertionError("a recipe source was read")

    monkeypatch.setattr(sources, "_inferencex", unread)


def test_a_fresh_session_freezes_the_base_resolved_for_its_workload_in_the_toolbox_directory(
    tmp_path: Path, asked: list
) -> None:
    freeze_session_base(tmp_path, WORKLOAD, "")

    [(query, user_file)] = asked
    assert user_file is None
    assert (query.model_id, query.framework, query.board, query.workload) == (
        "Llama-3.1-8B-Instruct",
        "sglang",
        "mi355x",
        LaunchWorkload.FIXED,
    )
    assert (query.tp, query.ep, query.isl, query.osl, query.concurrencies) == (2, 1, 1024, 512, (16,))
    frozen = frozen_base(tmp_path)
    assert frozen is not None and frozen.launch.query == query
    assert frozen.launch.model.path == WORKLOAD.model and frozen.launch.topology.tp == WORKLOAD.tp


def test_an_inferencex_session_at_an_ep_freezes_a_base_whose_server_runs_that_ep(tmp_path: Path, asked: list) -> None:
    freeze_session_base(tmp_path, replace(WORKLOAD, ep=2), "")

    [(query, _)] = asked
    assert (query.workload, query.tp, query.ep) == (LaunchWorkload.FIXED, 2, 2)
    frozen = frozen_base(tmp_path)
    assert frozen is not None and frozen.launch.topology.ep == 2
    assert "--ep-size 2" in " ".join(frozen.launch.args)


def test_a_hub_id_the_model_base_resolves_is_asked_for_by_that_id_and_served_from_the_directory(
    tmp_path: Path, asked: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "models" / "Llama-3.1-8B-Instruct").mkdir(parents=True)
    monkeypatch.setenv("HL_MODEL_BASE", str(tmp_path / "models"))

    freeze_session_base(tmp_path / "toolbox", replace(WORKLOAD, model="meta-llama/Llama-3.1-8B-Instruct"), "")

    assert asked[0][0].model_id == "meta-llama/Llama-3.1-8B-Instruct"
    frozen = frozen_base(tmp_path / "toolbox")
    assert frozen is not None and frozen.launch.model.path == str(tmp_path / "models" / "Llama-3.1-8B-Instruct")


def test_a_resumed_session_keeps_the_base_it_froze_and_reads_no_source(tmp_path: Path, asked: list) -> None:
    kept = freeze_base(tmp_path, base_launch())

    freeze_session_base(tmp_path, replace(WORKLOAD, tp=8), "")

    assert asked == [] and frozen_base(tmp_path) == kept


def test_a_session_whose_frozen_base_was_changed_after_it_froze_is_refused(tmp_path: Path, asked: list) -> None:
    freeze_base(tmp_path / "replaced", base_launch())
    write_base_launch(tmp_path / "replaced", dataclasses.replace(base_launch(), args=("--edited",)))
    frozen = freeze_base(tmp_path / "edited", base_launch())
    frozen.path.write_text(json.dumps({**base_launch().to_document(), "args": ["--edited"]}))

    with pytest.raises(PeersUnavailable, match="frozen base launch cannot be read: .*changed after it was frozen"):
        freeze_session_base(tmp_path / "replaced", WORKLOAD, "")
    with pytest.raises(PeersUnavailable, match="frozen base launch cannot be read: base_digest_mismatch"):
        freeze_session_base(tmp_path / "edited", WORKLOAD, "")
    assert asked == []


def test_an_agentx_session_no_source_serves_is_refused_and_freezes_nothing(tmp_path: Path, asked: list) -> None:
    with pytest.raises(PeersUnavailable, match="no source serves this session's base launch"):
        freeze_session_base(tmp_path, AGENTX, "")

    [(query, _)] = asked
    assert (query.workload, query.tp, query.ep, query.isl, query.concurrencies) == (
        LaunchWorkload.AGENTX,
        2,
        2,
        None,
        (16,),
    )
    assert frozen_base(tmp_path) is None


def _record_for(workload: Workload) -> BaseLaunch:
    """:func:`base_launch` as resolved for ``workload``'s checkpoint, which records no hub id and so is asked for by
    its directory name."""
    return dataclasses.replace(base_launch(), model=LaunchModel(Path(workload.model).name))


def test_a_reference_script_record_is_the_base_and_no_source_is_asked(tmp_path: Path, asked: list) -> None:
    workload = replace(WORKLOAD, tp=1)
    recorded = _record_for(workload)
    record = tmp_path / "record.json"
    record.write_text(json.dumps(recorded.to_document()))

    freeze_session_base(tmp_path / "toolbox", workload, str(record))

    [(_, user_file)] = asked
    assert user_file.location == str(record)
    frozen = frozen_base(tmp_path / "toolbox")
    assert frozen is not None
    assert dataclasses.replace(frozen.launch, query=recorded.query) == dataclasses.replace(
        recorded, model=dataclasses.replace(recorded.model, path=workload.model)
    )


def test_a_reference_script_record_resolved_for_another_model_is_refused(tmp_path: Path, asked: list) -> None:
    record = tmp_path / "record.json"
    record.write_text(json.dumps(base_launch().to_document()))

    with pytest.raises(PeersUnavailable, match="resolved for model 'meta-llama/Llama-3.1-8B-Instruct'"):
        freeze_session_base(tmp_path / "toolbox", replace(WORKLOAD, tp=1), str(record))
    assert frozen_base(tmp_path / "toolbox") is None


def test_a_reference_script_shell_launch_is_the_base_of_a_fixed_session(tmp_path: Path, offline: None) -> None:
    script = tmp_path / "launch.sh"
    script.write_text("python3 -m sglang.launch_server --model-path /models/llama --tp 2 --mem-fraction-static 0.7\n")

    frozen = freeze_session_base(tmp_path / "toolbox", WORKLOAD, str(script))

    assert frozen.launch.source.kind is SourceKind.USER_FILE and frozen.launch.source.path == str(script)
    assert "--mem-fraction-static" in frozen.launch.args and frozen.launch.topology.tp == WORKLOAD.tp


def test_a_base_on_another_topology_than_the_workloads_is_refused(tmp_path: Path, asked: list) -> None:
    record = tmp_path / "record.json"
    record.write_text(json.dumps(_record_for(WORKLOAD).to_document()))

    with pytest.raises(PeersUnavailable, match="the query asks for tp 2, the launch runs 1"):
        freeze_session_base(tmp_path / "toolbox", WORKLOAD, str(record))
    assert frozen_base(tmp_path / "toolbox") is None


def test_a_record_is_frozen_as_the_base_without_a_source_and_a_component_agent_is_served_the_frozen_base(
    tmp_path: Path, offline: None
) -> None:
    record = write_record(tmp_path / "base_launch.json")

    frozen = freeze_session_base(tmp_path / "toolbox", RECORDED, str(record))

    assert (frozen.launch.args, frozen.launch.golden_al) == (base_record().args, base_record().golden_al)
    assert served_launch(frozen, "") == str(frozen.path)
    assert read_launch(frozen.path).digest == frozen.launch.digest()


def test_a_resumed_session_keeps_its_base_and_serves_it(tmp_path: Path, offline: None) -> None:
    toolbox = tmp_path / "toolbox"
    first = freeze_session_base(toolbox, RECORDED, str(write_record(tmp_path / "first.json")))
    other = write_record(tmp_path / "other.json", base_record(env={"VLLM_ROCM_USE_AITER": "0"}))

    resumed = freeze_session_base(toolbox, RECORDED, str(other))

    assert resumed.launch == first.launch
    assert served_launch(resumed, "") == str(first.path)


def test_a_component_agent_launch_file_is_served_in_place_of_the_frozen_base(tmp_path: Path) -> None:
    launch = tmp_path / "launch.json"
    launch.write_text(json.dumps({"server_flags": "--max-num-seqs 64", "server_env": {}}), encoding="utf-8")
    frozen = FrozenBase(tmp_path / "toolbox" / "base_launch.json", base_record())

    assert served_launch(frozen, str(launch)) == str(launch)
    assert served_launch(frozen, "") == str(frozen.path)


OPERATOR = OperatorLaunch("--mem-fraction-static 0.5 --kv-cache-dtype fp8_e4m3", {"SGLANG_USE_AITER": "0"})


def test_the_operators_launch_is_frozen_into_the_base_its_flag_in_place_of_the_bases_own(
    tmp_path: Path, offline: None
) -> None:
    script = tmp_path / "launch.sh"
    script.write_text(
        "export SGLANG_USE_AITER=1\n"
        "python3 -m sglang.launch_server --model-path /models/llama --tp 2 --mem-fraction-static 0.7\n"
    )
    plain = freeze_session_base(tmp_path / "plain", WORKLOAD, str(script))

    frozen = freeze_session_base(tmp_path / "toolbox", WORKLOAD, str(script), "", OPERATOR)

    args = list(frozen.launch.args)
    assert "0.7" in plain.launch.args and plain.launch.env["SGLANG_USE_AITER"] == "1"
    assert [args[i + 1] for i, token in enumerate(args) if token == "--mem-fraction-static"] == ["0.5"]
    assert args[-2:] == ["--kv-cache-dtype", "fp8_e4m3"] and frozen.launch.env["SGLANG_USE_AITER"] == "0"
    assert frozen.launch.source == plain.launch.source and frozen.launch.topology == plain.launch.topology
    assert frozen.launch.digest() != plain.launch.digest()
    assert "--server-args --mem-fraction-static 0.5" in frozen.launch.warnings[-1]
    again = freeze_session_base(tmp_path / "again", WORKLOAD, str(script), "", OPERATOR)
    assert again.launch.digest() == frozen.launch.digest()


def test_a_resumed_session_keeps_the_base_it_froze_whatever_launch_it_is_given(tmp_path: Path, asked: list) -> None:
    first = freeze_session_base(tmp_path, WORKLOAD, "", "", OPERATOR)

    resumed = freeze_session_base(tmp_path, WORKLOAD, "")

    assert resumed == first and len(asked) == 1


def test_a_credential_the_operator_names_is_frozen_as_the_sha256_of_the_sessions_own_value(
    tmp_path: Path, asked: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_operator_value")

    frozen = freeze_session_base(tmp_path, WORKLOAD, "", "", OperatorLaunch(credentials=("HF_TOKEN",)))

    assert frozen.launch.env["HF_TOKEN"] == Redacted(hashlib.sha256(b"hf_operator_value").hexdigest())
    assert "hf_operator_value" not in frozen.path.read_text(encoding="utf-8")


def test_the_operators_launch_is_laid_over_a_record_given_as_the_reference_script_and_served_to_the_agents(
    tmp_path: Path, offline: None
) -> None:
    record = write_record(tmp_path / "base_launch.json")
    operator = OperatorLaunch("--max-num-seqs 64 --enforce-eager", {"VLLM_ROCM_USE_AITER": "0"})

    frozen = freeze_session_base(tmp_path / "toolbox", RECORDED, str(record), "", operator)

    assert frozen.launch.args == ("--tensor-parallel-size", "2", "--chat-template", "a b", "--max-num-seqs", "64", "--enforce-eager")  # fmt: skip
    assert frozen.launch.golden_al == base_record().golden_al and frozen.launch.digest() != base_record().digest()
    served = read_launch(Path(served_launch(frozen, "")))
    assert served.digest == frozen.launch.digest()
    assert "--enforce-eager" in served.server_flags and served.server_env["VLLM_ROCM_USE_AITER"] == "0"


@pytest.mark.parametrize(
    ("operator", "named"),
    [
        (OperatorLaunch("--port 9000"), "--server-args sets --port, which the runner sets on every round"),
        (OperatorLaunch("--num-speculative-tokens 5"), "--num-speculative-tokens, which the base's golden layer owns"),
        (OperatorLaunch(env={"HIP_VISIBLE_DEVICES": "0"}), "--extra-env sets HIP_VISIBLE_DEVICES, which the runner"),
    ],
    ids=["runner-owned-flag", "golden-owned-flag", "runner-owned-env"],
)
def test_an_operators_launch_that_sets_what_the_base_leaves_to_others_is_refused_and_freezes_nothing(
    tmp_path: Path, offline: None, operator: OperatorLaunch, named: str
) -> None:
    record = write_record(tmp_path / "base_launch.json")

    with pytest.raises(PeersUnavailable, match=f"operator's layer cannot be laid over the base launch: .*{named}"):
        freeze_session_base(tmp_path / "toolbox", RECORDED, str(record), "", operator)
    assert frozen_base(tmp_path / "toolbox") is None


def test_a_fresh_session_reads_inferencex_at_the_commit_it_was_given_and_a_resumed_one_reads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commits: list[str] = []

    def fetch(query: object, *, user_file: object = None, inferencex_commit: str = "") -> SourceSnapshot:
        commits.append(inferencex_commit)
        return SourceSnapshot(None, 1_793_000_000, user_file=user_file, unread=UnreadSource("InferenceX", "offline"))

    monkeypatch.setattr(cli_base_launch, "fetch_sources", fetch)

    first = freeze_session_base(tmp_path, WORKLOAD, "", "8a76a78e41")
    resumed = freeze_session_base(tmp_path, WORKLOAD, "", "0123456789")
    freeze_session_base(tmp_path / "unpinned", WORKLOAD, "")

    assert commits == ["8a76a78e41", ""]
    assert resumed == first


def test_a_refused_inferencex_commit_leaves_the_session_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(query: object, *, user_file: object = None, inferencex_commit: str = "") -> NoReturn:
        raise InferencexCommitRefused(f"InferenceX {inferencex_commit} lacks infx.srt_slurm.x.verifier")

    monkeypatch.setattr(cli_base_launch, "fetch_sources", refuse)

    with pytest.raises(PeersUnavailable, match="8a76a78e41 lacks infx.srt_slurm.x.verifier"):
        freeze_session_base(tmp_path, WORKLOAD, "", "8a76a78e41")
    assert frozen_base(tmp_path) is None


SCRIPTABLE = Workload(
    "/models/FLUX.2-dev",
    "xdit",
    2,
    1,
    "bf16",
    "mi355x",
    KernelOptimizer.FORGE,
    None,
    scriptable=ScriptableShape("black-forest-labs/FLUX.2-dev"),
)


def test_a_scriptable_session_freezes_the_script_its_framework_ships_and_reads_no_source(
    tmp_path: Path, asked: list
) -> None:
    freeze_session_base(tmp_path, SCRIPTABLE, "")

    frozen = frozen_base(tmp_path)
    assert asked == [] and frozen is not None and frozen.launch.scriptable
    assert frozen.launch.script == "xdit" and frozen.launch.source.kind is SourceKind.DEFAULT_TABLE
    assert frozen.launch.query.workload is LaunchWorkload.SCRIPTABLE and frozen.launch.topology.tp == 2


def test_a_scriptable_session_takes_no_launch_file(tmp_path: Path, asked: list) -> None:
    with pytest.raises(PeersUnavailable, match="launches none"):
        freeze_session_base(tmp_path, SCRIPTABLE, str(tmp_path / "launch.sh"))
    assert frozen_base(tmp_path) is None


def test_a_scriptable_session_runs_no_operators_script_in_place_of_the_shipped_one(
    tmp_path: Path, asked: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "xdit_mi355x.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    monkeypatch.setenv(OPERATOR_SCRIPTS_DIR_ENV, str(tmp_path / "scripts"))

    with pytest.raises(PeersUnavailable, match=f"runs the script xdit ships; unset {OPERATOR_SCRIPTS_DIR_ENV}"):
        freeze_session_base(tmp_path / "toolbox", SCRIPTABLE, "")
    assert frozen_base(tmp_path / "toolbox") is None
