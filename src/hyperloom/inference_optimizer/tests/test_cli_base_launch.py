# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A fresh session resolves its base launch once and freezes it as ``base_launch.json``; a resume reads that file.

The snapshot every test resolves from is the recorded one ``inference_suite``'s own recipe tests read, and subprocesses
and sockets are refused throughout.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import os
import socket
import subprocess
from pathlib import Path

import pytest

from hyperloom_common import visible_devices
from hyperloom.inference_optimizer.cli import base_launch as bl
from hyperloom.inference_optimizer.cli.lineup_banners import print_lineup_banners
from hyperloom.inference_optimizer.cli.parser import _build_parser
from hyperloom.frameworks.framework_paths import OPERATOR_SCRIPTS_DIR_ENV
from hyperloom.launch import resolve, session_base
from hyperloom.launch.session_base import BASE_LAUNCH_FILE, FrozenBase, frozen_base, read_base_launch
from hyperloom.launch.tests.recorded_sources import record_fetches, snapshot
from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR
from hyperloom.orchestrator.policy import gate as policy
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.tests._fixtures import MI325X_CARD, MI355X_CARD, publish_card
from inference_suite import SourceFetchError
from inference_suite.contracts import BaseLaunch, BaseLaunchError, SourceKind, Topology, Workload
from inference_suite.pins import INFERENCEX_CLIENT_COMMIT
from inference_suite.recipe import sources
from inference_suite.recipe.resolve import UnreadSource

_DSR1 = "deepseek-ai/DeepSeek-R1-0528"
_GLM52 = "zai-org/GLM-5.2-FP8"
_REFERENCE_FIELDS = ("reference_server_args", "reference_envs", "reference_launch_controls", "reference_model")


@pytest.fixture(autouse=True)
def _no_io(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the test ran a subprocess or opened a connection")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture(autouse=True)
def visible_gpus(monkeypatch) -> list[int]:
    """The GPU count this host reports, ``0`` (cannot tell) unless a test sets it."""
    for name in visible_devices.GPU_MASK_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    count = [0]
    monkeypatch.setattr(bl, "detect_gpu_count", lambda: count[0])
    return count


@pytest.fixture(autouse=True)
def _session_topology_env(monkeypatch) -> None:
    monkeypatch.setenv("TP", "1")


@pytest.fixture
def spans(monkeypatch) -> list[int]:
    """The GPU count every resolve was asked to fit."""
    seen: list[int] = []
    resolve_base = resolve.resolve_base

    def spy(query, snapshot, *, gpus):
        seen.append(gpus)
        return resolve_base(query, snapshot, gpus=gpus)

    monkeypatch.setattr(resolve, "resolve_base", spy)
    return seen


@pytest.fixture
def fetched(monkeypatch) -> list:
    """Every ``(query, user_file)`` the sources were read for."""
    return record_fetches(monkeypatch)


def _args(**overrides) -> argparse.Namespace:
    values = dict(
        model=_DSR1,
        gpu_type="mi355x",
        operator_tp=8,
        operator_ep=1,
        isl=8192,
        osl=1024,
        reference_script="",
        gpus_per_node=None,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _resolve(session_dir: Path, args: argparse.Namespace, **overrides) -> BaseLaunch:
    kwargs = dict(framework="sglang", benchmark_mode="synthetic", concurrencies=(64, 4, 64))
    kwargs.update(overrides)
    return bl.resolve_base_launch(args, session_dir, **kwargs)


def _refused(session_dir: Path, args: argparse.Namespace, capsys, **overrides) -> str:
    with pytest.raises(SystemExit) as exc:
        _resolve(session_dir, args, **overrides)
    assert exc.value.code == 2
    assert not (session_dir / BASE_LAUNCH_FILE).exists()
    return capsys.readouterr().err


def test_a_fresh_session_freezes_the_recipe_base_it_resolves(tmp_path, fetched, capsys):
    base = _resolve(tmp_path, _args())

    assert base is not None and base.source.kind is SourceKind.INFERENCEX
    query = fetched[0][0]
    assert (query.board, query.tp, query.ep, query.concurrencies, fetched[0][1]) == ("mi355x", 8, 1, (4, 64), None)
    assert read_base_launch(tmp_path) == base
    assert (base.model.id, base.model.path) == (_DSR1, _DSR1)
    assert "Base launch     : inferencex" in capsys.readouterr().out
    assert frozen_base(tmp_path) == FrozenBase(tmp_path / BASE_LAUNCH_FILE, base)


def test_the_query_carries_what_the_session_card_reports(tmp_path, fetched, monkeypatch):
    publish_card(monkeypatch, MI355X_CARD)
    _resolve(tmp_path, _args(gpu_type="mi350x"))

    query = fetched[0][0]
    assert (query.board, query.gfx, query.memory_mib) == ("mi350x", "gfx950", MI355X_CARD.memory_mib)


def test_a_new_session_state_carries_no_reference_launch(tmp_path, fetched):
    base = _resolve(tmp_path, _args())

    state = SharedState(session_id="s", base_launch_digest=base.digest())
    state.save(tmp_path)
    saved = json.loads((tmp_path / "state.json").read_text())

    assert saved["base_launch_digest"] == base.digest()
    assert not set(_REFERENCE_FIELDS) & saved.keys()


def test_the_seeded_state_names_the_frozen_file_by_its_digest_across_a_resume(tmp_path, fetched):
    base = _resolve(tmp_path, _args())

    state = SharedState(session_id="s", base_launch_digest=base.digest())
    state.save(tmp_path)
    resumed = SharedState.from_dict(json.loads((tmp_path / "state.json").read_text()))

    frozen = read_base_launch(tmp_path)
    assert frozen is not None
    assert resumed.base_launch_digest == frozen.digest() == base.digest()
    assert resumed.base_launch_digest == json.loads((tmp_path / BASE_LAUNCH_FILE).read_text())["digest"]


def _banner_err(session_dir: Path, monkeypatch, capsys) -> str:
    monkeypatch.setenv(ENV_CURRENT_SESSION_DIR, str(session_dir))
    capsys.readouterr()
    print_lineup_banners(argparse.Namespace(), no_kernel=False, no_framework_agent=False)
    return capsys.readouterr().err


def test_a_model_no_recipe_serves_runs_the_default_table_and_the_banner_says_so(tmp_path, fetched, monkeypatch, capsys):
    publish_card(monkeypatch, MI325X_CARD)
    base = _resolve(tmp_path, _args(model="Kimi-K2.6", gpu_type="mi300x", operator_tp=1))

    assert base is not None and base.source.kind is SourceKind.DEFAULT_TABLE
    assert base.topology == Topology(1)
    assert "WARNING: base launch" not in capsys.readouterr().err
    assert "no recipe serves Kimi-K2.6; the default sglang launch for gfx942 runs it" in _banner_err(
        tmp_path, monkeypatch, capsys
    )


def test_a_session_that_froze_no_base_has_no_base_launch_warnings_in_its_banner(tmp_path, monkeypatch, capsys):
    assert "base launch" not in _banner_err(tmp_path, monkeypatch, capsys)


def test_a_fixed_session_whose_recipe_source_cannot_be_read_freezes_the_default_table_and_says_why(
    tmp_path, monkeypatch, capsys
):
    unread = UnreadSource("the sglang cookbook", "git clone exited 128: could not resolve host")
    monkeypatch.setattr(
        resolve,
        "fetch_sources",
        lambda query, *, user_file=None, inferencex_commit="": dataclasses.replace(snapshot(), unread=unread),
    )

    base = _resolve(tmp_path, _args())

    assert base is not None and base.source.kind is SourceKind.DEFAULT_TABLE
    frozen = json.loads((tmp_path / BASE_LAUNCH_FILE).read_text())
    assert frozen["source"]["kind"] == "default_table"
    assert any(
        "the sglang cookbook could not be read" in warning and unread.reason in warning
        for warning in frozen["warnings"]
    )
    assert "WARNING: base launch: the sglang cookbook could not be read" in _banner_err(tmp_path, monkeypatch, capsys)


def test_a_fixed_session_whose_inferencex_cannot_be_read_freezes_the_default_table_with_the_pinned_client(
    tmp_path, monkeypatch
):
    def unreachable(into, commit):
        raise SourceFetchError("git clone exited 128: could not resolve host")

    monkeypatch.setattr(sources, "_inferencex", unreachable)

    base = _resolve(tmp_path, _args())

    frozen = json.loads((tmp_path / BASE_LAUNCH_FILE).read_text())
    assert base is not None and frozen["source"]["kind"] == "default_table"
    assert frozen["client"]["commit"] == INFERENCEX_CLIENT_COMMIT
    assert any(warning.startswith("InferenceX could not be read") for warning in frozen["warnings"])


def test_a_fixed_session_on_an_arch_without_a_tuned_row_runs_the_fallback_and_says_so(
    tmp_path, fetched, monkeypatch, capsys
):
    """An arch nobody tuned a default for still launches; ENABLEMENT takes it from there."""
    publish_card(monkeypatch, dataclasses.replace(MI355X_CARD, name="AMD Radeon PRO W7900", gfx="gfx1100"))
    base = _resolve(tmp_path, _args(model="Kimi-K2.6", gpu_type="w7900", operator_tp=1), framework="atom")

    assert base is not None and base.source.kind is SourceKind.DEFAULT_TABLE
    assert "no atom launch tuned for gfx1100, so its fallback launch runs it" in _banner_err(
        tmp_path, monkeypatch, capsys
    )


def test_an_open_topology_is_chosen_by_the_recipe_for_eight_gpus_and_the_session_runs_it(tmp_path, fetched):
    args = _args(tp=1, ep=1, operator_tp=None, operator_ep=None)
    base = _resolve(tmp_path, args)

    query = fetched[0][0]
    assert (query.tp, query.ep) == (None, None)
    assert base is not None and base.source.kind is SourceKind.INFERENCEX
    assert base.topology.tp == 8
    assert (args.tp, args.ep) == (base.topology.tp, base.topology.ep)
    assert os.environ["TP"] == str(base.topology.tp)


def test_an_open_topology_takes_the_largest_recipe_that_fits_the_gpus_per_node(tmp_path, fetched):
    (tmp_path / "wide").mkdir()
    (tmp_path / "full").mkdir()
    wide = _resolve(tmp_path / "wide", _args(operator_tp=None, operator_ep=None, gpus_per_node=4))
    full = _resolve(tmp_path / "full", _args(operator_tp=None, operator_ep=None))

    assert wide is not None and full is not None
    assert wide.topology.tp <= 4 < full.topology.tp


def test_a_single_node_session_is_resolved_for_eight_gpus_whatever_the_host_sees(
    tmp_path, fetched, spans, visible_gpus
):
    visible_gpus[0] = 16

    base = _resolve(tmp_path, _args(operator_tp=None, operator_ep=None))

    assert spans == [8]
    assert base is not None and base.topology.tp == 8


@pytest.mark.parametrize(
    ("overrides", "needed"),
    [
        (dict(model="Kimi-K2.6", gpu_type="mi300x", operator_tp=2), 2),
        (dict(operator_tp=None, operator_ep=None), 8),
    ],
)
def test_a_single_node_session_whose_base_needs_more_gpus_than_the_host_sees_exits_2(
    tmp_path, fetched, visible_gpus, capsys, overrides, needed
):
    visible_gpus[0] = 1

    err = _refused(tmp_path, _args(**overrides), capsys)

    assert f"needs {needed} GPUs" in err and "this host sees 1" in err


def test_a_mask_that_leaves_no_gpu_refuses_the_base(tmp_path, fetched, monkeypatch, capsys):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")

    err = _refused(tmp_path, _args(model="Kimi-K2.6", gpu_type="mi300x", operator_tp=2), capsys)

    assert "needs 2 GPUs" in err and "this host sees 0" in err


def test_a_host_that_sees_the_cards_the_base_needs_runs_it(tmp_path, fetched, visible_gpus):
    visible_gpus[0] = 2

    base = _resolve(tmp_path, _args(model="Kimi-K2.6", gpu_type="mi300x", operator_tp=2))

    assert base.cards == 2 and (tmp_path / BASE_LAUNCH_FILE).exists()


def test_an_explicit_gpus_per_node_sizes_the_span(tmp_path, fetched, spans):
    _resolve(tmp_path, _args(operator_tp=None, operator_ep=None, gpus_per_node=4))

    assert spans == [4]


def test_an_operator_file_sets_the_topology_the_command_line_left_open(tmp_path, fetched):
    script = tmp_path / "launch.sh"
    script.write_text("python3 -m sglang.launch_server --model-path /models/r1 --tp 8\n")
    session = tmp_path / "session"
    session.mkdir()

    args = _args(tp=1, ep=1, operator_tp=None, operator_ep=None, reference_script=str(script))
    base = _resolve(session, args)

    assert base is not None and base.source.kind is SourceKind.USER_FILE
    assert base.topology.tp == 8 and base.query.tp is None
    assert args.tp == 8 and os.environ["TP"] == "8"


def test_a_malformed_query_exits_2(tmp_path, fetched, capsys):
    assert "a query concurrency" in _refused(tmp_path, _args(), capsys, concurrencies=(0, 4))
    assert fetched == []


def test_a_session_without_a_board_exits_2(tmp_path, fetched, capsys):
    assert "--gpu-type" in _refused(tmp_path, _args(gpu_type=None), capsys)
    assert fetched == []


def test_an_xdit_session_freezes_the_shipped_script_as_its_base_without_reading_a_source(
    tmp_path, fetched, monkeypatch
):
    monkeypatch.delenv(OPERATOR_SCRIPTS_DIR_ENV, raising=False)
    args = _args(model="/models/FLUX.1-dev", operator_tp=None, operator_ep=None, tp=2, ep=1)

    base = _resolve(tmp_path, args, framework="xdit", concurrencies=(1,))

    assert fetched == [] and read_base_launch(tmp_path) == base
    assert base.query.workload is Workload.SCRIPTABLE and base.framework == "xdit"
    assert base.entrypoint == ("bash", "xdit") and base.source.kind is SourceKind.DEFAULT_TABLE
    assert base.client is None and base.args == () and base.golden_al is None
    assert base.topology == Topology(tp=2) and (args.tp, os.environ["TP"]) == (2, "2")
    assert (base.model.id, base.model.path) == ("FLUX.1-dev", "/models/FLUX.1-dev")


def test_a_custom_session_freezes_the_operator_script_with_its_content(tmp_path, fetched, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "custom_mi355x.sh"
    script.write_text("exit 0\n")
    monkeypatch.setenv(OPERATOR_SCRIPTS_DIR_ENV, str(scripts))
    args = _args(model="/models/own", operator_tp=1, tp=1, ep=1)

    base = _resolve(tmp_path / "s", args, framework="custom", concurrencies=(1,))

    assert base.entrypoint == ("bash", str(script)) and base.source.kind is SourceKind.USER_FILE
    script.write_text("exit 1\n")
    assert _resolve(tmp_path / "t", args, framework="custom", concurrencies=(1,)).digest() != base.digest()


def test_a_custom_session_without_a_script_exits_2(tmp_path, fetched, capsys, monkeypatch):
    monkeypatch.delenv(OPERATOR_SCRIPTS_DIR_ENV, raising=False)
    err = _refused(tmp_path, _args(operator_tp=1, tp=1, ep=1), capsys, framework="custom", concurrencies=(1,))
    assert "custom ships no script" in err


def test_an_mlperf_agentx_session_freezes_a_fixed_base_for_the_server_it_boots(tmp_path, fetched, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_AGENTIC_BACKEND", "mlperf")

    base = _resolve(tmp_path, _args(), benchmark_mode="agentx", concurrencies=(8,))

    query = fetched[0][0]
    assert (query.workload, query.isl, query.osl, query.concurrencies) == (Workload.FIXED, 8192, 1024, (8,))
    assert base is not None and read_base_launch(tmp_path) == base


def _agentx(session_dir: Path, args: argparse.Namespace, **overrides) -> BaseLaunch | None:
    return _resolve(session_dir, args, benchmark_mode="agentx", concurrencies=(8,), **overrides)


def test_an_agentx_session_freezes_the_recipe_base_for_its_trace_replay(tmp_path, fetched):
    args = _args(model=_GLM52, tp=1, ep=1, operator_tp=None, operator_ep=None)

    base = _agentx(tmp_path, args)

    query = fetched[0][0]
    assert (query.workload, query.isl, query.osl, query.concurrencies) == (Workload.AGENTX, None, None, (8,))
    assert base is not None and base.source.kind is SourceKind.INFERENCEX
    assert read_base_launch(tmp_path) == base
    assert args.tp == base.topology.tp


def test_an_operator_file_is_the_agentx_base_ahead_of_a_recipe_that_serves_it(tmp_path, fetched):
    script = tmp_path / "launch.sh"
    script.write_text("python3 -m sglang.launch_server --model-path /models/glm --tp 8 --mem-fraction-static 0.7\n")
    session = tmp_path / "session"
    session.mkdir()

    base = _agentx(session, _args(model=_GLM52, operator_tp=8, reference_script=str(script)))

    assert base is not None and base.source.kind is SourceKind.USER_FILE
    assert base.query.workload is Workload.AGENTX
    assert base.args == ("--tp", "8", "--mem-fraction-static", "0.7")


def test_a_launch_file_for_a_scriptable_workload_exits_2(tmp_path, fetched, capsys):
    err = _refused(tmp_path, _args(reference_script="launch.sh"), capsys, framework="custom")
    assert "launches no server" in err


def test_a_resume_reads_the_frozen_base_without_reading_a_source(tmp_path, fetched, monkeypatch):
    base = _resolve(tmp_path, _args())

    def unreachable(*args, **kwargs):
        raise AssertionError("a resume read a source")

    monkeypatch.setattr(resolve, "fetch_sources", unreachable)
    assert read_base_launch(tmp_path) == base

    document = json.loads((tmp_path / BASE_LAUNCH_FILE).read_text())
    document["args"].append("--disable-cuda-graph")
    (tmp_path / BASE_LAUNCH_FILE).write_text(json.dumps(document))
    with pytest.raises(BaseLaunchError, match="base_digest_mismatch"):
        read_base_launch(tmp_path)


def test_the_inferencex_commit_flag_is_read_at_the_commit_it_names_and_main_without_it(tmp_path, monkeypatch):
    commits: list[str] = []

    def fetch(query, *, user_file=None, inferencex_commit=""):
        commits.append(inferencex_commit)
        return snapshot()

    monkeypatch.setattr(resolve, "fetch_sources", fetch)
    # The parser's capacity defaults count the machine's GPUs; a unit test asks no hardware.
    monkeypatch.setattr(visible_devices, "detect_gpu_count", lambda: 8)
    monkeypatch.setattr(policy, "research_lane_ceiling", lambda: 16)
    optimize = _build_parser()
    pinned = optimize.parse_args(["optimize", "--inferencex-commit", "8a76a78e41"]).inferencex_commit
    unpinned = optimize.parse_args(["optimize"]).inferencex_commit

    base = _resolve(tmp_path / "pinned", _args(inferencex_commit=pinned))
    _resolve(tmp_path / "unpinned", _args(inferencex_commit=unpinned))

    assert commits == ["8a76a78e41", ""]
    assert base.source.commit == snapshot().inferencex.bundle.commit


def test_only_the_banner_printing_its_warnings_reads_the_frozen_file_without_its_digest_check():
    src = Path(session_base.__file__).resolve().parents[2]
    users = set()
    for path in sorted(src.rglob("*.py")):
        relative = path.relative_to(src)
        if "tests" in relative.parts or path == Path(session_base.__file__).resolve():
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            imported = isinstance(node, ast.ImportFrom) and any(
                alias.name == "read_base_launch" for alias in node.names
            )
            if imported or (isinstance(node, ast.Attribute) and node.attr == "read_base_launch"):
                users.add(relative)

    assert users == {Path("hyperloom/inference_optimizer/cli/lineup_banners.py")}
