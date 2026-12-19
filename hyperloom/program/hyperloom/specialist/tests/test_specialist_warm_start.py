# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session taken up again gives its component agents (:mod:`hyperloom.specialist.warm_start`), with the
stand-in agent, whose split deals a map's open directions, whose dossier is a directory with an index, and whose run
leaves a file in its session when it closed all it was given."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.specialist.agent_manifest import EXIT_FILE
from hyperloom.specialist.agent_onboarding import SOURCE_DIR
from hyperloom.specialist.autonomous_session import AGENT_DIR
from hyperloom.specialist.component_agent import BRANCH_RUN, DOSSIER_PASS
from hyperloom.specialist.warm_start import LINE_FILE, NO_PLAN, WarmStart, note_line, warm_start, went_on_from
from hyperloom.tests.agent_rig import (
    CHECKOUT_FILES,
    DONE_FILE,
    DOSSIER_DIR,
    MAP,
    PLAN_FILE,
    _write,
    install_stand_in,
)

#: Two shares of one map as two branches left them: each with one direction closed since.
FIRST = {
    "directions": [
        {"id": "m-attn", "kind": "increment", "title": "attention decode path", "status": "done", "why": "KEEP 1"},
        {"id": "m-allreduce", "kind": "increment", "title": "custom all-reduce", "rank": 3},
    ]
}
SECOND = {
    "directions": [
        {"id": "m-moe", "kind": "increment", "title": "MoE GEMM tables", "rank": 2},
        {"id": "m-norm", "kind": "increment", "title": "fused norm", "status": "dropped", "why": "no gain"},
    ]
}
EXHAUSTED = {"directions": [{"id": "m-attn", "kind": "increment", "title": "attention", "status": "done"}]}


@pytest.fixture(autouse=True)
def _stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    install_stand_in(monkeypatch)


def _branch(
    tmp_path: Path,
    branch: str,
    document: object | None,
    run=BRANCH_RUN,
    dossier: str = "",
    given: bool = True,
    said: str = "",
    closed: bool = False,
) -> Path:
    """The session directory of ``branch`` as a leg left it, where a session keeps it: the agent's checkout, the
    session of ``run`` in it with ``document`` as its map (none for ``None``), a dossier named ``dossier`` in the
    checkout, the plan it was ``given`` beside its config (none for a run that mapped for itself), the reason it
    ``said`` it ended for (no exit record for a run that was cut), and its word that it ``closed`` all it was
    given."""

    workspace = tmp_path / "MB-branches" / branch / "session"
    files = {**CHECKOUT_FILES, PLAN_FILE: json.dumps(MAP)} if given else CHECKOUT_FILES
    source = _write(workspace / AGENT_DIR / SOURCE_DIR, files)
    session = source / run.session_dir
    session.mkdir(parents=True)
    if document is not None:
        (session / "directions.json").write_text(json.dumps(document), encoding="utf-8")
    if said:
        (session / EXIT_FILE).write_text(json.dumps({"reason": said}), encoding="utf-8")
    if closed:
        (session / DONE_FILE).write_text("{}", encoding="utf-8")
    if dossier:
        _write(source / DOSSIER_DIR / dossier, {"README.md": f"the dossier of {branch}\n"})
    return workspace


def _ids(plan: str | None) -> list[str] | str | None:
    if not plan:
        return plan
    return [entry["id"] for entry in json.loads(Path(plan).read_text(encoding="utf-8"))["directions"]]


def _dossier_of(workspace: Path, name: str) -> Path:
    return workspace / AGENT_DIR / SOURCE_DIR / DOSSIER_DIR / name


def _given(workspace: Path) -> str:
    return str(workspace / AGENT_DIR / SOURCE_DIR / PLAN_FILE)


async def test_one_agent_goes_on_with_the_open_directions_and_the_dossier_of_its_branch(tmp_path: Path) -> None:
    left = _branch(tmp_path, "b01", MAP, dossier="qwen", given=False)

    start = await warm_start([[left]], tmp_path / "warm")

    assert isinstance(start, WarmStart)
    assert start.branches == ("b01",)
    (plan,) = start.plans
    assert plan and Path(plan).is_absolute() and Path(plan).parent == tmp_path / "warm" / "b01"
    assert _ids(plan) == ["m-attn", "m-moe", "m-allreduce"]  # the closed m-sampler is left out
    assert start.dossiers == (_dossier_of(left, "qwen"),)


async def test_each_agent_goes_on_from_its_own_branch_with_that_branch_s_dossier(tmp_path: Path) -> None:
    first = _branch(tmp_path, "b02", FIRST, dossier="pass")
    second = _branch(tmp_path, "b03", SECOND)

    start = await warm_start([[first], [second]], tmp_path / "warm")

    assert start is not None
    assert start.branches == ("b02", "b03")
    assert [_ids(plan) for plan in start.plans] == [["m-allreduce"], ["m-moe"]]
    assert start.dossiers == (_dossier_of(first, "pass"), None)  # the second branch held none


async def test_an_agent_whose_last_branch_set_no_map_goes_on_from_the_one_before_it_never_from_another_s(
    tmp_path: Path,
) -> None:
    # Two agents over two legs: the first one's second branch was cut before its map, the second one's was not. Taken
    # by recency alone, both would go on from the second agent's work.
    one_first, two_first = _branch(tmp_path, "b01", FIRST), _branch(tmp_path, "b02", MAP)
    one_cut, two_later = _branch(tmp_path, "b03", None), _branch(tmp_path, "b04", SECOND)

    start = await warm_start([[one_cut, one_first], [two_later, two_first]], tmp_path / "warm")

    assert start is not None
    assert start.branches == ("b01", "b04")
    assert [_ids(plan) for plan in start.plans] == [["m-allreduce"], ["m-moe"]]


async def test_an_agent_that_left_its_word_that_it_closed_all_it_was_given_gets_no_branch_and_the_others_go_on(
    tmp_path: Path,
) -> None:
    done = _branch(tmp_path, "b02", EXHAUSTED, dossier="pass", said="done", closed=True)
    open_left = _branch(tmp_path, "b03", SECOND)

    start = await warm_start([[done], [open_left]], tmp_path / "warm")

    assert start is not None
    assert [_ids(plan) for plan in start.plans] == [None, ["m-moe"]]
    assert start.dossiers == (None, None)  # no branch, so no dossier to go with it
    assert start.branches == ("b02", "b03")  # a branch and no plan: its work is done


@pytest.mark.parametrize("said", ["", "deadline", "done"], ids=["cut", "its-time-ran-out", "stopped"])
async def test_a_given_run_whose_map_gives_no_plan_and_that_left_no_word_goes_on_with_what_it_was_given(
    tmp_path: Path, said: str
) -> None:
    # A split that gives nothing is a map with nothing open, or a map or a checkout that cannot be read. Only the
    # run's own word tells the two apart, and its exit reason is not that word: a run that is stopped ends as one
    # that is done does. Without the word the agent is dealt its plan again and loses nothing.
    left = _branch(tmp_path, "b02", EXHAUSTED, dossier="pass", said=said)

    start = await warm_start([[left]], tmp_path / "warm")

    assert start == WarmStart((_given(left),), (_dossier_of(left, "pass"),), ("b02",))


async def test_an_agent_whose_branch_was_cut_before_its_map_goes_on_with_the_plan_it_was_given(
    tmp_path: Path,
) -> None:
    cut = _branch(tmp_path, "b03", None, dossier="pass")  # given a plan, cut before its first iteration
    mapped = _branch(tmp_path, "b02", FIRST)

    start = await warm_start([[mapped], [cut]], tmp_path / "warm")

    assert start is not None
    assert start.plans[1] == _given(cut)
    assert (start.branches, start.dossiers[1]) == (("b02", "b03"), _dossier_of(cut, "pass"))


async def test_an_agent_with_nothing_to_go_on_from_is_left_for_the_caller_to_open_as_at_the_start(
    tmp_path: Path,
) -> None:
    mapped = _branch(tmp_path, "b02", FIRST)
    never = tmp_path / "MB-branches" / "b03" / "session"  # its branch never got as far as its checkout

    start = await warm_start([[mapped], [never]], tmp_path / "warm")

    assert start is not None
    assert [_ids(plan) for plan in start.plans] == [["m-allreduce"], None]
    assert start.branches == ("b02", "")  # no plan and no branch: not done, never begun


async def test_an_agent_that_mapped_for_itself_and_left_nothing_open_opens_with_no_plan_and_its_dossier(
    tmp_path: Path,
) -> None:
    # A run that maps its own directions and is cut while its first map still waits to start holds no open one.
    cut = _branch(tmp_path, "b01", {"directions": [], "pending": MAP["directions"]}, dossier="qwen", given=False)

    start = await warm_start([[cut]], tmp_path / "warm")

    assert start == WarmStart((NO_PLAN,), (_dossier_of(cut, "qwen"),), ("b01",))


async def test_a_mapping_branch_and_another_agent_s_branch_are_passed_over(tmp_path: Path) -> None:
    mapping = _branch(tmp_path, "b01", MAP, run=DOSSIER_PASS, given=False)  # a pass's session, and no branch run's
    foreign = tmp_path / "MB-branches" / "b05" / "session"
    source = _write(foreign / AGENT_DIR / SOURCE_DIR, {"README.md": "another agent\n"})
    (source / BRANCH_RUN.session_dir).mkdir(parents=True)
    (source / BRANCH_RUN.session_dir / "directions.json").write_text(json.dumps(MAP), encoding="utf-8")
    own = _branch(tmp_path, "b02", FIRST)

    start = await warm_start([[foreign, own, mapping]], tmp_path / "warm")

    assert start is not None
    assert start.branches == ("b02",)


async def test_a_later_take_up_keeps_the_plan_an_earlier_one_wrote(tmp_path: Path) -> None:
    earlier, later = _branch(tmp_path, "b01", MAP), _branch(tmp_path, "b02", FIRST)

    first = await warm_start([[earlier]], tmp_path / "warm")
    second = await warm_start([[later, earlier]], tmp_path / "warm")

    assert first is not None and second is not None
    assert first.plans[0] != second.plans[0]
    assert _ids(first.plans[0]) == ["m-attn", "m-moe", "m-allreduce"]  # as the branch opened on it had it
    assert _ids(second.plans[0]) == ["m-allreduce"]


async def test_the_agents_open_as_at_the_start_when_no_branch_left_a_map_or_a_plan(tmp_path: Path) -> None:
    out = tmp_path / "warm"
    unset = _branch(tmp_path, "b02", None, given=False)  # mapped for itself, and cut before its map
    mapping = _branch(tmp_path, "b01", MAP, run=DOSSIER_PASS, given=False)

    assert await warm_start([], out) is None  # no component agent
    assert await warm_start([[]], out) is None  # no earlier branch
    assert await warm_start([[unset, mapping], []], out) is None  # a pass's map, and no branch run's
    gone = tmp_path / "MB-branches" / "gone" / "session"
    assert await warm_start([[gone]], out) is None  # a branch whose directory is not there


def test_a_branch_opened_on_a_warm_start_s_plan_says_which_branch_it_went_on_from(tmp_path: Path) -> None:
    workspace = tmp_path / "MB-branches" / "b03" / "session"

    assert went_on_from(workspace) == ""  # a branch opened any other way says nothing
    note_line(workspace, "b01", "/session/MB-agent-plans/warm/b01/share-1.json")

    assert went_on_from(workspace) == "b01"
    (workspace / LINE_FILE).write_text("not json", encoding="utf-8")
    assert went_on_from(workspace) == ""
