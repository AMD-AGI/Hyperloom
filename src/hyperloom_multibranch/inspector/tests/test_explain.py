# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from hyperloom_multibranch.inspector import explain
from hyperloom_multibranch.inspector.explain import ItemKind, ItemNotFound, ItemRef
from hyperloom_multibranch.inspector.redact import MASK
from hyperloom_multibranch.inspector.tests.conftest import FAKE_KEY, FAKE_SECRET, copy_of
from hyperloom_multibranch.inspector.tests.test_watcher import _live, _replay_at
from hyperloom_multibranch.scheduling.layout import SessionLayout

SECRET_REASON = f"key {FAKE_KEY}"


def _explore(view: dict, branch: str) -> dict:
    return next(t for t in view["tests"] if t["branch"] == branch and t["purpose"] == "explore")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def session(ran_session, tmp_path) -> Path:
    """The run, with a secret in a decision, in the first judge prompt, and in a test's and a branch's log; the
    branch's hides its secret from the text patterns behind an escaped line break."""
    session = copy_of(ran_session, tmp_path)
    layout = SessionLayout(session)
    decisions = layout.decisions.read_text(encoding="utf-8").splitlines()
    _write(
        layout.decisions,
        "\n".join([*decisions, json.dumps({**json.loads(decisions[-1]), "reason": SECRET_REASON})]) + "\n",
    )
    [first, *rest] = layout.judge.read_text(encoding="utf-8").splitlines()
    first_call = json.loads(first)
    _write(
        layout.judge,
        "\n".join([json.dumps({**first_call, "prompt": f"{SECRET_REASON}\n{first_call['prompt']}"}), *rest]) + "\n",
    )
    view = _live(session).snapshot()
    _write(
        session / "MB-toolbox/tests" / _explore(view, "b01")["request_id"] / "attempt-1/runner.log",
        f"up\nANTHROPIC_API_KEY={FAKE_KEY}\n",
    )
    line = {"type": "user", "content": f"step 1\nLLM_GATEWAY_KEY={FAKE_SECRET}"}
    _write(layout.branch_dir("b02") / "session/process.log", json.dumps(line) + "\n")
    return session


def _commit_of(view: dict, branch: str) -> str:
    return _explore(view, branch)["commit_id"]


def _tests_but(view: dict, keep: Callable[[dict], bool]) -> list[str]:
    return [t["request_id"][:12] for t in view["tests"] if not keep(t)]


# Each kind: the item in the view, what its facts must hold, and what they must not (another item's).
CASES: dict[ItemKind, Callable[[dict], tuple[str, list[str], list[str]]]] = {
    ItemKind.TEST: lambda v: (
        _explore(v, "b01")["request_id"],
        [_explore(v, "b01")["request_id"], _commit_of(v, "b01")[:12], "attempt-1/runner.log", f"={MASK}"],
        _tests_but(v, lambda t: t["request_id"] == _explore(v, "b01")["request_id"]),
    ),
    ItemKind.BRANCH: lambda v: (
        "b02",
        ["branch b02 ", _commit_of(v, "b02")[:12], "session/process.log", MASK],
        [*_tests_but(v, lambda t: t["branch"] == "b02"), _commit_of(v, "b01")[:12]],
    ),
    ItemKind.COMMIT: lambda v: (
        _commit_of(v, "b01"),
        [_commit_of(v, "b01"), _explore(v, "b01")["request_id"][:12]],
        [_commit_of(v, "b02")[:12]],
    ),
    ItemKind.DECISION: lambda v: (str(len(v["streams"]["decision"]) - 1), [f"key {MASK}"], ["fix f1 regresses"]),
    ItemKind.JUDGE_CALL: lambda v: ("0", ["Judge call 0 ", f"key {MASK}"], ["Judge call 1 "]),
}


@pytest.mark.parametrize("kind", list(ItemKind))
def test_an_item_is_explained_by_its_own_facts_masked(session, kind):
    watcher = _live(session)
    view = watcher.snapshot()
    item_id, own, others = CASES[kind](view)

    found = explain.facts(watcher, view, ItemRef(kind, item_id))

    assert [x for x in own if x not in found.text] == []
    assert [x for x in others if x in found.text] == []
    assert FAKE_KEY not in found.text + found.label and FAKE_SECRET not in found.text


def test_an_item_later_than_the_replay_clock_is_not_found(session):
    live = _live(session).snapshot()
    commit = _explore(live, "b01")
    watcher = _replay_at(session, commit["judged_at"] - 1.0)
    view = watcher.snapshot()

    for ref in (ItemRef(ItemKind.COMMIT, commit["commit_id"]), ItemRef(ItemKind.BRANCH, "b03")):
        with pytest.raises(ItemNotFound):
            explain.facts(watcher, view, ref)
    assert "b01" in explain.facts(watcher, view, ItemRef(ItemKind.BRANCH, "b01")).text
