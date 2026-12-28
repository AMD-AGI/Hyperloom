# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from hyperloom.blackboard.tests.factories import FakeClock, delta, intent, result
from hyperloom.blackboard.tests.sessions import METRIC, Writers
from hyperloom.contracts.measurement import RoundValue
from hyperloom.inspector import digest, explain
from hyperloom.inspector.digest import clock_of, decision_line
from hyperloom.inspector.explain import ItemKind, ItemNotFound, ItemRef
from hyperloom.inspector.redact import MASK
from hyperloom.inspector.tests.conftest import FAKE_KEY, copy_of
from hyperloom.inspector.tests.test_session import _in_flight
from hyperloom.inspector.tests.test_watcher import _live, _replay_at
from hyperloom.session.layout import SessionLayout

KEY_REASON = f"key {FAKE_KEY}"
# In no key format, so only the name before it gives it away; split for the secret scanner, as in conftest.
SHAPELESS_KEY = "ijkl1234" + "mnop5678"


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
        "\n".join([*decisions, json.dumps({**json.loads(decisions[-1]), "reason": KEY_REASON})]) + "\n",
    )
    [first, *rest] = layout.judge.read_text(encoding="utf-8").splitlines()
    first_call = json.loads(first)
    _write(
        layout.judge,
        "\n".join([json.dumps({**first_call, "prompt": f"{KEY_REASON}\n{first_call['prompt']}"}), *rest]) + "\n",
    )
    view = _live(session).snapshot()
    _write(
        session / "MB-toolbox/tests" / _explore(view, "b01")["request_id"] / "attempt-1/runner.log",
        f"up\nANTHROPIC_API_KEY={FAKE_KEY}\n",
    )
    line = {"type": "user", "content": f"step 1\nLLM_GATEWAY_KEY={SHAPELESS_KEY}"}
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
    assert FAKE_KEY not in found.text + found.label and SHAPELESS_KEY not in found.text


def test_an_item_later_than_the_replay_clock_is_not_found(session):
    live = _live(session).snapshot()
    commit = _explore(live, "b01")
    watcher = _replay_at(session, commit["judged_at"] - 1.0)
    view = watcher.snapshot()

    for ref in (ItemRef(ItemKind.COMMIT, commit["commit_id"]), ItemRef(ItemKind.BRANCH, "b03")):
        with pytest.raises(ItemNotFound):
            explain.facts(watcher, view, ref)
    assert "b01" in explain.facts(watcher, view, ItemRef(ItemKind.BRANCH, "b01")).text


def test_a_long_log_tail_keeps_its_newest_lines_within_the_cap(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    lines = [f"line {i:02d} " + "x" * 400 for i in range(60)]
    _write(SessionLayout(session).branch_dir("b01") / "session/process.log", "\n".join(lines) + "\n")
    watcher = _live(session)

    found = explain.facts(watcher, watcher.snapshot(), ItemRef(ItemKind.BRANCH, "b01"))

    [kept] = re.findall(r"Last (\d+) lines of [^\n]*process\.log:", found.text)
    assert "line 59 " in found.text and len(found.text) <= explain.MAX_CHARS
    assert found.text.count("\n  line ") == int(kept) > 0


def test_a_judge_call_is_explained_with_the_decisions_up_to_the_next_call_stamped_apart_from_it(ran_session):
    watcher = _live(ran_session)
    view = watcher.snapshot()
    stamped_later = [{**d, "at": d["at"] + 0.001} for d in view["streams"]["decision"]]
    view = {**view, "streams": {**view["streams"], "decision": stamped_later}}
    first, second = view["judge_calls"][:2]

    found = explain.facts(watcher, view, ItemRef(ItemKind.JUDGE_CALL, "0")).text

    followed = [d for d in stamped_later if first["at"] <= d["at"] < second["at"]]
    shown = found.split("Decisions that followed")[1].splitlines()[1:]
    assert followed and shown == ["  " + decision_line(d, clock_of(view)) for d in followed]


def test_a_judge_call_s_decisions_start_at_its_own_stamp_and_end_before_the_next_call_s(ran_session):
    watcher = _live(ran_session)
    view = watcher.snapshot()
    first, second = view["judge_calls"][:2]
    template = view["streams"]["decision"][0]
    at_this = {**template, "at": first["at"], "reason": "stamped with this call"}
    at_next = {**template, "at": second["at"], "reason": "stamped with the next call"}
    view = {**view, "streams": {**view["streams"], "decision": [at_this, at_next]}}

    found = explain.facts(watcher, view, ItemRef(ItemKind.JUDGE_CALL, "0")).text

    assert "stamped with this call" in found and "stamped with the next call" not in found


# The names of the figures in one fixed-length round's report of a real run with GPU power sampled.
REPORTED = """completed_requests conc duration_seconds e2el_mean_ms e2el_p99_ms ep failed_requests gpu_energy_j gpu_power_avg_w
gpu_power_max_w gpu_power_p75_w gpu_power_p90_w gpu_power_total_w joules_per_input_token joules_per_output_token
joules_per_successful_query joules_per_total_token power_valid request_throughput requested_requests total_input_tokens
total_output_tokens total_token_throughput tp tpot_mean_ms tpot_p50_ms tpot_p90_ms tpot_p99_ms ttft_mean_ms ttft_p50_ms
ttft_p90_ms ttft_p99_ms""".split()
LONG_REASON = "the server did not start: " + "one more cause, " * 20 + "and this is the last"


def _decided(kind: str, branch: str, reason: str, **detail) -> dict:
    return {"at": 1.0, "kind": kind, "branch": branch, "reason": reason, "detail": detail}


def _explained(session: Path, kind: ItemKind, item_id: str, decisions: list[dict] | None = None) -> str:
    watcher = _live(session)
    view = watcher.snapshot()
    view["streams"]["decision"] = decisions or []
    return explain.facts(watcher, view, ItemRef(kind, item_id)).text


def _measured(session: Path, request_id: str, *concurrencies: int) -> None:
    figures = dict.fromkeys([METRIC, *REPORTED], 1234.567890123)
    rounds = tuple(RoundValue("measure", conc, figures) for conc in concurrencies)
    outcome = dataclasses.replace(result(request_id), rounds=rounds)
    clock = FakeClock()
    change = delta(f"--max-num-seqs {len(concurrencies)} --api-key {SHAPELESS_KEY}")
    measure = Writers(SessionLayout(session).blackboard, clock).measure
    asyncio.run(measure("s2", request_id, intent("s2", "c0", "sampler", request_id), change, outcome))


def test_a_regressed_test_and_its_branch_are_told_with_the_change_the_verdict_and_the_gain(tmp_path, ran_session):
    session = _in_flight(tmp_path, ran_session)
    opened = [
        _decided("open", "s2", "open branch started", start_commit="c0", k=2, focus="the KV reads", direction="try fp8")
    ]

    test, branch = _explained(session, ItemKind.TEST, "r2"), _explained(session, ItemKind.BRANCH, "s2", opened)

    for told in (test, branch):
        assert (
            "concluded recorded_only, regressed at -2.00% over its parent; its change: add args --block-size 32" in told
        )
    assert "Its focus: the KV reads" in branch and "Its direction: try fp8" in branch
    assert branch.index("test r5 ") < branch.index("test r3 ") < branch.index("test r2 ")


def test_a_single_round_is_told_whole_and_each_of_several_starts_with_its_telling_figures(tmp_path, ran_session):
    session = _in_flight(tmp_path, ran_session)
    _measured(session, "r7", 8)
    _measured(session, "r8", 8, 16)

    single, several = _explained(session, ItemKind.TEST, "r7"), _explained(session, ItemKind.TEST, "r8")

    assert [name for name in [METRIC, *REPORTED] if f'"{name}":' not in single] == []
    rounds = [line for line in several.splitlines() if line.startswith("Measured round")]
    telling = [METRIC, "completed_requests", "failed_requests", "ttft_p50_ms", "tpot_p50_ms"]
    assert len(rounds) == 2 and [name for name in telling for line in rounds if f'"{name}":' not in line] == []
    assert "--max-num-seqs 1" in single and SHAPELESS_KEY not in single


def test_an_item_s_own_reason_is_told_whole_and_a_decision_with_its_branch_s_earlier_ones(tmp_path, ran_session):
    session = _in_flight(tmp_path, ran_session)
    others = [_decided("set_k", "s1", f"other {i}") for i in range(12)]
    decisions = [_decided("open", "s2", "open branch started", k=2), *others, _decided("stop", "s2", LONG_REASON)]

    found = _explained(session, ItemKind.DECISION, str(len(decisions) - 1), decisions)

    assert LONG_REASON in found and "open [s2]: open branch started" in found and "other 1" not in found


def test_a_judge_s_row_names_the_orders_the_scheduler_refused():
    row = _decided("judge", "", "applied", held={"b01": "grace"})

    assert decision_line(row, 1.0) == '0s ago judge: applied; orders refused, by branch: {"b01":"grace"}'
    assert "refused" not in decision_line({**row, "detail": {"held": {}}}, 1.0)


def test_the_digest_prints_a_small_baseline_and_counts_usage_rows(tmp_path, ran_session):
    view = _live(_in_flight(tmp_path, ran_session)).snapshot()
    view["gain"]["baseline"] = 0.043211

    text = digest.build(view)

    assert f"Baseline {METRIC} 0.043211\n" in text and "LLM specialist for s1: $1.25 over 1 usage rows" in text
