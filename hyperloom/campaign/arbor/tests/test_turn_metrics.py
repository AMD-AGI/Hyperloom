# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What an agent's turn spent (arbor/records/turn_metrics.py), read from the SDK's messages and written when the turn ends."""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace as Msg

import pytest

from arbor import interface, metrics
from arbor.records import turn_metrics
from arbor.policy import claude_loop


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(turn_metrics, "_TO", None)
    monkeypatch.setattr(turn_metrics, "_SAID", {})
    monkeypatch.setattr(metrics, "_FAILED", {"count": 0, "said": False})


def _assistant(mid: str, model: str = "main-model", parent=None, **usage) -> Msg:
    return Msg(
        content=[],
        model=model,
        parent_tool_use_id=parent,
        message_id=mid,
        usage={
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            **usage,
        },
    )


def _result(api_ms: int = 0, **models) -> Msg:
    return Msg(
        subtype="success",
        num_turns=3,
        duration_ms=9000,
        duration_api_ms=api_ms,
        is_error=False,
        usage={"input_tokens": 1, "output_tokens": 1},
        model_usage=models or None,
    )


def _use(inp: int, out: int, read: int, made: int, window: int = 200_000) -> dict:
    return {
        "inputTokens": inp,
        "outputTokens": out,
        "cacheReadInputTokens": read,
        "cacheCreationInputTokens": made,
        "contextWindow": window,
        "costUSD": 1.23,
    }


def _by_name(rows: list[tuple]) -> dict:
    out: dict = {}
    for name, value, labels in rows:
        out.setdefault(name, []).append((value, labels))
    return out


def test_a_turn_s_tokens_are_the_cli_s_account_and_its_context_is_its_own_calls():
    meter = turn_metrics.Meter("agent")
    meter.start()
    for message in (
        Msg(subtype="init", data={"claude_code_version": "9.9.9", "model": "main-model"}),
        _assistant("m1", input_tokens=10, cache_read_input_tokens=50_000),
        _assistant("m1", input_tokens=10, cache_read_input_tokens=50_000, output_tokens=40),  # the same call
        _assistant("s1", model="small-model", parent="tool-7", input_tokens=900_000),  # a sub-agent's
        Msg(
            content=[],
            model=turn_metrics.SYNTHETIC_MODEL,
            parent_tool_use_id=None,
            message_id="x",
            usage={"input_tokens": 5},
        ),  # the CLI's word on a failed call
        Msg(subtype="compact_boundary", data={}),
        _assistant("m2", input_tokens=20, cache_read_input_tokens=20_000, cache_creation_input_tokens=980),
        _result(4200, **{"main-model": _use(30, 400, 70_000, 980), "small-model": _use(7, 9, 0, 0, 100_000)}),
    ):
        meter.saw(message)

    rows = _by_name(meter.rows(iteration=3))
    tokens = {
        (labels["model"], name.split(".")[-1]): value
        for name, pairs in rows.items()
        if name.startswith("agent.turn.") and name.endswith("_tokens")
        for value, labels in pairs
    }
    assert tokens[("main-model", "input_tokens")] == 30 and tokens[("main-model", "output_tokens")] == 400
    assert tokens[("main-model", "cache_read_tokens")] == 70_000
    assert tokens[("main-model", "cache_creation_tokens")] == 980
    assert tokens[("small-model", "input_tokens")] == 7, "a sub-agent's tokens count to the turn, under its model"
    [(calls, labels)] = rows["agent.turn.calls_count"]
    assert calls == 3 and labels == {"iteration": 3, "role": "agent", "model": "main-model"}, (
        "each message id once, a sub-agent's included, the CLI's synthetic message not"
    )
    assert rows["agent.turn.starts_count"][0][0] == 1 and rows["agent.turn.api_s"][0][0] == 4.2
    assert rows["agent.context.compactions_count"][0][0] == 1
    assert rows["agent.context.peak_tokens"][0][0] == 50_010, "the largest own call: a sub-agent's context is not it"
    assert rows["agent.context.final_tokens"][0][0] == 21_000
    assert rows["agent.context.peak_pct"][0][0] == 25.0
    scalars = {(name, tuple(sorted(labels.items()))): value for name, value, labels in meter.scalars()}
    assert scalars[("agent.cli.version", ())] == "9.9.9"
    assert scalars[("agent.model", (("role", "agent"),))] == "main-model"
    assert scalars[("agent.context.window_tokens", (("model", "small-model"),))] == 100_000
    assert not any("usd" in name or "cost" in name for name in rows), "tokens only"
    series = [(name, value, labels) for name, pairs in rows.items() for value, labels in pairs]
    for name, value, labels in [*meter.scalars(), *series]:
        assert metrics.problems(name, value, labels) == [], name


def test_a_turn_is_all_its_starts_and_a_start_with_no_result_is_counted_from_its_messages():
    meter = turn_metrics.Meter("critic")
    meter.start()  # a start that died before its result
    meter.saw(_assistant("a1", input_tokens=100, output_tokens=5))
    meter.saw(_assistant("a2", input_tokens=200, output_tokens=7, cache_read_input_tokens=1000))
    meter.start()  # started again: this one ends with a result
    meter.saw(_assistant("b1", input_tokens=1, output_tokens=1))
    meter.saw(_result(1000, **{"main-model": _use(50, 60, 0, 0)}))

    rows = _by_name(meter.rows(iteration=None))
    assert rows["agent.turn.input_tokens"][0][0] == 300 + 50 and rows["agent.turn.output_tokens"][0][0] == 12 + 60
    assert rows["agent.turn.cache_read_tokens"][0][0] == 1000
    assert rows["agent.turn.starts_count"][0][0] == 2 and rows["agent.turn.calls_count"][0][0] == 3
    assert rows["agent.turn.input_tokens"][0][1] == {"iteration": None, "role": "critic", "model": "main-model"}

    older = turn_metrics.Meter("agent")  # an SDK whose result has no per-model account
    older.start()
    older.saw(_assistant("c1", input_tokens=3))
    older.saw(
        Msg(
            subtype="success",
            num_turns=1,
            duration_api_ms=500,
            model_usage=None,
            usage={"input_tokens": 11, "output_tokens": 22, "cache_read_input_tokens": 33},
        )
    )
    got = _by_name(older.rows(1))
    assert (
        got["agent.turn.input_tokens"][0][0],
        got["agent.turn.output_tokens"][0][0],
        got["agent.turn.cache_read_tokens"][0][0],
    ) == (11, 22, 33)
    assert "agent.context.peak_pct" not in got, "no window said: no share of it"

    bare = turn_metrics.Meter("agent")  # another backend: no message at all
    bare.start()
    quiet = _by_name(bare.rows(2))
    assert quiet["agent.turn.starts_count"][0][0] == 1 and "agent.turn.input_tokens" not in quiet
    assert quiet["agent.turn.calls_count"][0][1] == {"iteration": 2, "role": "agent", "model": None}

    class Odd:
        subtype = property(lambda self: (_ for _ in ()).throw(RuntimeError("an SDK that shapes it otherwise")))

    bare.saw(Odd())  # never raises into the turn


def test_a_start_that_stops_and_goes_on_is_counted_once():
    """A start whose sub-agents run in the background sends a result at each stop, and each says the start's totals
    so far. A real turn with eight of them was counted eight times over when they were added up."""
    meter = turn_metrics.Meter("agent")
    meter.start()
    meter.saw(_assistant("m1", input_tokens=10))
    meter.saw(_result(1000, **{"main-model": _use(100, 10, 1_000, 50)}))  # stopped: two started behind it
    meter.saw(_assistant("s1", parent="tool-1", input_tokens=10))
    meter.saw(_result(4000, **{"main-model": _use(300, 30, 3_000, 150)}))  # woken by the first, stopped again
    meter.saw(_result(9000, **{"main-model": _use(700, 70, 7_000, 350), "small-model": _use(5, 6, 7, 8)}))
    meter.start()  # started again: a start's totals begin again
    meter.saw(_result(500, **{"main-model": _use(1, 2, 3, 4)}))

    rows = _by_name(meter.rows(iteration=1))
    tokens = {
        (labels["model"], name.split(".")[-1]): value
        for name, pairs in rows.items()
        if name.endswith("_tokens") and name.startswith("agent.turn.")
        for value, labels in pairs
    }
    assert (
        tokens[("main-model", "input_tokens")],
        tokens[("main-model", "output_tokens")],
        tokens[("main-model", "cache_read_tokens")],
        tokens[("main-model", "cache_creation_tokens")],
    ) == (700 + 1, 70 + 2, 7_000 + 3, 350 + 4), "the first start's last result, and the second start's"
    assert tokens[("small-model", "input_tokens")] == 5
    assert rows["agent.turn.api_s"][0][0] == 9.5, "the API seconds likewise: 9 s and 0.5 s, not 14.5"
    assert rows["agent.turn.starts_count"][0][0] == 2 and rows["agent.turn.calls_count"][0][0] == 2

    older = turn_metrics.Meter("agent")  # no per-model account: each result is its stop's
    older.start()
    older.saw(_assistant("c1", input_tokens=3))
    for inp, out in ((11, 22), (5, 6)):
        older.saw(
            Msg(
                subtype="success",
                num_turns=1,
                duration_api_ms=700,
                model_usage=None,
                usage={"input_tokens": inp, "output_tokens": out},
            )
        )
    got = _by_name(older.rows(1))
    assert (got["agent.turn.input_tokens"][0][0], got["agent.turn.output_tokens"][0][0]) == (16, 28)
    assert got["agent.turn.input_tokens"][0][1]["model"] == "main-model"


@pytest.mark.parametrize("sdk", [None, Msg(__version__="1.2.3")], ids=["no SDK installed", "the SDK installed"])
def test_a_turn_s_records_are_written_when_it_ends_and_a_scalar_once(tmp_path, monkeypatch, sdk):
    # With and without the agent SDK, whatever this environment has: where it is installed the engine also writes
    # its version, a scalar that names no role. (A None in sys.modules makes the import fail.)
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    turn_metrics.into(tmp_path, 4)
    for _ in range(2):
        meter, token = turn_metrics.begin("agent")
        assert turn_metrics.current() is meter
        meter.start()
        meter.saw(Msg(subtype="init", data={"claude_code_version": "9.9.9"}))
        meter.saw(_assistant("m1", input_tokens=10))
        meter.saw(_result(100, **{"main-model": _use(10, 20, 0, 0)}))
        turn_metrics.end(meter, token)
        assert turn_metrics.current() is None

    records = metrics.read(tmp_path)
    assert all(interface.check_record("metric", rec) == [] for rec in records)
    assert [r["value"] for r in records if r["name"] == "agent.turn.output_tokens"] == [20, 20]
    assert all(r["labels"]["iteration"] == 4 for r in records if r["kind"] == "series")
    assert len([r for r in records if r["name"] == "agent.cli.version"]) == 1, "a scalar is written when it changes"
    assert len([r for r in records if r["name"] == "agent.context.window_tokens"]) == 1
    assert [r["value"] for r in records if r["name"] == "agent.sdk.version"] == (["1.2.3"] if sdk else [])

    other = tmp_path / "other"
    other.mkdir()
    with turn_metrics.metered(other):  # a turn outside an iteration's own
        meter, token = turn_metrics.begin("trigger:worker-summary")
        meter.start()
        turn_metrics.end(meter, token)
    assert turn_metrics._TO == {"session": str(tmp_path), "iteration": 4}, "what was named before is named again"
    outside = metrics.read(other)
    assert outside and all("iteration" not in r["labels"] for r in outside)
    # Every record of the turn itself names its role; the one scalar a turn with no message writes is the SDK's
    # version, which is declared with no label (arbor/metrics.py).
    assert {r["labels"].get("role") for r in outside if r["kind"] == "series"} == {"trigger:worker-summary"}
    assert [(r["name"], r["labels"]) for r in outside if r["kind"] == "scalar"] == (
        [("agent.sdk.version", {})] if sdk else []
    )

    turn_metrics.into(None, None)
    meter, token = turn_metrics.begin("agent")
    turn_metrics.end(meter, token)  # no session named: nothing written, no error
    assert len(metrics.read(tmp_path)) == len(records)


def test_the_turn_loop_meters_a_turn_over_its_starts_and_on_its_failure_too(tmp_path, monkeypatch):
    turn_metrics.into(tmp_path, 7)
    starts = []

    async def once(prompt, cwd, allowed_tools, label, asks):
        meter = turn_metrics.current()
        meter.start()
        starts.append(label)
        meter.saw(_assistant(f"m{len(starts)}", input_tokens=100))
        if prompt == "fail":
            raise RuntimeError("the turn broke")
        meter.saw(_result(250, **{"main-model": _use(100, 9, 0, 0)}))
        return "done"

    monkeypatch.setattr(claude_loop.turn, "_run_claude_once", once)
    assert asyncio.run(claude_loop._run_claude("go", str(tmp_path), [], label="agent")) == "done"
    with pytest.raises(RuntimeError, match="the turn broke"):
        asyncio.run(claude_loop._run_claude("fail", str(tmp_path), [], label="critic"))

    by_role: dict = {}
    for rec in metrics.read(tmp_path):
        by_role.setdefault(rec["labels"].get("role"), {})[rec["name"]] = rec["value"]
    assert by_role["agent"]["agent.turn.input_tokens"] == 100 and by_role["agent"]["agent.turn.output_tokens"] == 9
    assert by_role["critic"]["agent.turn.input_tokens"] == 100, "a turn that failed still says what it spent"
    assert by_role["critic"]["agent.turn.starts_count"] == 1 and "agent.turn.wall_s" in by_role["critic"]
    assert turn_metrics.current() is None


class _Text:
    def __init__(self, text):
        self.text = text


def _fake_sdk(monkeypatch, messages):
    """A fake claude_agent_sdk: ``query`` yields ``messages``; every ``ClaudeAgentOptions`` built is kept."""
    built = []

    class Options:
        def __init__(self, **given):
            built.append(given)

    async def query(prompt, options):
        for message in messages:
            yield message

    monkeypatch.setitem(sys.modules, "claude_agent_sdk", types.SimpleNamespace(ClaudeAgentOptions=Options, query=query))
    monkeypatch.delenv("ARBOR_AGENT_BACKEND", raising=False)
    return built


def test_a_turn_with_no_iteration_to_name_carries_none(tmp_path):
    """A trigger's command line says -1 for no iteration: the label is absent then, as the page says, not -1."""
    for given in (-1, None, True):
        turn_metrics.into(tmp_path, given)
        assert turn_metrics._TO == {"session": str(tmp_path), "iteration": None}, given
    with turn_metrics.metered(tmp_path, -1):
        meter, token = turn_metrics.begin("trigger:worker-summary")
        meter.start()
        turn_metrics.end(meter, token)
    assert metrics.read(tmp_path) and all("iteration" not in r["labels"] for r in metrics.read(tmp_path))
    turn_metrics.into(tmp_path, 0)
    assert turn_metrics._TO["iteration"] == 0, "iteration 0 is an iteration"


def test_the_real_turn_function_tells_the_meter_of_its_start_and_its_messages(tmp_path, monkeypatch):
    """The lines in ``_run_claude_once`` that tell the meter of a start and of each message were held by no test: a
    stub of that function called the meter itself, so a refactor could drop them with every test green and every
    turn recording nothing. This runs the real function over a faked SDK, and reads the file."""
    said = Msg(
        content=[_Text("DONE: measured")],
        model="main-model",
        parent_tool_use_id=None,
        message_id="m1",
        usage={
            "input_tokens": 12,
            "output_tokens": 0,
            "cache_read_input_tokens": 30_000,
            "cache_creation_input_tokens": 0,
        },
        is_error=False,
    )
    built = _fake_sdk(
        monkeypatch,
        [
            Msg(subtype="init", data={"claude_code_version": "9.9.9"}),
            said,
            Msg(
                subtype="success",
                num_turns=1,
                duration_ms=2000,
                duration_api_ms=1500,
                is_error=False,
                result="ok",
                usage={"input_tokens": 12, "output_tokens": 34},
                model_usage={"main-model": _use(12, 34, 30_000, 0)},
            ),
        ],
    )
    turn_metrics.into(tmp_path, 3)

    out = asyncio.run(claude_loop._run_claude("p", str(tmp_path), ["Bash"], label="agent"))

    assert "DONE: measured" in out
    got = {rec["name"]: rec for rec in metrics.read(tmp_path)}
    assert got["agent.turn.starts_count"]["value"] == 1, "the function told the meter that a start began"
    assert got["agent.turn.calls_count"]["value"] == 1, "and of the assistant message"
    assert (got["agent.turn.input_tokens"]["value"], got["agent.turn.output_tokens"]["value"]) == (12, 34), (
        "and of the result"
    )
    assert got["agent.turn.api_s"]["value"] == 1.5 and got["agent.cli.version"]["value"] == "9.9.9"
    assert got["agent.context.peak_tokens"]["value"] == 30_012
    assert got["agent.turn.output_tokens"]["labels"] == {"iteration": 3, "role": "agent", "model": "main-model"}

    # The meter only reads: the options a turn is given are the same with one and without.
    asyncio.run(
        claude_loop._run_claude_once("p", str(tmp_path), ["Bash"], "agent", claude_loop._ASKS_NOTHING)
    )  # a bare start
    assert len(built) == 2
    with_meter, bare = ({k: v for k, v in given.items() if k != "stderr"} for given in built)
    assert with_meter == bare and set(built[0]) == set(built[1])


def test_a_call_is_counted_without_usage_and_one_model_has_one_label():
    older = turn_metrics.Meter("agent")  # an SDK whose assistant messages carry no usage
    older.start()
    for mid in ("a", "b", "c"):
        older.saw(Msg(content=[], model="main-model", parent_tool_use_id=None, message_id=mid, usage=None))
    older.saw(
        Msg(
            subtype="success",
            num_turns=3,
            duration_api_ms=0,
            model_usage=None,
            usage={"input_tokens": 5, "output_tokens": 7},
        )
    )
    rows = _by_name(older.rows(1))
    assert rows["agent.turn.calls_count"][0][0] == 3, "three calls, though none said what it used"
    assert (rows["agent.turn.input_tokens"][0][0], rows["agent.turn.output_tokens"][0][0]) == (5, 7)
    assert "agent.context.peak_tokens" not in rows, "the context is not known without a message's usage"

    pinned = turn_metrics.Meter("agent")  # the result names the model with its pin's suffix
    pinned.start()
    pinned.saw(_assistant("m1", model="big-model", input_tokens=100, cache_read_input_tokens=400_000))
    pinned.saw(
        _result(
            10,
            **{
                "big-model[1m]": _use(100, 50, 400_000, 0, window=1_000_000),
                "small-model": _use(3, 4, 0, 0, window=200_000),
            },
        )
    )
    rows = _by_name(pinned.rows(1))
    models = {labels["model"] for pairs in rows.values() for _value, labels in pairs}
    assert models == {"big-model", "small-model"}, "one model, one label: the suffix is the pin's, not another model"
    assert rows["agent.context.peak_pct"][0] == (40.0, {"iteration": 1, "role": "agent", "model": "big-model"}), (
        "and the window is found under it"
    )
    assert ("agent.context.window_tokens", 1_000_000, {"model": "big-model"}) in pinned.scalars()

    several = turn_metrics.Meter("agent")  # a turn that changed its model, and a sub-agent's model
    several.start()
    several.saw(_assistant("m1", model="first-model", input_tokens=1))
    several.saw(_assistant("s1", model="sub-model", parent="tool-1", input_tokens=1))
    several.saw(_assistant("m2", model="second-model", input_tokens=1))
    several.saw(
        _result(
            10,
            **{
                "first-model[1m]": _use(1, 1, 0, 0),
                "second-model[1m]": _use(2, 2, 0, 0),
                "sub-model[1m]": _use(3, 3, 0, 0),
                "unseen-model[1m]": _use(4, 4, 0, 0),
            },
        )
    )
    rows = _by_name(several.rows(1))
    by = {labels["model"]: value for value, labels in rows["agent.turn.input_tokens"]}
    assert by == {"first-model": 1, "second-model": 2, "sub-model": 3, "unseen-model[1m]": 4}, (
        "each suffixed key is the model a message named; one no message named keeps its key"
    )

    odd = turn_metrics.Meter("agent")
    odd._close_start = lambda: (_ for _ in ()).throw(RuntimeError("the account of the start before"))
    odd.start()  # never raises into the turn
    assert odd.starts == 1
