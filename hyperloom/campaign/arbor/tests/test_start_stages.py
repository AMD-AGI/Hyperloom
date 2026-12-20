# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The start is a line of stages (``master.START``), which ``master.prepare`` walks.

Each stage takes what the stages share (``master.Start``) and answers an exit code when the run ends there, else
nothing. These tests hold the walk to the tuple's order, to one ``Start`` for all of them, and to its rule for an
early end: any code a stage answers ends the start, 0 included."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from arbor import master


def test_the_stages_are_functions_of_the_start_alone_and_the_last_one_makes_the_session():
    assert len(set(master.START)) == len(master.START) >= 2
    for stage in master.START:
        assert list(inspect.signature(stage).parameters) == ["start"], stage.__name__
    assert master.START[0] is master._start_campaign and master.START[-1] is master._start_session
    fields = {f.name: f.default for f in master.Start.__dataclass_fields__.values()}
    assert fields["session"] is None and fields["reviewed"] is False and fields["campaign"] is None


@pytest.fixture
def line(monkeypatch):
    """Three stand-in stages in place of the start's: what each was given, in order; ``ends`` is the middle one's
    code, and the last one sets the session."""
    seen = SimpleNamespace(calls=[], ends=None, session=object())

    def first(start):
        seen.calls.append(("first", start))

    def middle(start):
        seen.calls.append(("middle", start))
        return seen.ends

    def last(start):
        seen.calls.append(("last", start))
        start.session = seen.session

    monkeypatch.setattr(master, "START", (first, middle, last))
    return seen


@pytest.mark.parametrize("code", [0, 2, 73])
def test_a_stage_that_answers_a_code_ends_the_start_there_also_with_zero(code, line):
    line.ends = code
    answer = master.prepare(SimpleNamespace(), {})
    assert answer == code and answer is not line.session
    assert [which for which, _ in line.calls] == ["first", "middle"], "the stage after the one that ended never ran"


def test_every_stage_gets_the_same_start_in_the_tuples_order_and_the_session_comes_back(line):
    args, held = SimpleNamespace(), {}
    assert master.prepare(args, held) is line.session
    assert [which for which, _ in line.calls] == ["first", "middle", "last"]
    start = line.calls[0][1]
    assert isinstance(start, master.Start) and start.args is args and start.held is held
    assert all(given is start for _, given in line.calls), "one value for all the stages"
