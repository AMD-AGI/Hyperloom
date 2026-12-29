# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""arbor/rawline.py: the line a signal handler and a watchdog's last step write, with one os.write and no lock, and
where an error came from, read from the traceback's own frames."""

from __future__ import annotations

import linecache
import sys

import pytest

from arbor import rawline

HERE = "test_rawline.py"


def _inner():
    raise ValueError("no such thing")


def _outer():
    _inner()


def _caught() -> BaseException:
    try:
        _outer()
    except ValueError as exc:
        return exc
    raise AssertionError("nothing was raised")


def test_where_names_the_place_that_raised_first_and_then_its_callers():
    came = rawline.where(_caught()).split(" < ")
    assert len(came) == 3 and all(place.startswith(f"{HERE}:") for place in came)
    lines = [int(place.split(":")[1]) for place in came]
    assert lines[0] == _inner.__code__.co_firstlineno + 1, "the raise itself comes first"
    assert lines[1] == _outer.__code__.co_firstlineno + 1 and lines[2] > lines[1], "then its callers, outwards"


def test_where_is_empty_for_no_error_and_for_an_error_that_was_never_raised():
    assert rawline.where(None) == ""
    assert rawline.where(ValueError("made, not raised")) == ""


def test_where_shows_the_last_places_of_a_long_traceback():
    def down(n: int):
        if n == 0:
            raise RuntimeError("deep")
        down(n - 1)

    with pytest.raises(RuntimeError) as raised:
        down(40)
    came = rawline.where(raised.value).split(" < ")
    assert len(came) == rawline.FRAMES_SHOWN
    assert int(came[0].split(":")[1]) == down.__code__.co_firstlineno + 2, "the raise is kept, the outermost go"


def test_where_reads_no_source_file(monkeypatch):
    def no_reading(*args, **kwargs):
        raise AssertionError("a source line was asked for")

    monkeypatch.setattr(linecache, "getline", no_reading)
    monkeypatch.setattr(linecache, "getlines", no_reading)
    assert rawline.where(_caught()).count(HERE) == 3


def test_write_is_one_line_on_standard_output_with_where_the_error_came_from(capfd):
    rawline.write("could not signal our server: no such thing", prefix="component: ", exc_info=_caught())
    rawline.write("stopping")
    out = capfd.readouterr().out.splitlines()
    assert len(out) == 2
    assert out[0].startswith("[arbor] component: could not signal our server: no such thing (at test_rawline.py:")
    assert out[0].endswith(")") and out[0].count(" < ") == 2
    assert out[1] == "[arbor] stopping"


def test_a_warning_goes_to_standard_error_and_leaves_standard_output_alone(capfd):
    rawline.write("the end's callbacks could not run", exc_info=_caught(), err=True)
    said = capfd.readouterr()
    assert said.out == ""
    assert said.err.startswith("[arbor] the end's callbacks could not run (at test_rawline.py:")
    assert said.err.endswith(")\n") and said.err.count("\n") == 1


def test_write_never_raises_on_a_stream_that_is_closed_or_not_there(monkeypatch):
    class Closed:
        def fileno(self):
            raise ValueError("I/O operation on closed file")

    for stream in (None, Closed()):
        monkeypatch.setattr(sys, "stdout", stream)
        monkeypatch.setattr(sys, "stderr", stream)
        rawline.write("nobody hears this", exc_info=_caught())
        rawline.write("nor this", exc_info=_caught(), err=True)
