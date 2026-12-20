# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""arbor.cli.iterate: finding the checkout a config runs from."""

from __future__ import annotations

from arbor.cli.iterate import _find_arbor_root


def test_arbor_root_from_the_environment(tmp_path, monkeypatch):
    """ARBOR_ROOT wins when it names a directory with packs/, and only then."""
    monkeypatch.delenv("ARBOR_ROOT", raising=False)
    root = tmp_path / "arbor"
    (root / "packs").mkdir(parents=True)
    elsewhere = tmp_path / "store" / "lanes" / "l1" / "config.json"
    elsewhere.parent.mkdir(parents=True)
    elsewhere.write_text("{}")
    assert _find_arbor_root(elsewhere) != root
    monkeypatch.setenv("ARBOR_ROOT", str(root))
    assert _find_arbor_root(elsewhere) == root
    monkeypatch.setenv("ARBOR_ROOT", str(tmp_path / "no-packs-here"))
    assert _find_arbor_root(elsewhere) != tmp_path / "no-packs-here"


def _one_debug_record(caplog, logger: str, says: str):
    """What a handler that goes on from an error leaves: one record of its module's logger, at debug level (so it
    shows only where a host turns it on), with the error's traceback."""
    import logging

    records = [r for r in caplog.records if r.name == logger]
    assert [(r.levelno, r.getMessage()) for r in records] == [(logging.DEBUG, says)], [r.getMessage() for r in records]
    assert records[0].exc_info is not None and records[0].exc_info[1] is not None, "with the traceback"
    return records[0]


def test_a_mark_that_cannot_be_recorded_never_fails_the_step(tmp_path, monkeypatch, caplog):
    import logging
    import subprocess

    from arbor.cli import iterate

    def broken(*args, **kwargs):
        raise OSError("no interpreter")

    # On the module itself, not through ``iterate``: the test holds whether or not the mark starts a process.
    monkeypatch.setattr(subprocess, "run", broken)
    with caplog.at_level(logging.DEBUG, logger="arbor"):
        iterate._trace_mark(tmp_path, ["branch"])
    # This one record is not `_one_debug_record`'s form: it says the error's type and its frames in its own words
    # and carries no traceback, whose last line would be the error's words (a mark is given a turn's text).
    (record,) = [r for r in caplog.records if r.name == "arbor.cli.iterate"]
    said = record.getMessage()
    assert record.levelno == logging.DEBUG and record.exc_info is None
    assert said.startswith("the session tracer's mark was not recorded: FileNotFoundError\n") and "  File " in said
