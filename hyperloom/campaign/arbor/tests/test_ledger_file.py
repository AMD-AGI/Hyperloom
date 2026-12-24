# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The ledger's file (arbor/knowledge/ledger.py): what ``append`` writes, ``load`` reads back, record by record, and what a
crash in the middle of an append leaves. test_ledger.py holds the records' rules; this file holds the file."""

from __future__ import annotations

import dataclasses
import json

import pytest

from arbor.knowledge import ledger
from arbor.knowledge.ledger import Finding


def _record(kind: str, n: int, **kw) -> Finding:
    return Finding(
        id=f"{kind.lower()}-{n}",
        type=kind,
        claim=f"claim {n}",
        evidence="e",
        instrument="bench",
        falsifier="f",
        revisit_if="r",
        gates=["g"],
        config_keys=["k"],
        config_fingerprint="fp",
        cost_est_min=12.5,
        amdahl_share=0.25,
        iteration=n,
        ts=1_800_000_000.0 + n,
        scope={"image": "sha256:x"},
        **kw,
    )


@pytest.mark.parametrize("kind", ledger.RECORD_TYPES)
def test_each_kind_of_record_reads_back_as_it_was_written(tmp_path, kind):
    path = ledger.ledger_path(tmp_path)
    written = _record(kind, 3, retracts=2 if kind in ("FACT", "DEAD_END") else None)
    ledger.append(path, written)
    assert ledger.load(path) == [written]


def test_a_record_that_retracts_nothing_is_written_without_the_key(tmp_path):
    path = ledger.ledger_path(tmp_path)
    ledger.append(path, _record("FACT", 1))
    ledger.append(path, _record("FACT", 2, retracts=1))
    first, second = (json.loads(line) for line in path.read_text().splitlines())
    assert "retracts" not in first and second["retracts"] == 1


def test_records_read_back_in_the_order_written_and_the_last_of_an_id_wins(tmp_path):
    path = ledger.ledger_path(tmp_path)
    for n in range(5):
        ledger.append(path, _record("ASSUMPTION", n % 2, status="open" if n < 4 else "closed"))
    loaded = ledger.load(path)
    assert [f.iteration for f in loaded] == [0, 1, 0, 1, 0]
    assert {f.id: f.status for f in ledger.current(loaded)} == {"assumption-0": "closed", "assumption-1": "open"}


def test_a_line_that_is_not_a_record_is_skipped_and_the_rest_are_read(tmp_path):
    path = ledger.ledger_path(tmp_path)
    ledger.append(path, _record("FACT", 1))
    with path.open("a") as fh:
        fh.write('{"id": "x", "type": "FACT"}\n')  # no claim
        fh.write('["not", "a", "record"]\n')
        fh.write("# a comment\n\n")
    ledger.append(path, _record("FACT", 2))
    assert [f.id for f in ledger.load(path)] == ["fact-1", "fact-2"]


def test_a_record_appended_after_a_torn_line_is_still_read(tmp_path):
    """A crash in the middle of an append leaves half a line. The next record must not be lost with it."""
    path = ledger.ledger_path(tmp_path)
    ledger.append(path, _record("FACT", 1))
    with path.open("a") as fh:
        fh.write('{"id": "fact-2", "type": "FACT", "cla')  # the crash
    ledger.append(path, _record("DEAD_END", 3))
    assert [f.id for f in ledger.load(path)] == ["fact-1", "dead_end-3"]


def test_a_line_with_a_byte_that_is_not_utf8_is_skipped_like_any_damaged_line(tmp_path):
    """A write cut inside a multi-byte character (or one bad byte) is a damaged line; load's promise is that a bad
    line is skipped, not raised: the loop that reads it must not be taken down by it."""
    path = ledger.ledger_path(tmp_path)
    ledger.append(path, _record("FACT", 1))
    with path.open("ab") as fh:
        fh.write('{"id": "fact-2", "claim": "caf'.encode() + b"\xc3\n")  # cut inside a two-byte character
    ledger.append(path, _record("DEAD_END", 3))
    assert [f.id for f in ledger.load(path)] == ["fact-1", "dead_end-3"]


def test_a_record_with_one_bad_byte_in_its_text_is_still_read(tmp_path):
    """One byte that is not UTF-8 inside a record's text damages that text, not the record: the record is read, the
    byte replaced, and the records around it are read as well."""
    path = ledger.ledger_path(tmp_path)
    ledger.append(path, _record("FACT", 1))
    doc = {k: v for k, v in dataclasses.asdict(_record("FACT", 2)).items() if v is not None}
    with path.open("ab") as fh:
        fh.write(json.dumps({**doc, "claim": "claim 2 @"}).encode().replace(b"@", b"\xff") + b"\n")
    ledger.append(path, _record("DEAD_END", 3))
    got = ledger.load(path)
    assert [f.id for f in got] == ["fact-1", "fact-2", "dead_end-3"] and got[1].claim == "claim 2 \ufffd"
