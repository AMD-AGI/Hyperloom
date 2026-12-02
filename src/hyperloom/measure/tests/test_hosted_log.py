# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The hosted journal: what survives a crash, and what is refused instead of guessed."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from hyperloom.measure.hosted import STOPPED_RETURNCODE
from hyperloom.measure.hosted_log import (
    STATE_FINISHED,
    STATE_SENT,
    STATE_SUBMITTED,
    JournalCorrupt,
    MeasurementJournal,
    Record,
)


@contextmanager
def _umask(mask: int) -> Iterator[None]:
    previous = os.umask(mask)
    try:
        yield
    finally:
        os.umask(previous)


def _record(request_id: str = "r1", attempt: int = 1, state: str = STATE_SUBMITTED, **extra) -> Record:
    return Record(request_id, attempt, state, "sbx-1", "/out", "task", extra)


def test_the_newest_line_of_a_request_wins_and_attempts_count_up(tmp_path) -> None:
    journal = MeasurementJournal(tmp_path)
    journal.append(_record("a", 1))
    journal.append(_record("a", 1, STATE_FINISHED, verdict="x"))
    journal.append(_record("b", 1))
    assert journal.latest("a").state == STATE_FINISHED and journal.latest("a").extra == {"verdict": "x"}
    assert journal.next_attempt("a") == 2 and journal.next_attempt("b") == 2 and journal.next_attempt("new") == 1
    assert journal.latest("none") is None


def test_a_crash_that_cut_the_last_line_loses_only_that_line(tmp_path) -> None:
    journal = MeasurementJournal(tmp_path)
    journal.append(_record("a", 1))
    with open(journal.path, "ab") as handle:
        handle.write(b'{"request_id":"a","attem')
    assert [r.request_id for r in journal.records()] == ["a"]
    assert journal.latest("a").state == STATE_SUBMITTED


def test_an_unreadable_line_in_the_middle_is_refused_not_skipped(tmp_path) -> None:
    journal = MeasurementJournal(tmp_path)
    journal.append(_record("a", 1))
    with open(journal.path, "ab") as handle:
        handle.write(b"not json\n")
    journal.append(_record("b", 1))
    with pytest.raises(JournalCorrupt, match="line 2"):
        journal.records()


def test_a_complete_but_invalid_last_line_is_refused_too(tmp_path) -> None:
    journal = MeasurementJournal(tmp_path)
    journal.append(_record("a", 1))
    with open(journal.path, "ab") as handle:
        handle.write(b'{"state":"weird"}\n')
    with pytest.raises(JournalCorrupt):
        journal.records()


def test_sheets_are_kept_per_attempt_and_the_request_id_cannot_climb_out(tmp_path) -> None:
    journal = MeasurementJournal(tmp_path)
    journal.save_spec("req-1", 2, b"sheet")
    assert journal.load_spec("req-1", 2) == b"sheet"
    with pytest.raises(ValueError, match="not usable as a file name"):
        journal.save_spec("../escape", 1, b"x")


def test_the_stop_code_is_the_one_the_local_flow_uses() -> None:
    from hyperloom.orchestrator.actions.executors._subprocess_kill import ORCHESTRATOR_CANCELLED_RETURNCODE

    assert STOPPED_RETURNCODE == ORCHESTRATOR_CANCELLED_RETURNCODE


def test_the_journal_a_restarted_leg_re_attaches_from_is_the_group_s(tmp_path) -> None:
    tmp_path.chmod(0o2775)  # storage set up to be shared: setgid, group-writable, closed to others
    with _umask(0o077):  # the umask does not narrow it there
        journal = MeasurementJournal(tmp_path / "hosted")
        journal.append(_record("a", 1))

    assert stat.S_IMODE(journal.path.stat().st_mode) == 0o664
    assert stat.S_IMODE((tmp_path / "hosted").stat().st_mode) == 0o2775
    assert stat.S_IMODE((tmp_path / "hosted" / "specs").stat().st_mode) == 0o2775


@pytest.mark.parametrize("mask", [0o022, 0o002, 0o000], ids=["umask-022", "umask-002", "umask-000"])
def test_off_shared_storage_the_journal_stays_owner_only_whatever_the_umask(tmp_path, mask) -> None:
    tmp_path.chmod(0o755)  # not set up to be shared
    with _umask(mask):
        journal = MeasurementJournal(tmp_path / "hosted")
        journal.append(_record("a", 1))
        journal.append(_record("a", 2))

    assert stat.S_IMODE(journal.path.stat().st_mode) == 0o600


def test_a_sent_line_written_before_the_cache_offer_was_recorded_still_reads(tmp_path) -> None:
    journal = MeasurementJournal(tmp_path)
    journal.path.write_text(
        '{"attempt":1,"output_dir":"/out","request_id":"r1","sandbox_id":"sbx-1","state":"sent",'
        '"submitted_unix":1.5,"task_id":"task"}\n'
    )

    (record,) = journal.records()

    assert (record.state, record.sandbox_id, record.extra) == (STATE_SENT, "sbx-1", {"submitted_unix": 1.5})
    assert "jit_offered" not in record.extra and journal.latest("r1") == record
