# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The record of the jobs a job opens as it runs (``hyperloom/workflow/subjobs.py``): a job is opened once under
its name, told its words in order and ended once; the record is read back whole, and the names by the time each
was opened."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.workflow import steps, subjobs


def _at(monkeypatch: pytest.MonkeyPatch, *times: str) -> None:
    """Make the record's clock read ``times`` in turn, and the last of them from then on."""
    left = list(times)
    monkeypatch.setattr(steps, "now", lambda: left.pop(0) if len(left) > 1 else left[0])


def test_an_opened_job_has_a_folder_under_the_job_that_opened_it_with_what_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _at(monkeypatch, "2030-01-01T00:00:00Z")

    job = subjobs.open_job(tmp_path, "b01", {"origin": "first_batch", "k": 2})

    assert job == tmp_path / "jobs" / "b01" == subjobs.folder_of(tmp_path, "b01")
    opened = {"name": "b01", "opened": "2030-01-01T00:00:00Z", "origin": "first_batch", "k": 2}
    assert json.loads((job / "opened.json").read_text()) == opened
    assert subjobs.read_job(job) == {"opened": opened, "words": [], "ended": None}
    assert sorted(path.name for path in job.iterdir()) == ["opened.json"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["jobs"], "nothing of a plan, a pin or a booking"


def test_a_job_is_told_its_words_in_order_and_ended_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _at(monkeypatch, "T0", "T1", "T2", "T3")
    job = subjobs.open_job(tmp_path, "b01", {})

    subjobs.tell(job, {"k": 1})
    subjobs.tell(job, {"k": 3})
    subjobs.end_job(job, {"cause": "judge", "reason": "flat"})

    record = subjobs.read_job(job)
    assert record["words"] == [{"at": "T1", "k": 1}, {"at": "T2", "k": 3}]
    assert record["ended"] == {"ended": "T3", "cause": "judge", "reason": "flat"}
    assert (job / "words.jsonl").read_text().count("\n") == 2, "a line a word"
    with pytest.raises(subjobs.Refused, match="has ended"):
        subjobs.end_job(job, {"cause": "session_end"})
    with pytest.raises(subjobs.Refused, match="has ended"):
        subjobs.tell(job, {"k": 2})
    assert subjobs.read_job(job) == record, "a refused call writes nothing"


def test_a_name_is_opened_once_also_after_its_job_ended(tmp_path: Path) -> None:
    job = subjobs.open_job(tmp_path, "b01", {"k": 2})

    with pytest.raises(subjobs.Refused, match="opened already"):
        subjobs.open_job(tmp_path, "b01", {"k": 3})
    subjobs.end_job(job, {})
    with pytest.raises(subjobs.Refused, match="opened already"):
        subjobs.open_job(tmp_path, "b01", {})

    assert subjobs.read_job(job)["opened"]["k"] == 2


@pytest.mark.parametrize("call", ["tell", "end_job", "read_job"])
def test_a_job_that_was_never_opened_is_not_told_ended_or_read(tmp_path: Path, call: str) -> None:
    job = subjobs.folder_of(tmp_path, "b07")
    given = () if call == "read_job" else ({},)

    with pytest.raises(subjobs.Refused, match="no job was opened"):
        getattr(subjobs, call)(job, *given)

    assert not job.exists()


@pytest.mark.parametrize("name", ["", ".", "..", "b01/x", "/b01"])
def test_a_name_that_is_not_one_part_of_a_path_names_no_job(tmp_path: Path, name: str) -> None:
    with pytest.raises(subjobs.Refused, match="names no job"):
        subjobs.open_job(tmp_path, name, {})

    assert list(tmp_path.iterdir()) == []


def test_the_jobs_of_a_job_are_named_by_the_time_each_was_opened_and_those_of_one_second_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert subjobs.jobs_of(tmp_path) == []
    _at(monkeypatch, "2030-01-01T00:00:01Z", "2030-01-01T00:00:02Z", "2030-01-01T00:00:02Z")

    for name in ("integrator-1", "b02", "b01"):
        subjobs.open_job(tmp_path, name, {})
    subjobs.end_job(subjobs.folder_of(tmp_path, "b02"), {})
    (tmp_path / "jobs" / "half-made").mkdir()

    assert subjobs.jobs_of(tmp_path) == ["integrator-1", "b01", "b02"], "an ended job is still one the job opened"


def test_a_callers_key_does_not_replace_the_records_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _at(monkeypatch, "T0", "T1", "T2")

    job = subjobs.open_job(tmp_path, "b01", {"name": "another", "opened": "never", "k": 2})
    subjobs.tell(job, {"at": "never", "k": 1})
    subjobs.end_job(job, {"ended": "never", "cause": "judge"})

    record = subjobs.read_job(job)
    assert record["opened"] == {"name": "b01", "opened": "T0", "k": 2}
    assert record["words"] == [{"at": "T1", "k": 1}]
    assert record["ended"] == {"ended": "T2", "cause": "judge"}
