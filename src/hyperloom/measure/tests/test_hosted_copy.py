# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Re-copying a result file whose copy out of the sandbox was cut: how often, how far apart, and when it stops."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from hyperloom.measure import hosted_copy
from hyperloom.measure.hosted_copy import DownloadIncomplete, copy_listed
from hyperloom.measure.manifest import ManifestFile
from hyperloom.sandbox.socket import SandboxGone, SandboxUnavailable

DATA = b"0123456789" * 10
ENTRY = ManifestFile(path="report/report.json", size=len(DATA), sha256="0" * 64)
SHORT = "short"
CUT = "cut"
GONE = "gone"
REFUSED = "refused"


class _Clock:
    """Seconds that pass only when the code waits, or when a copy is told to take some."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


class _Handle:
    """A sandbox whose copies go as scripted: ``SHORT`` (no error, fewer bytes), ``CUT`` (some bytes, then a transport
    error), ``GONE`` (the sandbox ended); a copy past the script is whole. Each copy takes ``copy_sec``."""

    def __init__(self, clock: _Clock, script: list[str], copy_sec: float = 0.0) -> None:
        self.clock, self.script, self.copy_sec = clock, list(script), copy_sec
        self.sources: list[str] = []

    def copy_out(self, path: str, dest: Path) -> int:
        self.sources.append(path)
        self.clock.now += self.copy_sec
        how = self.script.pop(0) if self.script else None
        if how == GONE:
            raise SandboxGone("the sandbox ended")
        if how == REFUSED:
            raise SandboxUnavailable("ConnectError: the stream never opened")
        data = DATA[:40] if how in (SHORT, CUT) else DATA
        dest.write_bytes(data)
        if how == CUT:
            raise SandboxUnavailable("ReadError: the stream broke off")
        return len(data)


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    clock_ = _Clock()
    monkeypatch.setattr(hosted_copy, "_sleep", clock_.sleep)
    monkeypatch.setattr(hosted_copy, "_monotonic", clock_)
    return clock_


def _copy(handle: _Handle, tmp_path: Path) -> Path:
    target = tmp_path / ENTRY.path
    target.parent.mkdir(parents=True, exist_ok=True)
    copy_listed(handle, "/out", ENTRY, target)
    return target


@pytest.mark.parametrize("cuts", [[SHORT, SHORT, SHORT], [CUT, CUT], [SHORT, CUT, SHORT, CUT]])
def test_a_file_cut_a_few_times_is_copied_again_from_the_same_sandbox_and_lands_whole(tmp_path, clock, cuts) -> None:
    handle = _Handle(clock, cuts)
    target = _copy(handle, tmp_path)
    assert target.read_bytes() == DATA
    assert handle.sources == ["/out/report/report.json"] * (len(cuts) + 1)
    assert clock.waits == [hosted_copy.backoff(n) for n in range(1, len(cuts) + 1)]


def test_the_waits_double_from_the_first_and_stop_at_the_cap() -> None:
    waits = [hosted_copy.backoff(n) for n in range(1, hosted_copy.RECOPIES + 1)]
    assert waits == [2, 4, 8, 16, 30, 30, 30]
    assert waits[0] == hosted_copy.BACKOFF_FIRST_SEC and max(waits) == hosted_copy.BACKOFF_MAX_SEC


@pytest.mark.parametrize(("how", "why"), [(SHORT, "it came back short"), (CUT, "the transfer broke off")])
def test_a_file_cut_on_every_copy_is_an_incomplete_download_after_every_re_copy(tmp_path, clock, caplog, how, why):
    copies = hosted_copy.RECOPIES + 1
    handle = _Handle(clock, [how] * copies)
    with caplog.at_level(logging.WARNING, logger=hosted_copy.__name__), pytest.raises(DownloadIncomplete) as raised:
        _copy(handle, tmp_path)
    assert len(handle.sources) == copies
    assert len(clock.waits) == hosted_copy.RECOPIES, "no wait after the last copy"
    exc = raised.value
    assert (exc.path, exc.received, exc.listed) == (ENTRY.path, 40, len(DATA))
    assert exc.why.startswith(f"{copies} copies in ") and why in exc.why
    said = [x.getMessage() for x in caplog.records]
    assert len(said) == copies
    assert said[0].startswith(f"{ENTRY.path}: copy 1 received 40 bytes, the manifest lists 100, 0.0 s in (")
    assert why in said[0] and said[0].endswith("copying it again in 2 s")
    assert said[-1].endswith("the download is incomplete")


def test_no_copy_starts_past_the_budget(tmp_path, clock) -> None:
    copy_sec = hosted_copy.DOWNLOAD_BUDGET_SEC / 3  # three slow copies spend the budget
    handle = _Handle(clock, [SHORT] * (hosted_copy.RECOPIES + 1), copy_sec=copy_sec)
    with pytest.raises(DownloadIncomplete) as raised:
        _copy(handle, tmp_path)
    assert len(handle.sources) == 3 < hosted_copy.RECOPIES + 1
    assert clock.now <= hosted_copy.DOWNLOAD_BUDGET_SEC + copy_sec
    assert raised.value.why.startswith("3 copies in ")


def test_an_ended_sandbox_is_not_copied_again(tmp_path, clock) -> None:
    handle = _Handle(clock, [SHORT, GONE])
    with pytest.raises(SandboxGone):
        _copy(handle, tmp_path)
    assert len(handle.sources) == 2 and clock.waits == [hosted_copy.BACKOFF_FIRST_SEC]


def test_a_file_that_is_not_there_is_not_copied_again(tmp_path, clock) -> None:
    class Missing(_Handle):
        def copy_out(self, path: str, dest: Path) -> int:
            self.sources.append(path)
            raise FileNotFoundError(path)

    handle = Missing(clock, [])
    with pytest.raises(FileNotFoundError):
        _copy(handle, tmp_path)
    assert len(handle.sources) == 1 and clock.waits == []


def test_a_copy_that_breaks_off_before_any_byte_counts_none_of_the_copy_before_it(tmp_path, clock) -> None:
    handle = _Handle(clock, [SHORT] + [REFUSED] * hosted_copy.RECOPIES)
    with pytest.raises(DownloadIncomplete) as raised:
        _copy(handle, tmp_path)
    assert raised.value.received == 0 and "the transfer broke off" in raised.value.why
    assert not (tmp_path / ENTRY.path).exists(), "no part of an earlier copy is left behind"
