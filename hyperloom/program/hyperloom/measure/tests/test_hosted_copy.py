# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Copying a result file out of the sandbox: one copy, held to the size the manifest lists."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.measure.hosted_copy import DownloadIncomplete, copy_listed
from hyperloom.measure.manifest import ManifestFile
from hyperloom.sandbox.socket import SandboxGone

DATA = b"0123456789" * 10
ENTRY = ManifestFile(path="report/report.json", size=len(DATA), sha256="0" * 64)


class _Handle:
    """A sandbox whose copy of the file brings ``data``, or raises ``error``."""

    def __init__(self, data: bytes = DATA, error: Exception | None = None) -> None:
        self.data, self.error = data, error
        self.sources: list[str] = []

    def copy_out(self, path: str, dest: Path) -> int:
        self.sources.append(path)
        if self.error is not None:
            raise self.error
        dest.write_bytes(self.data)
        return len(self.data)


def _copy(handle: _Handle, tmp_path: Path) -> Path:
    target = tmp_path / ENTRY.path
    target.parent.mkdir(parents=True, exist_ok=True)
    copy_listed(handle, "/out", ENTRY, target)  # type: ignore[arg-type]
    return target


def test_a_file_of_the_listed_size_lands_from_one_copy(tmp_path) -> None:
    handle = _Handle()
    assert _copy(handle, tmp_path).read_bytes() == DATA
    assert handle.sources == ["/out/report/report.json"]


@pytest.mark.parametrize("data", [DATA[:40], DATA + b"more"], ids=["short", "long"])
def test_a_file_of_another_size_than_listed_is_an_incomplete_download_and_is_not_copied_again(tmp_path, data) -> None:
    handle = _Handle(data)
    with pytest.raises(DownloadIncomplete) as raised:
        _copy(handle, tmp_path)
    exc = raised.value
    assert (exc.path, exc.received, exc.listed) == (ENTRY.path, len(data), len(DATA))
    assert str(exc) == f"{ENTRY.path}: {len(data)} bytes received, the manifest lists {len(DATA)}"
    assert len(handle.sources) == 1


@pytest.mark.parametrize("error", [SandboxGone("the sandbox ended"), FileNotFoundError("/out/report/report.json")])
def test_an_ended_sandbox_and_a_file_that_is_not_there_are_not_incomplete_downloads(tmp_path, error) -> None:
    handle = _Handle(error=error)
    with pytest.raises(type(error)):
        _copy(handle, tmp_path)
    assert len(handle.sources) == 1
