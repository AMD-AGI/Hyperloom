# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a trace input resolves to, and what an unreadable candidate costs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.trace_analysis._trace_inputs import (
    _trace_file_size,
    discover_trace_inputs,
)


def _kernel_event(name: str = "gemm") -> dict:
    return {"name": name, "cat": "kernel", "dur": 1.0}


def _write_trace(path: Path, events: list[dict]) -> Path:
    path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    return path


def test_a_size_that_cannot_be_read_is_zero(tmp_path: Path):
    """Size orders the candidates, so a path that cannot be stat'd sorts last instead of failing the run."""
    assert _trace_file_size(tmp_path / "gone.json") == 0


def test_a_missing_trace_input_names_itself(tmp_path: Path):
    """Neither a file nor a directory: the operator gets the path they passed, not a later shape error."""
    missing = tmp_path / "gone"
    with pytest.raises(FileNotFoundError, match="trace_input does not exist"):
        discover_trace_inputs(missing)


def test_an_empty_capture_directory_is_a_failure_not_an_empty_list(tmp_path: Path):
    """An empty directory is a capture that did not happen; every reader downstream expects at least one file."""
    empty = tmp_path / "capture"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no trace files found"):
        discover_trace_inputs(empty)


def test_a_single_file_resolves_to_itself(tmp_path: Path):
    """The file route is the one an operator uses by hand, and it reports the type the reports record."""
    trace = _write_trace(tmp_path / "one.json", [_kernel_event()])
    resolved = discover_trace_inputs(trace)
    assert resolved.input_type == "file"
    assert resolved.files == [trace]


def test_a_directory_resolves_to_its_lowest_rank_trace_first_whatever_the_sizes(tmp_path: Path):
    for name, size in (("1.2-TP-1.trace.json.gz", 9000), ("1.2-TP-0.trace.json.gz", 10), ("rank_10.json", 99999)):
        (tmp_path / name).write_bytes(b"x" * size)

    assert [path.name for path in discover_trace_inputs(tmp_path).files][:2] == [
        "1.2-TP-0.trace.json.gz",
        "1.2-TP-1.trace.json.gz",
    ]
