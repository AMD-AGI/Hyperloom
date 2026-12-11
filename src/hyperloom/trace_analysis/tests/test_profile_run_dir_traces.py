# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The profile executor and the capture classifier read a run_dir's three trace directories apart."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from hyperloom.trace_analysis import is_capture_fragment
from inference_suite.contracts import RunLayout
from inference_suite.contracts.layout import CAPTURE_TRACE_DIRS


def _trace(path: Path, events: list[dict], pad: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump({"traceEvents": events, "pad": "x" * pad}, fh)
    return path


def _run_dir(tmp_path: Path) -> RunLayout:
    layout = RunLayout(tmp_path / "round-000")
    layout.root.mkdir()
    layout.report.write_text("{}", encoding="utf-8")
    return layout


@pytest.mark.parametrize("capture_dir", CAPTURE_TRACE_DIRS)
def test_a_run_dir_capture_sidecar_is_never_a_serving_step(tmp_path: Path, capture_dir: str) -> None:
    layout = _run_dir(tmp_path)
    step = layout.profile_torch_trace / "rank0.pt.trace.json.gz"
    sidecar = layout.profile_dir / capture_dir / "rank0.pt.trace.json.gz"

    for root in (layout.root, layout.profile_dir, None):
        assert not is_capture_fragment(step, root)
        assert is_capture_fragment(sidecar, root)
