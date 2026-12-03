# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A digest reads one rank trace and writes what its consumers read: the phases, the op tables, the coverage and the
graded wave's shares.

The trace is the probe's two eager prefill steps followed by its four decode steps served as graph replays
(``final_probe.py``), one profile as a server would record it, with the graph capture beside it.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from hyperloom.orchestrator.trace_analysis.hl_trace.digest import WHOLE, analyse, write_digest
from hyperloom.orchestrator.trace_analysis.hl_trace.phase_mix import Workload
from hyperloom.orchestrator.trace_analysis.hl_trace.steps import DECODE, PREFILL
from hyperloom.orchestrator.trace_analysis.hl_trace.tests import final_probe as probe


@pytest.fixture
def profile(tmp_path: Path) -> Path:
    return probe.write_profile(tmp_path)


def test_a_digest_splits_the_trace_by_phase_labels_every_kernel_and_writes_what_its_consumers_read(
    profile: Path, tmp_path: Path
) -> None:
    digest = analyse(profile, workload=Workload(conc=64, isl=1024, osl=1024), card=None)
    files = write_digest(digest, tmp_path / "out")

    assert {name: phase.steps for name, phase in digest.phases.items()} == {PREFILL: 2, DECODE: 4}
    assert digest.phases[PREFILL].tokens == 32768 and dict(digest.phases[DECODE].batch_sizes) == {64: 4}
    assert digest.coverage.stepped == pytest.approx(1.0) and digest.coverage.graph_labelled == 1.0
    assert digest.coverage.with_module > 0.95
    assert [w.code for w in digest.warnings] == ["low_with_shapes"], "the synthetic trace records no host op"
    assert digest.mix.fractions[PREFILL] == pytest.approx(0.1, abs=0.02), "the probe's wave is a tenth prefill"
    decode_rows = digest.phases[DECODE].rows
    assert {row.module for row in decode_rows if row.label == probe.CK_GEMM} == {
        "DecoderMLP.MergedColumnParallelLinear",
        "DecoderMLP.RowParallelLinear",
        "DecoderAttention.QKVParallelLinear",
        "DecoderAttention.RowParallelLinear",
    }

    summary = json.loads(files.summary.read_text())
    assert set(summary) >= {"trace", "timeline", "coverage", "warnings", "phases", "gemm_shapes"}
    assert summary["timeline"]["busy_ms"] <= summary["timeline"]["span_ms"]
    with files.ops.open() as handle:
        ops = list(csv.DictReader(handle))
    assert {row["phase"] for row in ops} == {PREFILL, DECODE}
    assert sum(float(row["percent"]) for row in ops if row["phase"] == DECODE) == pytest.approx(100.0, abs=0.01)
    markdown = files.markdown.read_text()
    assert "## Executive Summary" in markdown and str(digest.trace) in markdown
    assert files.kernel_shares is not None and files.kernel_shares.is_file()


def test_a_trace_without_step_annotations_is_one_window_and_the_digest_says_so(tmp_path: Path) -> None:
    events = [e for e in probe.window_events(probe.PREFILL_WINDOW) if e.get("cat") != "user_annotation"]
    trace = tmp_path / "trace.json.gz"
    with gzip.open(trace, "wt") as handle:
        json.dump({"traceEvents": events}, handle)

    digest = analyse(trace, workload=None, card=None)

    assert list(digest.phases) == [WHOLE] and digest.mix.degraded_reason
    assert "no_step_annotations" in {warning.code for warning in digest.warnings}
