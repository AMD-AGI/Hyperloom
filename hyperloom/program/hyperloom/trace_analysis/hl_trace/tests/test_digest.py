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
from typing import Any

import pytest

from hyperloom.trace_analysis.hl_trace.digest import WHOLE, analyse, write_digest
from hyperloom.trace_analysis.hl_trace.phase_mix import Workload
from hyperloom.trace_analysis.hl_trace.steps import DECODE, PREFILL
from hyperloom.trace_analysis.hl_trace.tests import final_probe as probe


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


def module_naming_step(
    name: str, start: float, call: str, module: str | None = "MLP.Down", **said: float
) -> list[dict[str, Any]]:
    """A step of 100 us as ruppell writes it: its one kernel names its module, launched inside a frame of another name.
    Without a ``module`` it is of a graph whose replays ruppell could not join to the capture."""
    host = {"ph": "X", "pid": 1, "tid": 1, "ts": start + 5.0, "dur": 1.0}
    ids = {"correlation": int(start) + 1, "External id": int(start) + 1}
    return [
        {**host, "cat": "user_annotation", "name": name, "ts": start, "dur": 100.0, "args": {"gpu_us": 90.0, **said}},
        {**host, "cat": "python_function", "name": f"nn.Module: model.layers.{int(start)}.mlp"},
        {**host, "cat": "cpu_op", "name": "aten::mm" if module else "unattributed", "args": ids},
        {**host, "cat": "cuda_runtime", "name": call, "args": ids},
        {**host, "cat": "kernel", "name": "gemm", "dur": 90.0, "args": {**ids, "stream": 7, "module": module}},
    ]


def test_a_trace_that_names_modules_and_step_times_is_read_by_what_it_names(tmp_path: Path) -> None:
    """A prefill step, 300 us of idle and two decode steps of a server that drafts."""
    trace = tmp_path / "rank0.json"
    events = [
        *module_naming_step("step[EXTEND bs=1 toks=16]", 0.0, "hipLaunchKernel"),
        *module_naming_step("step[VERIFY bs=1]", 400.0, "hipGraphLaunch [node 0]"),
        *module_naming_step("step[VERIFY bs=1]", 500.0, "hipGraphLaunch [node 0]"),
    ]
    trace.write_text(json.dumps({"traceEvents": events}))

    digest = analyse(trace, workload=Workload(conc=1, isl=16, osl=1), card=None)

    assert [row.module for name in (PREFILL, DECODE) for row in digest.phases[name].rows] == ["MLP.Down"] * 2
    assert digest.coverage.graph_replayed == pytest.approx(2 / 3)
    codes = [w.code for w in digest.warnings]
    assert codes == ["speculative_decoding", "low_with_shapes"], "no replay lacks a capture"
    assert digest.mix.fractions[DECODE] == pytest.approx(0.5) and not digest.mix.degraded_reason
    assert digest.timeline.span_ms == pytest.approx(0.59)


def test_a_replay_without_a_capture_takes_no_label_from_an_eager_kernel_of_its_name(tmp_path: Path) -> None:
    """vLLM's decode step: the replayed GEMMs are the layers', and the one eager GEMM of their name is ``lm_head``'s."""
    host = {"ph": "X", "pid": 1, "tid": 1, "ts": 20.0, "dur": 2.0}
    gemm = {**host, "cat": "kernel", "name": "Cijk_Ailk_Bljk_BBS_BH", "dur": 10.0}
    replay, eager = {"correlation": 1, "stream": 7}, {"correlation": 2, "External id": 2, "stream": 7}
    events = [
        {**host, "cat": "user_annotation", "name": "execute_context_0(sq0)_generation_8(sq8)", "ts": 0.0, "dur": 90.0},
        {**host, "cat": "cuda_runtime", "name": "hipGraphLaunch", "ts": 10.0, "args": replay},
        {**host, "cat": "python_function", "name": "nn.Module: LogitsProcessor_0"},
        {**host, "cat": "cpu_op", "name": "aten::mm", "args": eager},
        {**host, "cat": "cuda_runtime", "name": "hipLaunchKernel", "args": eager},
        {**gemm, "ts": 30.0, "args": replay},
        {**gemm, "ts": 40.0, "args": replay},
        {**gemm, "ts": 50.0, "args": eager},
    ]
    (tmp_path / "rank0.json").write_text(json.dumps({"traceEvents": events}))

    digest = analyse(tmp_path / "rank0.json", workload=None, card=None)

    rows = [(row.module, row.op, row.count) for row in digest.phases[DECODE].rows]
    assert rows == [("", "", 2), ("LogitsProcessor", "aten::mm", 1)]
    assert digest.coverage.graph_labelled == 0.0
