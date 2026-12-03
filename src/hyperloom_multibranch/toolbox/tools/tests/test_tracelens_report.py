# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``tracelens`` tool runs TraceLens' split and perf report with no agent.

Its op shares are kernel shares of the raw GPU events of the trace's decode window and its prefill window, weighted by the
time each takes in a wave of the point's workload (``data/*_gpu_events.json.gz``, synthetic windows: see
``test_kernel_shares.py`` and ``final_probe.py``), not those of the window the perf report runs on, nor TraceLens'
aten-op table, which the fake perf report here still writes.
"""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from hyperloom_multibranch.contracts.blackboard.records import ToolResultPointer
from hyperloom_multibranch.toolbox.tools import JobStatus, ToolJobs, ToolRequest, tracelens_tool
from hyperloom_multibranch.toolbox.tools import tracelens_report as report
from hyperloom_multibranch.toolbox.tools.op_shares import DEGRADED_NOTICE, KERNEL_SHARES_NOTICE
from hyperloom_multibranch.toolbox.tools.tests import final_probe as probe
from hyperloom_multibranch.toolbox.tools.tests.sinks import RecordingSink

DATA = Path(__file__).parent / "data"
SPLITTER = "TraceLens.TraceUtils.split_trace.main"
#: One GPU kernel: what TraceLens' trace discovery needs to take a trace for one that ran on a card.
KERNEL_EVENT = {"cat": "kernel", "ph": "X", "name": "gemm", "ts": 1, "dur": 2}
CHUNK = "mixed_steady_state_prefill_1_prefilldecode_0_decode_31_bs16_conc4_t-TP-0.trace.json.gz"
OPS_SUMMARY = (
    "name,parent_module,total_direct_kernel_time_ms,Percentage (%)\n"
    "aten::mm,A,0.2,20.0\naten::mm,B,0.045,4.5\naten::copy_,C,0.19,19.0\naten::mul,D,0.1,10.0\n"
)
HINTS = {"split_conc": "4", "split_osl": "64", "split_r": "1", "split_isl": "256"}
#: The GPU label the session exports as ``GPU_TYPE``.
SESSION_LABEL = "mi355x"
ANALYSIS_JSON = {"report_info": {"mode": "deterministic-fallback", "trace_quality": "poor", "warnings": ["collapsed"]}}
#: What the fake splitter writes as the perf report's window: the root's prefill step, GEMM-led. The shares are
#: never its own, whatever the mode that picks it.
MIXED_WINDOW = "root_window"
CK_GEMM = probe.CK_GEMM
PAGED_ATTENTION = probe.PAGED_ATTENTION
DECODE, PREFILL = "decode", "prefill"


@dataclass(frozen=True)
class Window:
    """A fixture window the fake splitter writes as a phase's, and the steps it lists for it in ``execution_details.json``."""

    file: str
    chunk: str
    steps: tuple[dict[str, int], ...]


PROBE_DECODE = Window(probe.DECODE_WINDOW.name, probe.DECODE_CHUNK, tuple(probe.DECODE_ENTRY[1]))
PROBE_PREFILL = Window(probe.PREFILL_WINDOW.name, probe.PREFILL_CHUNK, tuple(probe.PREFILL_ENTRY[1]))


class Shell:
    """Stands in for ``run_with_session_kill``: writes what TraceLens' splitter and perf report would, records the argv.

    The splitter writes the perf report's ``chunk`` and the ``decode`` and ``prefill`` windows (the probe's excerpts
    unless a test names others, ``None`` for none), with its ``execution_details.json``.
    """

    def __init__(
        self,
        *,
        chunk: str | None = CHUNK,
        report_rc: int = 0,
        decode: Window | None = PROBE_DECODE,
        prefill: Window | None = PROBE_PREFILL,
    ) -> None:
        self.commands: list[list[str]] = []
        self._chunk, self._report_rc, self._windows = chunk, report_rc, (decode, prefill)

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.commands.append(cmd)
        assert Path(kwargs["cwd"]).is_dir() and kwargs["watch"].timeout == 3600
        if SPLITTER in cmd:
            out = Path(cmd[cmd.index("-o") + 1])
            out.mkdir(parents=True)
            if self._chunk:
                shutil.copy(DATA / f"{MIXED_WINDOW}_gpu_events.json.gz", out / self._chunk)
            details = []
            for window in filter(None, self._windows):
                shutil.copy(DATA / window.file, out / window.chunk)
                details.append({"output_path": str(out / window.chunk), "steps": list(window.steps)})
            (out / "execution_details.json").write_text(json.dumps(details), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        csvs = Path(cmd[cmd.index("--output_csvs_dir") + 1])
        csvs.mkdir(parents=True)
        (csvs / "ops_summary.csv").write_text(OPS_SUMMARY, encoding="utf-8")
        (csvs / "unified_perf_summary.csv").write_text("name\n", encoding="utf-8")
        Path(cmd[cmd.index("--output_xlsx_path") + 1]).write_bytes(b"xlsx")
        return subprocess.CompletedProcess(cmd, self._report_rc, "", "perf report blew up" if self._report_rc else "")


@dataclass
class Coverage:
    graph_under_recorded: bool
    graph_replay_fraction: float


def _module(monkeypatch: pytest.MonkeyPatch, name: str, **attributes: Any) -> None:
    module = types.ModuleType(name)
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)


@dataclass
class Rig:
    trace_input: Path
    shell: Shell
    trace: Path


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    """A profile directory beside its capture folder, TraceLens' checkout, and fakes for what needs a real TraceLens."""
    profile = tmp_path / "profile"
    (profile / "torch_trace" / "graph_capture_profile").mkdir(parents=True)
    trace = profile / "torch_trace" / "1.-TP-0.trace.json.gz"
    trace.write_bytes(gzip.compress(json.dumps({"traceEvents": [KERNEL_EVENT]}).encode()))
    (tmp_path / "TraceLens").mkdir()
    monkeypatch.setenv("TRACELENS_ROOT", str(tmp_path / "TraceLens"))
    monkeypatch.setenv("GPU_TYPE", SESSION_LABEL)
    shell = Shell()
    monkeypatch.setattr(report, "run_with_session_kill", shell)
    monkeypatch.setattr(report, "resolve_arch_json_path", lambda platform: tmp_path / f"{platform}.json")
    _module(monkeypatch, "TraceLens.Agent.Analysis.utils", check_graph_replay_coverage=lambda csv: Coverage(False, 0.0))
    return Rig(profile, shell, trace)


async def _run(tmp_path: Path, params: dict[str, Any], rig: Rig) -> tuple[JobStatus, ToolResultPointer, dict]:
    sink = RecordingSink()
    jobs = ToolJobs([tracelens_tool()], sink, tmp_path / "jobs", push_delay_seconds=0)
    request = {"trace_input": str(rig.trace_input), "commit_id": "c9", "profile_request_id": "r1", **params}
    job = jobs.submit(ToolRequest("tracelens", "b1", request), job_id="j1")
    status = await jobs.wait(job)
    record = json.loads((tmp_path / "jobs" / "j1" / "result.json").read_text(encoding="utf-8"))
    return status, sink.pointers[0], record


async def test_by_default_no_agent_runs_and_the_pointer_carries_the_graded_waves_kernel_shares(
    rig: Rig, tmp_path: Path
) -> None:
    """The perf report runs on the mixed window (here a GEMM-led prefill step); the shares are the decode window's and the
    prefill window's, weighted by the time a wave of the point's workload spends in each: paged attention leads."""
    probe.install_capture(rig.trace_input / "torch_trace" / "graph_capture_profile")
    status, pointer, record = await _run(tmp_path, probe.GRADED, rig)
    assert status is JobStatus.SUCCEEDED
    assert max(pointer.op_shares, key=pointer.op_shares.get) == PAGED_ATTENTION and "aten::mm" not in pointer.op_shares
    assert pointer.op_shares[PAGED_ATTENTION] == pytest.approx(27.0, abs=0.01)
    assert pointer.op_shares[f"{CK_GEMM} [DecoderMLP.MergedColumnParallelLinear]"] == pytest.approx(16.5, abs=0.01)
    assert 0 < len(pointer.op_shares) <= 50 and sum(pointer.op_shares.values()) == pytest.approx(100.0)
    assert (pointer.commit_id, pointer.profile_request_id) == ("c9", "r1")
    assert DEGRADED_NOTICE not in pointer.summary and "stands for the whole wave" not in pointer.summary
    split, perf = rig.shell.commands
    assert split[split.index("-o") + 1].endswith("/tracelens/trace_split")
    assert {"--find-steady-state", "--llm-inference"} <= set(split)
    assert [split[split.index(flag) + 1] for flag in ("--CONC", "--OSL", "--R")] == ["64", "1024", "1"]
    assert "--ISL" not in split  # the splitter does not take it; only the weights do
    assert perf[perf.index("--profile_json_path") + 1].endswith(CHUNK)
    assert perf[perf.index("--capture_folder") + 1].endswith("torch_trace/graph_capture_profile")
    assert perf[perf.index("--gpu_arch_json_path") + 1].endswith(f"{SESSION_LABEL}.json")
    assert {"--group_by_parent_module", "--enable_pseudo_ops", "--include_call_stack"} <= set(perf)
    result = record["result"]
    assert (result["route"], result["steady_state_mode"], result["graph_under_recorded"]) == ("report", "mixed", False)
    assert (result["steady_state_chunk"], result["split_hints"]) == (CHUNK, probe.GRADED)
    assert result["phase_fractions"] == {"prefill": 0.1, "decode": 0.9}
    windows = result["phase_windows"]
    assert (windows[PREFILL]["chunk"], windows[DECODE]["chunk"]) == (probe.PREFILL_CHUNK, probe.DECODE_CHUNK)
    assert (windows[PREFILL]["used"], windows[DECODE]["used"]) == (True, True)
    assert Path(result["ops_summary_path"]).read_text(encoding="utf-8") == OPS_SUMMARY  # copied next to result.json
    table = Path(result["kernel_shares_path"])
    assert table.parent == Path(result["ops_summary_path"]).parent.parent and table.is_file()  # copied back as well
    assert (result["excluded_events"], result["excluded_claimed_ms"], result["window_degraded_reason"]) == (0, 0.0, "")
    assert (result["phase_note"], windows[DECODE]["launcher_notes"]) == ("", [])


async def test_a_graph_collapsed_report_gets_the_degraded_fallback_and_keeps_the_windows_kernel_shares(
    rig: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TraceLens cannot map a graph replay's kernels to ops, but the window's own check found its kernels there: the
    kernel shares stand, marked as kernel shares."""

    def fallback(csv: Path, fraction: float) -> str:
        return f"# Deterministic Fallback Analysis {fraction}\n"

    def analysis_json(md: Path) -> Path:
        out = md.with_name("analysis.json")
        out.write_text(json.dumps(ANALYSIS_JSON), encoding="utf-8")
        return out

    _module(monkeypatch, "TraceLens.Agent.Analysis.utils", check_graph_replay_coverage=lambda csv: Coverage(True, 0.25))
    _module(monkeypatch, "TraceLens.Agent.Analysis.utils.deterministic_fallback", render_fallback_report=fallback)
    _module(monkeypatch, "TraceLens.Agent.Analysis.post_processing", render_analysis_json=analysis_json)
    status, pointer, record = await _run(tmp_path, probe.GRADED, rig)
    assert status is JobStatus.SUCCEEDED and pointer.op_shares and DEGRADED_NOTICE not in pointer.summary
    assert KERNEL_SHARES_NOTICE in pointer.summary and "deterministic-fallback" in pointer.summary
    assert record["result"]["graph_under_recorded"] is True
    assert Path(record["result"]["analysis_md_path"]).read_text(encoding="utf-8").startswith("# Deterministic Fallback")


@pytest.mark.parametrize("content", [b"chunk", b""])
async def test_a_window_that_cannot_be_read_fails_the_report_it_does_not_pass_it(
    rig: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    class Unreadable(Shell):
        def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
            done = super().__call__(cmd, **kwargs)
            if SPLITTER in cmd:
                (Path(cmd[cmd.index("-o") + 1]) / probe.PREFILL_CHUNK).write_bytes(content)
            return done

    monkeypatch.setattr(report, "run_with_session_kill", Unreadable())
    status, pointer, record = await _run(tmp_path, probe.GRADED, rig)
    assert status is JobStatus.FAILED and not pointer.op_shares
    assert record["result"]["error_class"] == "kernel_trace_unreadable"


async def test_a_perf_report_without_the_tables_the_coverage_check_reads_fails_the_report(
    rig: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class NoTables(Shell):
        def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
            done = super().__call__(cmd, **kwargs)
            if SPLITTER not in cmd:
                (Path(cmd[cmd.index("--output_csvs_dir") + 1]) / "ops_summary.csv").unlink()
            return done

    monkeypatch.setattr(report, "run_with_session_kill", NoTables())
    status, pointer, record = await _run(tmp_path, HINTS, rig)
    assert status is JobStatus.FAILED and not pointer.op_shares
    assert record["result"]["error_class"] == "perf_report_incomplete"


@pytest.mark.parametrize(
    ("params", "shell", "error_class"),
    [
        ({"split_conc": "many"}, Shell(), "invalid_split_hint"),
        ({"split_conc": "4.5"}, Shell(), "invalid_split_hint"),
        ({"split_osl": "0"}, Shell(), "invalid_split_hint"),
        ({"split_r": "1.5"}, Shell(), "invalid_split_hint"),
        ({"split_osl": "nan"}, Shell(), "invalid_split_hint"),
        ({"split_isl": "0"}, Shell(), "invalid_split_hint"),
        ({"split_isl": "long"}, Shell(), "invalid_split_hint"),
        ({}, Shell(chunk=None), "steady_state_chunk_missing"),
        ({}, Shell(report_rc=2), "tracelens_command_failed"),
    ],
)
async def test_a_step_that_fails_fails_the_job_with_its_reason(
    rig: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict, shell: Shell, error_class: str
) -> None:
    monkeypatch.setattr(report, "run_with_session_kill", shell)
    status, pointer, record = await _run(tmp_path, params, rig)
    assert status is JobStatus.FAILED and not pointer.op_shares
    assert record["result"]["error_class"] == error_class and record["result"]["error"] in pointer.summary


CAPTURE_SIDECAR = "EAGLEDraftExtendCudaGraphRunner_bs_16_rank0.json.gz"
#: The GPU events of a CUDA-graph capture sidecar of a speculative-decoding head's profile (``CAPTURE_SIDECAR``): a
#: graph capture launches the fills that set it up, and nothing of a serving step.
CAPTURE_KERNELS = [
    {
        "ph": "X",
        "cat": "kernel",
        "name": "void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, std::array<char*, 1ul> >"
        "(int, at::native::FillFunctor<long>, std::array<char*, 1ul>)",
        "pid": 8,
        "tid": 5,
        "ts": ts,
        "dur": dur,
        "args": {"device": 8, "stream": 5, "kind": "Dispatch Kernel", "grid": [1, 1, 1], "block": [256, 1, 1]},
    }
    for ts, dur in ((1000000.0, 4.5), (1000005.0, 3.5))
]


async def test_a_profile_of_graph_capture_sidecars_alone_is_refused_before_the_splitter_runs(
    rig: Rig, tmp_path: Path
) -> None:
    """What an analysis of a speculative-decoding head's profile can meet: no rank trace, only the boot's graph captures,
    whose few fill kernels would pass for a trace that ran on a card; the splitter would then find no window
    (``steady_state_chunk_missing``). The sidecar is refused by name and the splitter is not run on it."""
    rig.trace.unlink()
    sidecar = rig.trace_input / "torch_trace" / "graph_capture_profile" / CAPTURE_SIDECAR
    sidecar.write_bytes(gzip.compress(json.dumps({"traceEvents": CAPTURE_KERNELS}).encode()))
    status, pointer, record = await _run(tmp_path, HINTS, rig)
    assert status is JobStatus.FAILED and not pointer.op_shares and rig.shell.commands == []
    assert record["result"]["error_class"] == "trace_without_serving_steps"


async def test_the_trace_is_found_by_the_orchestrators_own_discovery_not_by_a_stand_in(
    rig: Rig, tmp_path: Path
) -> None:
    """Nothing here replaces ``discover_trace_inputs`` or ``count_gpu_kernel_events``: a directory is searched and a trace
    is taken only when it holds a GPU kernel (a trace without one is refused by name, a missing input likewise)."""
    status, _, record = await _run(tmp_path, HINTS, rig)
    assert status is JobStatus.SUCCEEDED and record["result"]["analysed_trace"] == rig.trace.name
    rig.trace.write_bytes(gzip.compress(json.dumps({"traceEvents": [{"cat": "cpu_op", "name": "aten::mm"}]}).encode()))
    status, _, record = await _run(tmp_path / "again", HINTS, rig)
    assert status is JobStatus.FAILED and record["result"]["error_class"] == "trace_without_gpu_kernels"
    status, _, record = await _run(tmp_path / "gone", {"trace_input": str(tmp_path / "no-such-profile")}, rig)
    assert status is JobStatus.FAILED and record["result"]["error_class"] == "trace_input_missing"
