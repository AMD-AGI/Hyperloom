# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a specialist may start from the MCP service: ``tracelens`` and ``roofline`` on its own branch's commit,
``kernel_tune`` on the landed output of a test, ``knob_tune`` on the pinned commit of a component the toolbox builds,
and ``upstream_pr_search`` on an upstream repository, those of them the toolbox's tool registry serves
(:attr:`AnalysisStarter.analysis_tools`).

The caller names the tool and its own parameters. The commit the analysis is about is never the caller's: it is the
head of the caller's branch in the experiment repository, read here. ``profile_request_id`` is kept only when the
blackboard holds a PROFILE test of that id of that commit's recipe, whichever branch asked for it: a profile describes
a recipe, and ``submit_test`` refuses a second profile of a recipe with the id of the first (``profile_exists``). The
trace and the trace splitter's workload hints are that profile test's own: the caller names neither. A point that names no
prompt and output length (an AgentX replay) has its phase windows weighted by the lengths the session's baseline
measured (:mod:`~.tools.baseline_lengths`), which the caller names no more than the hints. A ``kernel_tune`` request
names a test (``test_request_id``) and gets the directory its output landed in, resolved inside the session, from the
blackboard's record of it, never from the caller.
A ``knob_tune`` request is about the pinned commit its builds start from, not the branch's: it names the knob, the
keys, the values and the shapes, checked when it is asked for.
An ``upstream_pr_search`` request is about no commit and no test: it names a repository (one the rule pack lists) and what to
look for.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from hyperloom_multibranch.contracts.blackboard.interfaces import NotRecorded, RecordSearch, UnknownRequest
from hyperloom_multibranch.contracts.blackboard.records import TestRecord
from hyperloom_multibranch.contracts.repo import ExperimentRepo
from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.toolbox.tools.base import InvalidRequest, ToolRequest
from hyperloom_multibranch.toolbox.tools.baseline_lengths import baseline_lengths, prefix_cache_reading
from hyperloom_multibranch.toolbox.tools.kernel_tune import KERNEL_TUNE_TOOL, LANDED_PARAM, TEST_PARAM, check_params
from hyperloom_multibranch.toolbox.tools.knob_tune import KNOB_TUNE_TOOL
from hyperloom_multibranch.toolbox.tools.knob_tune import check_params as check_knob_params
from hyperloom_multibranch.toolbox.tools.op_shares import COMMIT_PARAM, PROFILE_REQUEST_PARAM
from hyperloom_multibranch.toolbox.tools.phase_mix import ISL_KEY, MEASURED_LENGTH_KEYS, OSL_KEY
from hyperloom_multibranch.toolbox.tools.roofline import ROOFLINE_TOOL, TRACELENS_TOOL
from hyperloom_multibranch.toolbox.tools.tracelens_report import WORKLOAD_HINTS, split_hint
from hyperloom_multibranch.toolbox.tools.tune_inputs import POINT_CONFIG_GLOB, read_point
from hyperloom_multibranch.toolbox.tools.upstream_pr import UPSTREAM_PR_TOOL, build_search

#: The tool that runs the framework's tests of the kernels a candidate changes against its code, on one card of an
#: idle node (a training session's).
KERNEL_CHECK_TOOL = "kernel_check"
KERNEL_CHECK_PARENT = "parent_commit"
KERNEL_CHECK_DELTA = "delta"
KERNEL_CHECK_SELECTORS = "selectors"
KERNEL_CHECK_TIMING = "timing"
#: The tool that runs a specialist's own command in a candidate's tree on one card of an idle node (a training
#: session's), for the experiments kernel work needs: microbenchmarks, a profiler over one op, a sweep of tile sizes.
GPU_RUN_TOOL = "gpu_run"
GPU_RUN_PARENT = "parent_commit"
GPU_RUN_DELTA = "delta"
GPU_RUN_COMMAND = "command"
GPU_RUN_TIMEOUT = "timeout_minutes"
GPU_RUN_DEFAULT_MINUTES = 15
GPU_RUN_MAX_MINUTES = 60
GPU_RUN_MAX_COMMAND = 20_000
#: The tool that tunes the GEMMs of a candidate's training run with hipBLASLt's runtime tuning, on every card of an idle
#: node (a training session's).
GEMM_TUNE_TOOL = "gemm_tune"
GEMM_TUNE_PARENT = "parent_commit"
GEMM_TUNE_DELTA = "delta"
#: The ceiling of what a specialist may start; the toolbox serves those of them its registry holds, never more.
ANALYSIS_TOOLS = (
    TRACELENS_TOOL,
    ROOFLINE_TOOL,
    KERNEL_TUNE_TOOL,
    KNOB_TUNE_TOOL,
    UPSTREAM_PR_TOOL,
    KERNEL_CHECK_TOOL,
    GPU_RUN_TOOL,
    GEMM_TUNE_TOOL,
)
CODE_TOOL_NOT_ALLOWED = "tool_not_allowed"
CODE_SERVER_OWNED_PARAM = "server_owned_param"
CODE_COMMIT_UNKNOWN = "commit_unknown"
CODE_PROFILE_UNVERIFIED = "profile_request_unverified"
CODE_PROFILE_REQUIRED = "profile_required"
CODE_NO_EXECUTOR = "no_tool_executor"
CODE_TOOL_UNAVAILABLE = "tool_unavailable_on_backend"
CODE_PROFILE_WITHOUT_TRACE = "profile_without_trace"
CODE_TEST_REQUIRED = "test_required"
CODE_TEST_UNKNOWN = "test_unknown"
CODE_TEST_WITHOUT_OUTPUT = "test_without_output"
TRACE_INPUT_PARAM = "trace_input"
SPLIT_HINT_PARAMS = tuple(key for _, key, _ in WORKLOAD_HINTS)
#: What the server sets from the branch's commit and the test or profile test a request names, never the caller.
_SERVER_OWNED_PARAMS = frozenset(
    {COMMIT_PARAM, PROFILE_REQUEST_PARAM, TRACE_INPUT_PARAM, LANDED_PARAM, *SPLIT_HINT_PARAMS, *MEASURED_LENGTH_KEYS}
)


class AnalysisStarter(Protocol):
    """What the MCP route calls; :class:`~hyperloom_multibranch.toolbox.toolbox.RealToolbox` implements it."""

    @property
    def analysis_tools(self) -> tuple[str, ...]:
        """The tools of :data:`ANALYSIS_TOOLS` this toolbox serves: the ones its tool registry holds, in that order."""

    async def submit_analysis(
        self, branch: str, tool: str, params: Mapping[str, Any], profile_request_id: str = ""
    ) -> str:
        """Start ``tool`` for ``branch`` on the branch's head commit and return the job id; raises RequestRejected."""

    async def analysis_result(self, branch: str, job_id: str) -> Mapping[str, Any]:
        """The result record of the job ``job_id``, its tool's whole result once it ended; raises LookupError for an
        id no job has and PermissionError for a job whose result does not go to ``branch``."""


async def _head(repo: ExperimentRepo, branch: str) -> str:
    try:
        head = await repo.head(branch)
    except Exception as exc:  # the repository knows no such branch, or cannot be read: there is no commit to profile
        raise RequestRejected(
            f"the head commit of branch {branch!r} cannot be read: {exc}", CODE_COMMIT_UNKNOWN
        ) from exc
    if not head:
        raise RequestRejected(f"branch {branch!r} has no head commit", CODE_COMMIT_UNKNOWN)
    return head


async def _verified_profile(
    records: RecordSearch | None, branch: str, commit: str, request_id: str
) -> TestRecord | None:
    """The PROFILE record ``request_id`` of the head ``commit`` of ``branch``, or ``None`` when no id was given.

    What a profile describes is a recipe, so any branch's profile of ``commit``'s recipe qualifies (``records.profiles``
    is the recipe identity ``profile_exists`` keys on); the branch that ran it does not matter. A profile of another
    recipe, or an id the blackboard holds no profile for, is refused.
    """
    if not request_id:
        return None
    found = await records.profiles(commit) if records is not None else ()
    for record in found:
        if record.request_id == request_id:
            return record
    raise RequestRejected(
        f"{request_id!r} is not a profile test of {commit}, the head commit of branch {branch!r}",
        CODE_PROFILE_UNVERIFIED,
    )


def _in_session(location: str | Path, root: Path) -> Path | None:
    """``location`` (relative to the session directory ``root``, or absolute) resolved with symlinks followed; ``None``
    when it does not lie inside ``root``."""
    resolved = (root / location).resolve()  # an absolute location replaces ``root`` in the join, then is checked
    return resolved if resolved.is_relative_to(root.resolve()) else None


def _trace_input(record: TestRecord, root: Path | None) -> str:
    """Where the host reads the trace of a verified PROFILE record: its ``profile_location``.

    The location is relative to the toolbox session directory (``root``), where landed test output lives
    (``tests/<request_id>/...``). A relative or absolute location that does not resolve (symlinks followed) to
    inside ``root`` is refused. Without a ``root`` the location is passed on unchanged.
    """
    location = record.result.profile_location if record.result is not None else ""
    if not location:
        raise RequestRejected(
            f"profile test {record.request_id!r} left no trace location to analyse", CODE_PROFILE_WITHOUT_TRACE
        )
    if root is None:
        return location
    resolved = _in_session(location, root)
    if resolved is None:
        raise RequestRejected(
            f"the trace location of profile test {record.request_id!r} leaves the session", CODE_PROFILE_WITHOUT_TRACE
        )
    return str(resolved)


def _point_envs(path: Path, root: Path) -> Mapping[str, Any]:
    """``benchmark.envs`` of the point YAML at ``path``; empty when it is not a plain file inside ``root`` that parses."""
    try:
        if not path.resolve().is_relative_to(root):
            return {}
    except OSError:
        return {}
    point = read_point(path)
    return point.envs if point is not None else {}


def point_split_hints(point: Path, root: Path) -> dict[str, str]:
    """The workload hints (the splitter's, and the prompt length the op shares are weighted by), by request key, read from
    the point YAML at ``point`` inside ``root``.

    A point that cannot be read, a missing variable or a value the splitter would not take gives no hint for it, and the
    splitter then picks its window without that hint (a report without the workload has no op shares to weight).
    """
    envs = _point_envs(point, root.resolve())
    found = {key: split_hint(flag, envs[name]) for flag, key, name in WORKLOAD_HINTS if name in envs}
    return {key: hint for key, hint in found.items() if hint is not None}


def _split_hints(record: TestRecord, root: Path | None) -> dict[str, str]:
    """The splitter's hints from the point the PROFILE ``record`` measured.

    The record's landed test directory (``output_dir``, relative to ``root``) holds the point YAML the profile test ran,
    in the signed bundle. A profile test runs one point: a directory without exactly one gives no hint.
    """
    if root is None or record.result is None or not record.result.output_dir:
        return {}
    directory = _in_session(record.result.output_dir, root)
    points = sorted(directory.glob(POINT_CONFIG_GLOB)) if directory is not None else []
    return point_split_hints(points[0], root) if len(points) == 1 else {}


async def _landed(records: RecordSearch, request_id: str, root: Path) -> Path | None:
    """The directory the test ``request_id`` landed in, inside the session ``root``; ``None`` when it landed none."""
    try:
        record = await records.record(request_id)
    except UnknownRequest:
        return None
    output = record.result.output_dir if record.result is not None else ""
    return _in_session(output, root) if output else None


async def _workload_hints(records: RecordSearch, record: TestRecord, root: Path | None) -> dict[str, str]:
    """The workload of the point the PROFILE ``record`` measured (:func:`_split_hints`) and, when it names no prompt and
    output length, the lengths the session's baseline measured with their source; none of them before the rule gate wrote
    the baseline, or when its reading lacks them."""
    hints = _split_hints(record, root)
    if ISL_KEY in hints and OSL_KEY in hints:
        return hints
    try:
        baseline = await records.baseline()
    except NotRecorded:
        return hints
    landed = [await _landed(records, request_id, root) for request_id in baseline.request_ids] if root else []
    return {**hints, **baseline_lengths(baseline.values, prefix_cache_reading(d for d in landed if d is not None))}


@dataclass(frozen=True)
class AnalysisAsk:
    """What the caller named: the branch (from its token), the tool, the tool's own params and a profile test id."""

    branch: str
    tool: str
    params: Mapping[str, Any] = field(default_factory=dict)
    profile_request_id: str = ""


async def analysis_request(
    repo: ExperimentRepo, records: RecordSearch | None, ask: AnalysisAsk, trace_root: Path | None = None
) -> ToolRequest:
    """The tool request for ``ask.branch``, its ``commit_id`` read from the repository; raises RequestRejected.

    With a verified ``profile_request_id`` the ``trace_input`` is the record's own trace (see :func:`_trace_input`,
    resolved against ``trace_root``); the caller never names one, because the trace must be that profile's. The same
    holds for the ``split_*`` hints tracelens' splitter takes: they are the workload of the point that profile measured
    (see :func:`_split_hints`), and for the lengths measured on the baseline that weight a point naming none
    (see :func:`_workload_hints`).
    """
    if ask.tool not in ANALYSIS_TOOLS:
        allowed = f"{', '.join(ANALYSIS_TOOLS[:-1])} and {ANALYSIS_TOOLS[-1]}"
        raise RequestRejected(f"a specialist starts only {allowed} here, not {ask.tool!r}", CODE_TOOL_NOT_ALLOWED)
    owned = sorted(_SERVER_OWNED_PARAMS & set(ask.params))
    if owned:
        raise RequestRejected(
            f"{', '.join(owned)} in params is set by the server (from the branch's own commit, or the test or profile "
            "test it names), not by the caller",
            CODE_SERVER_OWNED_PARAM,
        )
    if ask.tool == KERNEL_TUNE_TOOL:
        return await _tune_request(records, ask, trace_root)
    if ask.tool == UPSTREAM_PR_TOOL:
        return _pr_search_request(ask)
    if ask.tool == KNOB_TUNE_TOOL:
        return _knob_request(ask)
    if ask.tool == KERNEL_CHECK_TOOL:
        return _kernel_check_request(ask)
    if ask.tool == GPU_RUN_TOOL:
        return _gpu_run_request(ask)
    if ask.tool == GEMM_TUNE_TOOL:
        return ToolRequest(ask.tool, ask.branch, _candidate_tree(ask, GEMM_TUNE_PARENT, GEMM_TUNE_DELTA))
    if not ask.profile_request_id:
        raise RequestRejected(
            f"{ask.tool} reads the trace of a profile test: name the profile test with profile_request_id",
            CODE_PROFILE_REQUIRED,
        )
    commit = await _head(repo, ask.branch)
    record = await _verified_profile(records, ask.branch, commit, ask.profile_request_id)
    params = {**ask.params, COMMIT_PARAM: commit, PROFILE_REQUEST_PARAM: ask.profile_request_id}
    if records is not None and record is not None:
        params[TRACE_INPUT_PARAM] = _trace_input(record, trace_root)
        if ask.tool == TRACELENS_TOOL:
            params.update(await _workload_hints(records, record, trace_root))
    return ToolRequest(ask.tool, ask.branch, params)


def _kernel_check_request(ask: AnalysisAsk) -> ToolRequest:
    """The ``kernel_check`` request: the parent commit and delta of the candidate to check, and the tests to run
    (by default the tests its delta writes). The tool plans the candidate when it runs."""

    if ask.profile_request_id:
        raise RequestRejected(f"{KERNEL_CHECK_TOOL} reads no profile test: leave profile_request_id out")
    parent, delta = ask.params.get(KERNEL_CHECK_PARENT), ask.params.get(KERNEL_CHECK_DELTA)
    selectors = ask.params.get(KERNEL_CHECK_SELECTORS, [])
    if not isinstance(parent, str) or not parent:
        raise RequestRejected(f"{KERNEL_CHECK_TOOL} checks a candidate: name its {KERNEL_CHECK_PARENT}")
    if not isinstance(delta, Mapping):
        raise RequestRejected(f"{KERNEL_CHECK_TOOL} checks a candidate: give its {KERNEL_CHECK_DELTA} (worktree_patch)")
    if not isinstance(selectors, list) or not all(isinstance(item, str) and item for item in selectors):
        raise RequestRejected(f"{KERNEL_CHECK_SELECTORS} is a list of tests to run (pytest selectors in Primus-Turbo)")
    timing = ask.params.get(KERNEL_CHECK_TIMING, True)
    if not isinstance(timing, bool):
        raise RequestRejected(f"{KERNEL_CHECK_TIMING} is true (time the kernels against the parent's) or false")
    return ToolRequest(
        ask.tool, ask.branch, {**ask.params, KERNEL_CHECK_SELECTORS: selectors, KERNEL_CHECK_TIMING: timing}
    )


def _gpu_run_request(ask: AnalysisAsk) -> ToolRequest:
    """The ``gpu_run`` request: the candidate's tree to run in (its parent commit and, optionally, its delta), the
    command and how long it may take."""

    tree = _candidate_tree(ask, GPU_RUN_PARENT, GPU_RUN_DELTA)
    command = ask.params.get(GPU_RUN_COMMAND)
    minutes = ask.params.get(GPU_RUN_TIMEOUT, GPU_RUN_DEFAULT_MINUTES)
    if not isinstance(command, str) or not command.strip() or len(command) > GPU_RUN_MAX_COMMAND:
        raise RequestRejected(
            f"{GPU_RUN_COMMAND} is the shell command to run, at most {GPU_RUN_MAX_COMMAND} characters"
        )
    if isinstance(minutes, bool) or not isinstance(minutes, int) or not 1 <= minutes <= GPU_RUN_MAX_MINUTES:
        raise RequestRejected(f"{GPU_RUN_TIMEOUT} is a whole number of minutes from 1 to {GPU_RUN_MAX_MINUTES}")
    return ToolRequest(ask.tool, ask.branch, {**tree, GPU_RUN_COMMAND: command, GPU_RUN_TIMEOUT: minutes})


def _candidate_tree(ask: AnalysisAsk, parent_key: str, delta_key: str) -> dict[str, Any]:
    """The candidate tree a tool runs in: its parent commit and, optionally, its delta."""

    if ask.profile_request_id:
        raise RequestRejected(f"{ask.tool} reads no profile test: leave profile_request_id out")
    parent, delta = ask.params.get(parent_key), ask.params.get(delta_key, {})
    if not isinstance(parent, str) or not parent:
        raise RequestRejected(f"{ask.tool} runs in a candidate's tree: name its {parent_key}")
    if not isinstance(delta, Mapping):
        raise RequestRejected(f"{delta_key} is the candidate's delta (worktree_patch), or leave it out")
    return {parent_key: parent, delta_key: dict(delta)}


def _knob_request(ask: AnalysisAsk) -> ToolRequest:
    """The ``knob_tune`` request: the caller's sweep, checked now so a sweep that can never run is refused."""
    if ask.profile_request_id:
        raise RequestRejected(f"{KNOB_TUNE_TOOL} reads no profile test: leave profile_request_id out")
    try:
        check_knob_params(ask.params)
    except InvalidRequest as exc:
        raise RequestRejected(str(exc)) from None
    return ToolRequest(ask.tool, ask.branch, dict(ask.params))


def _pr_search_request(ask: AnalysisAsk) -> ToolRequest:
    """The ``upstream_pr_search`` request: the caller's search, checked now so a search that can never run is refused."""
    if ask.profile_request_id:
        raise RequestRejected(f"{UPSTREAM_PR_TOOL} reads no profile test: leave profile_request_id out")
    try:
        build_search(ask.params)
    except InvalidRequest as exc:
        raise RequestRejected(str(exc)) from None
    return ToolRequest(ask.tool, ask.branch, dict(ask.params))


async def _tune_request(records: RecordSearch | None, ask: AnalysisAsk, root: Path | None) -> ToolRequest:
    """The ``kernel_tune`` request: the caller's parameters and the directory the named test's output landed in.

    The test must be one the blackboard holds a result for with an output directory inside the session ``root``; its server
    logs are read by the tool when it runs, with no card held, and a test that landed none is a failure of that job.
    """
    try:
        check_params(ask.params)
    except InvalidRequest as exc:
        raise RequestRejected(str(exc)) from None
    test_id = str(ask.params.get(TEST_PARAM) or "")
    if not test_id:
        raise RequestRejected(
            f"{KERNEL_TUNE_TOOL} reads the output of a test: name it with {TEST_PARAM}", CODE_TEST_REQUIRED
        )
    if records is None or root is None:
        raise RequestRejected("this toolbox cannot read the landed output of a test", CODE_TEST_WITHOUT_OUTPUT)
    try:
        record = await records.record(test_id)
    except UnknownRequest:
        raise RequestRejected(f"the blackboard holds no test {test_id!r}", CODE_TEST_UNKNOWN) from None
    landed = _in_session(record.result.output_dir, root) if record.result and record.result.output_dir else None
    if landed is None or not landed.is_dir():
        raise RequestRejected(f"test {test_id!r} has no landed output to read", CODE_TEST_WITHOUT_OUTPUT)
    return ToolRequest(ask.tool, ask.branch, {**ask.params, LANDED_PARAM: str(landed)})


__all__ = [
    "ANALYSIS_TOOLS",
    "KERNEL_CHECK_DELTA",
    "KERNEL_CHECK_PARENT",
    "KERNEL_CHECK_SELECTORS",
    "KERNEL_CHECK_TIMING",
    "KERNEL_CHECK_TOOL",
    "GPU_RUN_COMMAND",
    "GPU_RUN_DELTA",
    "GPU_RUN_PARENT",
    "GPU_RUN_TIMEOUT",
    "GPU_RUN_TOOL",
    "AnalysisAsk",
    "AnalysisStarter",
    "analysis_request",
]
