# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a specialist may start from the MCP service: ``trace`` on its own branch's commit and ``knob_tune`` on the
pinned commit of a component the toolbox builds, those of them the toolbox's tool registry serves
(:attr:`AnalysisStarter.analysis_tools`).

:func:`analysis_request` turns what the caller named, the tool and its own parameters, into the tool's request, and
refuses one that names what is the server's to set. A ``knob_tune`` request is the caller's sweep as it is, checked
when it is asked for: it is about the pinned commit its builds start from, not the branch's, and reads no profile test.

A ``trace`` request is about a profile test, which it must name. The commit the analysis is about is never the
caller's: it is the head of the caller's branch in the experiment repository, read here. The profile test must be one
the blackboard holds of that commit's recipe, whichever branch asked for it: a profile describes a recipe, and
``submit_test`` refuses a second profile of a recipe with the id of the first (``profile_exists``). The trace and the
workload hints of its graded wave are that profile test's own, read from its record and from the point it landed in
the session directory: the caller names neither. A point that names no prompt and output length (an AgentX replay) has
its phase windows weighted by the lengths the session's baseline measured (:mod:`~.tools.baseline_lengths`), which the
caller names no more than the hints.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

from hyperloom.contracts.toolbox import RejectionCode
from hyperloom.common.benchmark_config import read_benchmark_point
from hyperloom.contracts.blackboard.interfaces import NotRecorded, RecordSearch, UnknownRequest
from hyperloom.contracts.blackboard.records import TestRecord
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.toolbox.tools.base import InvalidRequest, ToolRequest
from hyperloom.toolbox.tools.baseline_lengths import baseline_lengths, prefix_cache_reading
from hyperloom.toolbox.tools.knob_tune import KNOB_TUNE_TOOL
from hyperloom.toolbox.tools.knob_tune import check_params as check_knob_params
from hyperloom.toolbox.tools.op_shares import COMMIT_PARAM, PROFILE_REQUEST_PARAM
from hyperloom.trace_analysis.hl_trace.phase_mix import ISL_KEY, MEASURED_LENGTH_KEYS, OSL_KEY
from hyperloom.toolbox.tools.trace import TRACE_TOOL, WORKLOAD_HINTS, split_hint

#: The ceiling of what a specialist may start; the toolbox serves those of them its registry holds, never more.
ANALYSIS_TOOLS = (TRACE_TOOL, KNOB_TUNE_TOOL)
_TRACE_INPUT_PARAM = "trace_input"
#: The YAML the grid runner wrote for each point a test ran, in the test's landed directory.
_POINT_CONFIG_GLOB = "variant_*/config.yaml"
_POINT_CONFIG_MAX_BYTES = 1 << 20
#: What the server sets from the branch's commit and the profile test a request names, never the caller.
_SERVER_OWNED_PARAMS = frozenset(
    {
        COMMIT_PARAM,
        PROFILE_REQUEST_PARAM,
        _TRACE_INPUT_PARAM,
        *(key for key, _ in WORKLOAD_HINTS),
        *MEASURED_LENGTH_KEYS,
    }
)


class AnalysisStarter(Protocol):
    """What the MCP route calls; :class:`~hyperloom.toolbox.toolbox.RealToolbox` implements it."""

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
    """The tool request for ``ask``; raises RequestRejected with the code of the check that refused it.

    A ``knob_tune`` request carries the caller's params alone. A ``trace`` request carries, after them, the
    ``commit_id`` read from the repository, the ``profile_request_id`` once the blackboard's ``records`` hold that
    profile test of the commit, its ``trace_input`` (the record's own location, resolved inside ``trace_root``, the
    toolbox session directory; passed on as it is without one) and the workload of the point it measured.
    """
    if ask.tool not in ANALYSIS_TOOLS:
        allowed = f"{', '.join(ANALYSIS_TOOLS[:-1])} and {ANALYSIS_TOOLS[-1]}"
        raise RequestRejected(
            f"a specialist starts only {allowed} here, not {ask.tool!r}", RejectionCode.TOOL_NOT_ALLOWED
        )
    owned = sorted(_SERVER_OWNED_PARAMS & set(ask.params))
    if owned:
        raise RequestRejected(
            f"{', '.join(owned)} in params is set by the server (from the branch's own commit, or the profile test it "
            "names), not by the caller",
            RejectionCode.SERVER_OWNED_PARAM,
        )
    if ask.tool == KNOB_TUNE_TOOL:
        return _knob_request(ask)
    if not ask.profile_request_id:
        raise RequestRejected(
            f"{ask.tool} reads the trace of a profile test: name the profile test with profile_request_id",
            RejectionCode.PROFILE_REQUIRED,
        )
    commit = await _head(repo, ask.branch)
    found = await records.profiles(commit) if records is not None else ()
    record = next((held for held in found if held.request_id == ask.profile_request_id), None)
    if records is None or record is None:
        raise RequestRejected(
            f"{ask.profile_request_id!r} is not a profile test of {commit}, the head commit of branch {ask.branch!r}",
            RejectionCode.PROFILE_REQUEST_UNVERIFIED,
        )
    params = {
        **ask.params,
        COMMIT_PARAM: commit,
        PROFILE_REQUEST_PARAM: ask.profile_request_id,
        _TRACE_INPUT_PARAM: _trace_input(record, trace_root),
        **await _workload_hints(records, record, trace_root),
    }
    return ToolRequest(ask.tool, ask.branch, params)


def _knob_request(ask: AnalysisAsk) -> ToolRequest:
    """The ``knob_tune`` request: the caller's sweep, checked now so a sweep that can never run is refused."""
    if ask.profile_request_id:
        raise RequestRejected(f"{KNOB_TUNE_TOOL} reads no profile test: leave profile_request_id out")
    try:
        check_knob_params(ask.params)
    except InvalidRequest as exc:
        raise RequestRejected(str(exc)) from None
    return ToolRequest(ask.tool, ask.branch, dict(ask.params))


async def _head(repo: ExperimentRepo, branch: str) -> str:
    try:
        head = await repo.head(branch)
    except Exception as exc:  # the repository knows no such branch, or cannot be read: there is no commit to profile
        raise RequestRejected(
            f"the head commit of branch {branch!r} cannot be read: {exc}", RejectionCode.COMMIT_UNKNOWN
        ) from exc
    if not head:
        raise RequestRejected(f"branch {branch!r} has no head commit", RejectionCode.COMMIT_UNKNOWN)
    return head


def _in_session(location: str | Path, root: Path) -> Path | None:
    """``location`` (relative to the session directory ``root``, or absolute) resolved with symlinks followed; ``None``
    when it does not lie inside ``root``."""
    resolved = (root / location).resolve()  # an absolute location replaces ``root`` in the join, then is checked
    return resolved if resolved.is_relative_to(root.resolve()) else None


def _trace_input(record: TestRecord, root: Path | None) -> str:
    """Where the host reads the trace of the PROFILE ``record``: its ``profile_location``.

    The location is relative to the toolbox session directory (``root``), where landed test output lives
    (``tests/<request_id>/...``). A relative or absolute location that does not resolve (symlinks followed) to
    inside ``root`` is refused. Without a ``root`` the location is passed on unchanged.
    """
    location = record.result.profile_location if record.result is not None else ""
    if not location:
        raise RequestRejected(
            f"profile test {record.request_id!r} left no trace location to analyse", RejectionCode.PROFILE_WITHOUT_TRACE
        )
    if root is None:
        return location
    resolved = _in_session(location, root)
    if resolved is None:
        raise RequestRejected(
            f"the trace location of profile test {record.request_id!r} leaves the session",
            RejectionCode.PROFILE_WITHOUT_TRACE,
        )
    return str(resolved)


def _point_hints(point: Path, root: Path) -> dict[str, str]:
    """The workload hints the op shares are weighted by, by request key, read from ``benchmark.envs`` of the point YAML
    at ``point``.

    A point that is no plain file inside the session directory ``root``, is over a mebibyte, cannot be read or is not
    shaped as a point gives none, and a missing variable or a value out of range gives no hint for it (a digest
    without the workload has no op shares to weight).
    """
    inside = root.resolve()
    try:
        if not point.resolve().is_relative_to(inside) or point.stat().st_size > _POINT_CONFIG_MAX_BYTES:
            return {}
        envs = read_benchmark_point(point).envs
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    found = {key: split_hint(name, envs[name]) for key, name in WORKLOAD_HINTS if name in envs}
    return {key: hint for key, hint in found.items() if hint is not None}


def _split_hints(record: TestRecord, root: Path | None) -> dict[str, str]:
    """The workload hints from the point the PROFILE ``record`` measured.

    The record's landed test directory (``output_dir``, relative to ``root``) holds the point YAML the profile test ran,
    in the signed bundle. A profile test runs one point: a directory without exactly one gives no hint.
    """
    if root is None or record.result is None or not record.result.output_dir:
        return {}
    directory = _in_session(record.result.output_dir, root)
    points = sorted(directory.glob(_POINT_CONFIG_GLOB)) if directory is not None else []
    return _point_hints(points[0], root) if len(points) == 1 else {}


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


__all__ = [
    "ANALYSIS_TOOLS",
    "AnalysisAsk",
    "AnalysisStarter",
    "analysis_request",
]
