# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The asynchronous tool contract and the runner that pushes every tool result to the inbox.

A tool is one coroutine: a request in, a JSON-serialisable result out. :class:`ToolJobs` accepts a request and returns
a job id at once; when the tool ends, whatever way it ends (success, failure, cancellation), the runner writes the
job's record to its result file (``<results>/<job id>/result.json``: the job, its tool and branch, how it ended, the
summary, the tool's result and its error) and pushes a
:class:`~hyperloom.contracts.blackboard.records.ToolResultPointer` to the branch that asked. A push the sink refuses
is retried; one that still fails is logged as an error.

Work whose answer is the same whoever asks is started once (:meth:`ToolJobs.share`, keyed by the caller): a branch that
asks while the job runs joins it, and the job's pointer then goes to every branch that joined; one that asks after it
succeeded gets its pointer at once, as it is; a failed or cancelled job is not reused. The keys and their jobs are kept in
the results directory (:mod:`.shared_jobs`), so a restarted runner shares what the one before it finished. That runner
may be another account of the run's group: a job's directory is the group's (``2775`` below shared storage) and its
result file a session file (:func:`~hyperloom.common.session_files.shared_options`).

A job runs in its own cancel scope, the channel a round watches: a tool that hands its work to a thread that listens to
it (:func:`~hyperloom.common.deadline.cancel_scope_listener`) has that thread end the child's process group when the job
is cancelled or the loop goes away, instead of leaving it for the interpreter to wait on at exit.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

from hyperloom.common.session_files import shared_options
from hyperloom_common.io import atomic_write_json
from hyperloom_common.shared_storage import make_shared_dirs
from hyperloom.common.deadline import CancelScope, use_cancel_scope
from hyperloom.rounds.subprocess_kill import COOPERATIVE_REAP_BUDGET_SEC
from hyperloom.contracts.blackboard.interfaces import BlackboardError
from hyperloom.contracts.blackboard.records import ToolResultPointer
from hyperloom.toolbox.tools.shared_jobs import SHARED_JOBS_FILE, SharedEntry, SharedJobLedger

log = logging.getLogger(__name__)

RESULT_FILE = "result.json"
_SUMMARY_LIMIT = 400
_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_REAP_POLL_SECONDS = 0.05
_CANCELLED_SUMMARY = "cancelled before it finished"


class JobStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class UnknownTool(LookupError):
    """No tool is registered under the requested name."""


class InvalidRequest(ValueError):
    """The request cannot be accepted: a missing field, a bad value or a duplicate job id."""


class ToolFailure(Exception):
    """A tool ran and failed; the message is the reason the branch is told."""


@dataclass(frozen=True)
class ToolRequest:
    """What a specialist asked for: the tool, the branch that gets the answer, and the tool's own parameters."""

    tool: str
    branch: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolOutput:
    """What a tool returns. ``ok`` is False when the tool ran to the end but its own verdict is a failure. The
    pointer carries ``op_shares`` with the ``commit_id`` they were profiled on and the ``profile_request_id`` of the
    profile test they came from; without shares it names neither."""

    result: Mapping[str, Any]
    summary: str
    ok: bool = True
    commit_id: str = ""
    profile_request_id: str = ""
    op_shares: Mapping[str, float] = field(default_factory=dict)


class AsyncTool(Protocol):
    name: str

    # An optional ``validate(request) -> None`` raises :class:`InvalidRequest`; it runs at submit time, so a request
    # that can never work is refused instead of queued.

    async def run(self, request: ToolRequest, workdir: Path) -> ToolOutput:
        """Run to completion inside ``workdir``; raise :class:`ToolFailure` (or any exception) to fail the job."""


class ToolResultSink(Protocol):
    """The inbox push; the blackboard's ``TestRecordSink`` satisfies it."""

    async def notify_tool_result(self, pointer: ToolResultPointer) -> None:
        """Push ``pointer``, the record of a finished tool job's result."""


@dataclass(frozen=True)
class _Ending:
    """How a job ended: its status and summary, the tool's output when it returned one, and its error when it did
    not."""

    status: JobStatus
    summary: str
    output: ToolOutput | None = None
    error: str = ""


@dataclass
class _Job:
    job_id: str
    request: ToolRequest
    workdir: Path
    status: JobStatus = JobStatus.RUNNING
    pointer: ToolResultPointer | None = None
    result: Mapping[str, Any] = field(default_factory=dict)
    #: The branches the result goes to, in the order they asked, and those of them that have its pointer or are being
    #: pushed it (a join meanwhile does not push to them again).
    recipients: list[str] = field(default_factory=list)
    sent: set[str] = field(default_factory=set)
    #: The shared key this job answers (:meth:`ToolJobs.share`), or ``""``.
    key: str = ""
    cancel_requested: bool = False
    scope: CancelScope = field(default_factory=CancelScope)
    inner: asyncio.Task[ToolOutput] | None = None
    task: asyncio.Task[None] | None = None


def _short(text: str) -> str:
    one_line = " ".join(str(text).split())
    return one_line if len(one_line) <= _SUMMARY_LIMIT else one_line[: _SUMMARY_LIMIT - 3] + "..."


async def _in_scope(job: _Job, tool: AsyncTool) -> ToolOutput:
    """Run ``tool`` with the job's cancel scope published; the scope fires when the task is cancelled."""
    with use_cancel_scope(job.scope):
        try:
            return await tool.run(job.request, job.workdir)
        except asyncio.CancelledError:
            job.scope.cancel(reason="tool_job_cancelled")
            raise


class ToolJobs:
    """Accepts tool requests, runs them in the background and pushes each result to the inbox."""

    def __init__(
        self,
        tools: Sequence[AsyncTool],
        sink: ToolResultSink,
        results_dir: Path,
        *,
        push_attempts: int = 3,
        push_delay_seconds: float = 0.5,
    ) -> None:
        self._tools = {tool.name: tool for tool in tools}
        self._sink = sink
        self._results_dir = Path(results_dir)
        self._attempts = max(1, push_attempts)
        self._delay = push_delay_seconds
        self._jobs: dict[str, _Job] = {}
        self._shared = SharedJobLedger(self._results_dir / SHARED_JOBS_FILE)
        self._closed = False

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def submit(self, request: ToolRequest, *, job_id: str | None = None) -> str:
        """Accept ``request`` and return its job id; the result is pushed to ``request.branch`` when the tool ends.

        Raises :class:`UnknownTool` or :class:`InvalidRequest`; nothing is started then.
        """
        if self._closed:
            raise InvalidRequest("the tool runner is closed")
        tool = self._tools.get(request.tool)
        if tool is None:
            raise UnknownTool(f"no tool named {request.tool!r}; known: {', '.join(self.tool_names)}")
        if not request.branch:
            raise InvalidRequest("a tool request names the branch that gets the result")
        validate = getattr(tool, "validate", None)
        if validate is not None:
            validate(request)
        job_id = job_id or f"{request.tool}-{uuid.uuid4().hex[:12]}"
        if not _JOB_ID.match(job_id):
            raise InvalidRequest(f"job id {job_id!r} is not a plain file name")
        if job_id in self._jobs:
            raise InvalidRequest(f"job id {job_id!r} is already in use")
        job = _Job(job_id, request, self._workdir(job_id), recipients=[request.branch])
        self._jobs[job_id] = job
        job.task = asyncio.get_running_loop().create_task(self._run(job, tool), name=f"tool-job-{job_id}")
        return job_id

    def _workdir(self, job_id: str) -> Path:
        return self._results_dir / quote(job_id, safe="")  # shared storage rejects ":" in names

    async def share(self, request: ToolRequest, key: str) -> str:
        """The job that answers ``key``, for ``request.branch``: a running one is joined and a succeeded one shared (see
        :meth:`join`); without either, ``request`` starts a new job, which ``key`` then names. Returns its id.

        The lookup and the start are one step of the event loop, so callers that ask at once start one job. Raises as
        :meth:`submit` does when it starts one.
        """
        found = self._answering(key)
        if found is not None:
            await self.join(found, request.branch)
            return found
        job_id = self.submit(request)
        self._jobs[job_id].key = key
        self._shared.record(key, SharedEntry(job_id, request.tool, JobStatus.RUNNING.value))
        return job_id

    def _answering(self, key: str) -> str | None:
        """The id of the job ``key`` names when it runs or succeeded; ``None`` when there is none to share. A job that was
        cancelled and has not yet ended is not shared: it would answer cancelled. One that succeeded because the cancel
        came too late to stop it is."""
        entry = self._shared.get(key)
        if entry is None:
            return None
        job = self._jobs.get(entry.job_id)
        if job is None:  # a job of a runner before this one: only one that succeeded has a result to share
            job = self._adopted(entry) if entry.succeeded else None
        if job is None or (job.cancel_requested and job.status is JobStatus.RUNNING):
            return None
        return job.job_id if job.status in (JobStatus.RUNNING, JobStatus.SUCCEEDED) else None

    def _adopted(self, entry: SharedEntry) -> _Job:
        """The settled job of an earlier runner, its pointer delivered to the branch it was pushed to then."""
        assert entry.pointer is not None
        branch = entry.pointer.branch
        job = _Job(entry.job_id, ToolRequest(entry.tool, branch), self._workdir(entry.job_id), JobStatus.SUCCEEDED)
        job.pointer, job.recipients, job.sent = entry.pointer, [branch], {branch}
        self._jobs[job.job_id] = job
        return job

    async def join(self, job_id: str, branch: str) -> None:
        """Send the job's result to ``branch`` too: when it ends, or now, as it is, when it already ended. A branch the
        result already goes to is not sent it twice."""
        job = self._job(job_id)
        if branch in job.recipients:
            return
        job.recipients.append(branch)
        if job.pointer is not None:
            await self._push(job)

    def leave(self, job_id: str, branch: str) -> bool:
        """Stop sending the job's result to ``branch``; the job is cancelled when no branch is left to send it to.
        Returns whether it was cancelled (False for a job that already ended or that other branches still wait on)."""
        job = self._job(job_id)
        if branch in job.recipients:
            job.recipients.remove(branch)
        return False if job.recipients else self.cancel(job_id)

    def status(self, job_id: str) -> JobStatus:
        return self._job(job_id).status

    def result(self, job_id: str) -> Mapping[str, Any]:
        """The tool's own result of the job; empty while it runs, when the tool raised, or for a job a restarted runner
        adopted from the shared record."""
        return self._job(job_id).result

    def document(self, job_id: str, branch: str) -> Mapping[str, Any]:
        """The record of the job ``job_id`` as its result file holds it, the tool's whole result or its error, for a
        branch the result goes to; its id and status alone while it runs. The file is read, so a job that a runner
        before this one ended is served too, to the branch that started it.

        Raises :class:`LookupError` for an id no job has and :class:`PermissionError` for another branch's job.
        """
        job = self._jobs.get(job_id)
        path = self._workdir(job_id) / RESULT_FILE
        if job is not None and job.pointer is None:  # the file is written just before the pointer is set
            record = {"job_id": job_id, "status": JobStatus.RUNNING.value}
        elif _JOB_ID.match(job_id) and path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            raise LookupError(f"no job {job_id!r}")
        readers = (job.request.branch, *job.recipients) if job is not None else (record["branch"],)
        if branch not in readers:
            raise PermissionError(f"job {job_id!r} is not one of branch {branch!r}")
        return record

    def cancel(self, job_id: str) -> bool:
        """Ask the job to stop; False when it already ended. The branch still gets a pointer, saying cancelled."""
        job = self._job(job_id)
        if job.status is not JobStatus.RUNNING:
            return False
        job.cancel_requested = True
        if job.inner is not None:
            job.inner.cancel()
        return True

    async def close(self) -> None:
        """Cancel every running job, then wait up to one reap budget for the work any job handed to threads to end.

        A job cancelled earlier counts: it may be settled while its thread still reaps the child. Each job's own end
        (its pointer is pushed, saying cancelled) is awaited too; nothing is started afterwards.
        """
        self._closed = True
        jobs = list(self._jobs.values())
        for job in jobs:
            self.cancel(job.job_id)
        await asyncio.gather(*(job.task for job in jobs if job.task is not None), return_exceptions=True)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + COOPERATIVE_REAP_BUDGET_SEC
        while loop.time() < deadline and any(job.scope.has_listeners for job in jobs):
            await asyncio.sleep(_REAP_POLL_SECONDS)

    async def wait(self, job_id: str) -> JobStatus:
        """Wait until the job ended and its pointer was handed to the sink (or the sink gave up)."""
        job = self._job(job_id)
        if job.task is not None:
            await asyncio.shield(job.task)
        return job.status

    def _job(self, job_id: str) -> _Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise LookupError(f"no job {job_id!r}") from None

    async def _run(self, job: _Job, tool: AsyncTool) -> None:
        """Run the job to its end, write its record, make its pointer and push it to the branches it goes to."""
        make_shared_dirs(job.workdir)
        ending = await self._ending(job, tool)
        output, record_file = ending.output, job.workdir / RESULT_FILE
        job.status = ending.status
        job.result = dict(output.result) if output is not None else {}
        record = {
            "job_id": job.job_id,
            "tool": job.request.tool,
            "branch": job.request.branch,
            "status": job.status.value,
            "summary": ending.summary,
            "result": dict(output.result) if output is not None else None,
            "error": ending.error or None,
        }
        atomic_write_json(record_file, record, options=shared_options(record))
        pointer = ToolResultPointer(
            job.request.branch, job.job_id, str(record_file), _short(f"{job.status.value}: {ending.summary}")
        )
        if output is not None and output.op_shares:
            pointer = replace(
                pointer,
                commit_id=output.commit_id,
                profile_request_id=output.profile_request_id,
                op_shares=dict(output.op_shares),
            )
        job.pointer = pointer
        named = self._shared.get(job.key) if job.key else None
        if named is not None and named.job_id == job.job_id:  # a later job may answer the key of a cancelled one
            kept = pointer if job.status is JobStatus.SUCCEEDED else None
            self._shared.record(job.key, SharedEntry(job.job_id, job.request.tool, job.status.value, kept))
        await self._push(job)

    async def _ending(self, job: _Job, tool: AsyncTool) -> _Ending:
        """Run ``tool`` for the job, unless its cancellation was asked before it started, and say how it ended. A job
        is cancelled only when its tool was: one that returns or fails although a cancel was asked ends as it did. The
        cancellation of the runner's own task, not asked through :meth:`cancel`, is passed on: the loop is going away."""
        if job.cancel_requested:
            return _Ending(JobStatus.CANCELLED, _CANCELLED_SUMMARY)
        job.inner = asyncio.get_running_loop().create_task(_in_scope(job, tool))
        try:
            output = await job.inner
        except asyncio.CancelledError:
            if job.inner.cancelled() and job.cancel_requested:
                return _Ending(JobStatus.CANCELLED, _CANCELLED_SUMMARY, error="cancelled")
            raise
        except ToolFailure as exc:
            error = str(exc) or "the tool failed"
        except Exception as exc:
            log.exception("tool job %s crashed", job.job_id)
            error = f"{type(exc).__name__}: {exc}"
        else:
            return _Ending(JobStatus.SUCCEEDED if output.ok else JobStatus.FAILED, output.summary, output)
        return _Ending(JobStatus.FAILED, error, error=error)

    async def _push(self, job: _Job) -> None:
        """Push the job's pointer to every branch it goes to that neither has it nor is being pushed it, each with
        its own branch. A branch is claimed before the push is awaited, so a join that runs meanwhile does not push to
        it a second time; one whose push the sink did not accept is pushed to again by the next join."""
        assert job.pointer is not None
        for branch in list(job.recipients):
            if branch not in job.recipients or branch in job.sent:
                continue  # it left, or a join that ran during an earlier await pushed to it
            job.sent.add(branch)
            accepted = False
            try:
                accepted = await self._pushed(replace(job.pointer, branch=branch))
            finally:
                if not accepted:
                    job.sent.discard(branch)
            if not accepted:
                log.error("job %s ended but its result could not be pushed", job.job_id)

    async def _pushed(self, pointer: ToolResultPointer) -> bool:
        for attempt in range(1, self._attempts + 1):
            try:
                await self._sink.notify_tool_result(pointer)
            except (BlackboardError, OSError):  # the inbox refused or could not take the push
                log.warning("pushing the result of job %s failed (attempt %d)", pointer.job_id, attempt, exc_info=True)
                if attempt < self._attempts:
                    await asyncio.sleep(self._delay)
                continue
            return True
        return False
