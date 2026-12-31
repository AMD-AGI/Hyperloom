# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a round of a test left on disk about when its parts began, and what follows from it.

A round is one or two inference_suite runs (a warmup run whose result is discarded, then the measured one), each in a
run_dir of its own (the caller finds them where the round's runner put them). A run_dir holds ``server_ready_at`` (the
instant the server reported ready and how long its boot took from the spawn), ``kv_metrics.json`` (the instants the
round's client began its evaluation, or, for an AgentX client, its warmup and measured phases began and ended; the
file's own time is when the run ended) and, for a profile round, ``phase_marks.json`` and ``profile/capture.json`` (when
the profile window opened and closed, and what became of the request that closed it), all written by the
inference_suite round. Two things are read off them after the round:

* the phases of the round, as the boundaries between them (:func:`round_boundaries`). A mark that is not there only
  makes a phase coarser: the boundaries tile the round's window, so the seconds the marks cannot place stay in the phase
  before them and none are dropped;
* for a round that failed, whether its profile window says what failed it (:func:`step_failure`): a server the
  profiler hung or killed, a replay starved while the server wrote its trace.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import yaml
from inference_suite.contracts import FailedStep, RunLayout, SuiteConfig, answered_with_status

from hyperloom.measure import log_causes
from hyperloom.measure.boot_watch import read_ready_stamp
from hyperloom.measure.failures import StepFailure
from hyperloom.measure.hosted_live import finite_number
from hyperloom.measure.phases import (
    ACCURACY_EVAL,
    CLIENT_START,
    MEASURED,
    ROUND,
    ROUND_COLLECT,
    ROUND_SETUP,
    SERVER_BOOT,
    TEARDOWN,
    WARMUP,
)

__all__ = [
    "ROLE_BOOT",
    "ROLE_EVAL",
    "ROLE_MEASURE",
    "ROLE_WARMUP",
    "Boundary",
    "RoundShape",
    "RunMarks",
    "read_runs",
    "round_boundaries",
    "died_in_profile_window",
    "profile_death",
    "profile_stall",
    "stalled_in_profile_window",
    "step_failure",
]

#: The roles of a round's call: one that only boots the server, the warmup round of a test on a held server, one that
#: measures, and the round that only evaluates a graded test after its measured bench.
ROLE_BOOT = "boot"
ROLE_WARMUP = "warmup"
ROLE_MEASURE = "measure"
ROLE_EVAL = "eval"
_UTF8 = "utf-8"
#: The phases ``kv_metrics.json`` records the instants of: the client's evaluation, and an AgentX client's own phases.
_EVAL, _CLIENT_WARMUP, _CLIENT_MEASURED, _CLIENT_FINISHED = "eval", "warmup", "measured", "finished"
#: The marks of a profile round's window in its ``phase_marks.json``, as inference_suite's ``Phase`` names them.
_PROFILE_OPEN, _PROFILE_CLOSE = "profile_open", "profile_close"
#: The control request that ends a profile window, as inference_suite's ``profile.inject`` names it.
_STOP_PROFILE = "/stop_profile"
#: What the error of a control request says when its wait ran out with no answer: the server took the connection and
#: stayed silent, or did not take it in that time.
_TIMED_OUT = "timed out"
#: How long the suite waits for the answer to a control request, as its ``profile.inject`` sets it.
_STOP_WAIT_SECONDS = 600.0
#: How long after that wait a round may mark ``finished`` for a client that failed within it: its next look at the
#: client, on a host slow enough to have left the request unanswered.
_STOP_MARGIN_SECONDS = 60.0
_KV_MAX_BYTES = 64 * (1 << 20)


class Boundary(NamedTuple):
    """A phase that begins at ``at`` (a unix time) and lasts until the next boundary."""

    name: str
    at: float


@dataclass(frozen=True)
class RunMarks:
    """The instants one run of a round left: when its server was ready and how long it took to boot (0 for a run
    that found it ready), when the client began its evaluation or its own phases, and when the run ended.

    ``ended`` is the modification time of ``kv_metrics.json``, which the run writes as it ends; ``None`` when the run left
    none.
    """

    directory: Path
    ready: float
    boot_seconds: float = 0.0
    eval_at: float | None = None
    client_warmup_at: float | None = None
    client_measured_at: float | None = None
    client_finished_at: float | None = None
    ended: float | None = None


@dataclass(frozen=True)
class RoundShape:
    """What the caller knows of a round before it looks at the disk.

    ``role`` is one of ``ROLE_*``; ``agentx`` says the client is an AgentX replay; ``reuses_server`` that the round began on
    a server that was already ready; ``failed`` that the round's result failed; ``tail`` names the phase that follows the
    last run (the server's teardown, or only a collection when the server stays up).
    """

    role: str
    agentx: bool
    reuses_server: bool
    failed: bool
    tail: str = TEARDOWN


# -- reading the marks --------------------------------------------------------------------------------------------------


def _first_marks(path: Path, clock: str, since: float = float("-inf")) -> dict[str, float]:
    """The first instant, at or after ``since``, each phase is marked at in the ``phase_marks`` of the document at
    ``path``, read on the marks' ``clock`` (``ts`` for the unix time, ``mono`` for the monotonic one).

    Raises:
        OSError, ValueError: The document cannot be read.
    """
    document = json.loads(path.read_text(encoding=_UTF8))
    marks = document.get("phase_marks") if isinstance(document, dict) else None
    instants: dict[str, float] = {}
    for mark in marks if isinstance(marks, list) else []:
        phase, at = (mark.get("phase"), finite_number(mark.get(clock))) if isinstance(mark, dict) else (None, None)
        if isinstance(phase, str) and at is not None and at >= since:
            instants.setdefault(phase, at)
    return instants


def read_runs(run_dirs: Iterable[Path], window: tuple[float, float]) -> list[RunMarks]:
    """The runs among the inference_suite ``run_dirs`` that began inside ``window``, in the order they were ready.

    A run is taken by its ready stamp, which holds the wall-clock instant the run's server was ready, so a run an
    earlier round left beside this round's is not taken for this round's. A mark or a file time from before the window
    is not this round's either, and a ``kv_metrics.json`` that is missing, broken or too large to be one gives none.
    """
    started, ended = window
    runs = []
    for directory in run_dirs:
        stamp = read_ready_stamp(directory)
        if stamp is None or not started <= stamp.ready_unix <= ended + 1.0:
            continue
        kv = RunLayout(directory).kv_metrics
        instants: dict[str, float] = {}
        written = None
        try:
            if kv.stat().st_size <= _KV_MAX_BYTES:
                instants = _first_marks(kv, "ts", started)
                written = kv.stat().st_mtime
        except (OSError, ValueError):
            instants = {}
        runs.append(
            RunMarks(
                directory,
                stamp.ready_unix,
                stamp.boot_sec,
                eval_at=instants.get(_EVAL),
                client_warmup_at=instants.get(_CLIENT_WARMUP),
                client_measured_at=instants.get(_CLIENT_MEASURED),
                client_finished_at=instants.get(_CLIENT_FINISHED),
                ended=written if written is not None and written >= started else None,
            )
        )
    return sorted(runs, key=lambda run: run.ready)


# -- the boundaries -----------------------------------------------------------------------------------------------------


def round_boundaries(window: tuple[float, float], runs: Sequence[RunMarks], shape: RoundShape) -> list[Boundary]:
    """The phases of one round that began at ``window[0]``, as the boundaries between them, in order.

    The first begins at the start of the window and none lies outside it, so the boundaries tile it: an instant no mark
    places belongs to the phase before it. Where no run left a ready stamp, a round that failed while it was to boot its server is all boot, and
    any other is one phase the marks could not split.
    """
    started, ended = window
    if not runs:
        return [Boundary(SERVER_BOOT if shape.failed and not shape.reuses_server else ROUND, started)]
    boundaries = [Boundary(ROUND_SETUP, started)]
    for index, run in enumerate(runs):
        last = index == len(runs) - 1
        client = (
            ACCURACY_EVAL if shape.role == ROLE_EVAL else MEASURED if last and shape.role == ROLE_MEASURE else WARMUP
        )
        boundaries.extend(_run_boundaries(run, shape, client))
        if run.ended is not None:
            boundaries.append(Boundary(shape.tail if last else ROUND_COLLECT, run.ended))
    return [Boundary(boundary.name, min(max(boundary.at, started), ended)) for boundary in boundaries]


def _run_boundaries(run: RunMarks, shape: RoundShape, client: str) -> list[Boundary]:
    """One run: the boot when it booted the server, then its client work, which counts as ``client`` and is split at the
    instants the client left.

    A discarded run, and the one run of a boot or a warmup call, is warmup; the run of an evaluation call is the
    evaluation from the start. An AgentX measured run is split at its client's own phases when its measured phase began;
    any other measured run is measured up to its evaluation.
    """
    boundaries = [Boundary(SERVER_BOOT, run.ready - run.boot_seconds)] if run.boot_seconds > 0 else []
    if shape.agentx and client == MEASURED and run.client_measured_at is not None:
        steps = [
            Boundary(CLIENT_START, run.ready),
            Boundary(WARMUP, run.client_warmup_at),
            Boundary(MEASURED, run.client_measured_at),
            Boundary(ROUND_COLLECT, run.client_finished_at),
        ]
        return boundaries + [step for step in steps if step.at is not None]
    boundaries.append(Boundary(client, run.ready))
    if run.eval_at is not None and client != ACCURACY_EVAL:
        boundaries.append(Boundary(ACCURACY_EVAL, run.eval_at))
    return boundaries


# -- the profile window of a round that failed --------------------------------------------------------------------------


def _mono_marks(layout: RunLayout) -> dict[str, float]:
    """The monotonic instant of the first mark of each phase in the round's ``phase_marks.json``; none when unreadable."""
    try:
        return _first_marks(layout.phase_marks, "mono")
    except (OSError, ValueError):
        return {}


def _capture(layout: RunLayout) -> dict[str, object]:
    """The round's ``profile/capture.json``; empty when it cannot be read or is not an object."""
    try:
        document = json.loads(layout.profile_capture.read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def _stop_error(capture: dict[str, object]) -> str | None:
    """The error the capture records for the window's ``/stop_profile`` (``<path>: <error>``); ``None`` when it records
    none, or one of another request."""
    error = capture.get("error")
    return error if isinstance(error, str) and error.partition(": ")[0] == _STOP_PROFILE else None


def _unanswered_stop(layout: RunLayout) -> str | None:
    """The ``/stop_profile`` the round's ``profile/capture.json`` records as never answered by its server, as the
    capture states it; ``None`` when it records none. One the server answered with an error status was answered."""
    error = _stop_error(_capture(layout))
    return None if error is None or answered_with_status(error) else error


def stalled_in_profile_window(run_dir: Path) -> bool:
    """Whether the server of the round in ``run_dir``, which the round ended for its silence, went silent while the
    round's profile window was open.

    It did when the window's ``/stop_profile``, which is sent only inside the opened window, went unanswered
    (``profile/capture.json`` records that request as ``<path>: <error>``; one the server answered with an error status
    was answered). An AgentX window sends it from the round's poll and waits up to ten minutes for an answer, so its
    marks place no silence; a fixed load's window does not record its ``/stop_profile`` answer, so for it the marks
    decide. An unanswered ``/start_profile`` is not read: the window sends it on schedule whatever the server is doing,
    and nothing in the round's files tells a request that hung the server from one sent to a server already hung, so
    that stall stays ``server_stalled``. The round marks ``finished`` as the silence ends it, so the silence began the
    round's silence limit before that mark at the latest; it began in the window when ``profile_open`` is at or before
    that instant and ``profile_close`` is absent or after it (a window open when the round ended is closed then). A
    round whose capture, marks or config cannot be read is not known to have stalled there.
    """
    layout = RunLayout(run_dir)
    if _unanswered_stop(layout) is not None:
        return True
    try:
        config = SuiteConfig.from_document(yaml.safe_load(layout.config.read_text(encoding=_UTF8)))
    except (OSError, ValueError, yaml.YAMLError):
        return False
    instants = _mono_marks(layout)
    opened, finished = instants.get(_PROFILE_OPEN), instants.get(_CLIENT_FINISHED)
    if opened is None or finished is None:
        return False
    began = finished - config.deadlines.silence_sec
    closed = instants.get(_PROFILE_CLOSE)
    return opened <= began and (closed is None or closed > began)


def died_in_profile_window(run_dir: Path) -> bool:
    """Whether the server of the round in ``run_dir``, which the round ended for its death, died while the round's
    profile window was open.

    The window marks ``profile_open`` only once the server answered its ``/start_profile``, so the server was alive
    then. The round marks ``finished`` as it sees the death (the watch polls the server process), unless an AgentX
    replay ended first: its ``finished`` is the replay's end, and the round watches the server on through the client's
    exit and the aggregation. The marks bound the death when ``profile_open`` is at or before ``finished`` and
    ``profile_close`` is absent or not before it. An AgentX window closes at ``finished`` when it is still open then,
    and only then sends ``/stop_profile``; a server that answered it (:func:`_stop_answered`) was alive after the
    window closed, so its death came later and stays with the logs, while a dead server never answers it. An AgentX
    window that ran its whole duration closed before ``finished``. A fixed load's window closes after ``finished`` and
    records no answer, so for it the marks decide. A death before the window opened leaves no ``profile_open``. A round
    whose marks cannot be read is not known to have died there.
    """
    layout = RunLayout(run_dir)
    instants = _mono_marks(layout)
    opened, finished = instants.get(_PROFILE_OPEN), instants.get(_CLIENT_FINISHED)
    if opened is None or finished is None:
        return False
    closed = instants.get(_PROFILE_CLOSE)
    return opened <= finished and (closed is None or closed >= finished) and not _stop_answered(layout)


def _stop_timed_out_under_the_client(layout: RunLayout) -> str | None:
    """The ``/stop_profile`` that timed out while the client of the round was still running, as the capture states it;
    ``None`` when the round's files show none.

    It is the rule for :data:`~hyperloom.measure.failures.PROFILER_STOP_TIMED_OUT`: a round whose client failed
    (``FailedStep.CLIENT_FAILED``) while such a request went unanswered failed for a server busy with its trace for
    longer than the replay bears, unless the logs name a failure a candidate is known to cause. The reason quotes the
    request: the server log went on after the silence, and its last line names nothing.

    An AgentX window that ran its whole duration closes, and sends the request, under the running client; one still open
    when ``finished`` is marked closes then, after it. So ``profile_close`` before ``finished`` shows that the client
    was still running when the request was sent. Sent after ``finished``, the request says nothing of what failed the
    client: a server the candidate hung or killed leaves it unanswered too. A request that timed out had no answer for
    its whole wait, ten minutes; one the server refused or dropped returned at once, from a server that was gone rather
    than busy.

    ``finished`` is the instant the replay's last request returned, or else the round's first look at a client that has
    exited, and the round does not look while the request waits. A client that failed within the wait is therefore
    marked as the request returns, :data:`_STOP_WAIT_SECONDS` after the close and no more than
    :data:`_STOP_MARGIN_SECONDS` later. One marked later than that failed after the server answered again, of a cause
    the window does not state, and is left to the logs.
    """
    unanswered = _unanswered_stop(layout)
    if unanswered is None or _TIMED_OUT not in unanswered:
        return None
    instants = _mono_marks(layout)
    closed, finished = instants.get(_PROFILE_CLOSE), instants.get(_CLIENT_FINISHED)
    if closed is None or finished is None or not 0 < finished - closed <= _STOP_WAIT_SECONDS + _STOP_MARGIN_SECONDS:
        return None
    return log_causes.one_line(unanswered)


def _stop_answered(layout: RunLayout) -> bool:
    """Whether the round's ``profile/capture.json`` records an AgentX window that closed and whose ``/stop_profile`` its
    server answered: no error, or an error status as the error.

    Only an AgentX window reads that answer, and only its capture names the replay's first profiling request
    (``profiling_start_unix``); a fixed load's window ignores the answer, so its capture says nothing of it.
    """
    capture = _capture(layout)
    if any(finite_number(capture.get(key)) is None for key in ("profiling_start_unix", "window_close_unix")):
        return False
    if capture.get("error") is None:
        return True
    error = _stop_error(capture)
    return error is not None and answered_with_status(error)


def profile_stall(run_dir: Path, step: FailedStep) -> str | None:
    """``None`` unless the profile window of the round in ``run_dir``, which failed at ``step``, says what failed it;
    then the line that states it, ``""`` when there is none: the last line of the server log of a round ended
    ``server_stalled`` while its profile window was open (:func:`stalled_in_profile_window`), and for a round whose
    client failed the request :func:`_stop_timed_out_under_the_client` finds."""
    if step is FailedStep.CLIENT_FAILED:
        return _stop_timed_out_under_the_client(RunLayout(run_dir))
    if step is not FailedStep.SERVER_STALLED or not stalled_in_profile_window(run_dir):
        return None
    return log_causes.last_line(log_causes.log_tail(str(RunLayout(run_dir).server_log)))


def profile_death(run_dir: Path, step: FailedStep) -> bool:
    """Whether the round in ``run_dir`` failed at ``step`` ``server_died`` while its profile window was open
    (:func:`died_in_profile_window`)."""
    return step is FailedStep.SERVER_DIED and died_in_profile_window(run_dir)


def step_failure(run_dir: Path, step: FailedStep, detail: str) -> StepFailure:
    """The step the round in ``run_dir`` failed at and its ``detail``, with what its profile window says of it: a server
    the profiler hung (:func:`profile_stall`) or a death (:func:`profile_death`) while the window was open."""
    return StepFailure(step, detail, profile_stall(run_dir, step), profile_death(run_dir, step))
