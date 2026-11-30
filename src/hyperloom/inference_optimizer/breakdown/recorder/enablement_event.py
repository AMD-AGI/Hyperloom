# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The SBD V6 ``enablement`` event: the repair lane, recorded as it runs.

A combo that cannot boot -- or boots and fails its accuracy eval -- opens a
lane that dispatches an authoring specialist, applies its patch, optionally
compiles a component, benches the result, and either lands or rearms against
the next gap. Each round is one row, keyed by the specialist task that authored
it, so the sequence stays legible: counters cannot say which round landed the
fix, and the lane's own ``launch_log`` is replaced on every advance.

The event covers the whole session rather than a phase, because the lane does:
a combo that cannot boot never leaves PRELUDE, and the round repairing it is
judged in FRAMEWORK_AGENT. Nothing here holds a recorder object for the same
reason -- the facts are produced in six modules on different ticks, so every
entry point below is a module-level function that opens the event idempotently
and records its own row.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hyperloom_common.coerce import (
    text_or_none as _text_or_none,
    to_float as _float_or_none,
    to_mapping as _as_dict,
    to_list as _as_list,
)

from .event_fields import failure_row as _failure_row, now_iso_seconds as _now
from .event_ids import event_id
from .event_rows import rows_for_event, sort_rows, wire_rows
from .event_sink import EventSink, bound_sink
from .event_timeline import EventHeader, finish_event, open_event
from .recorder_warnings import RECORDING_ERRORS, note_failure

# Every section an enablement event assembles from. Named from the leaf module
# the assembler shares, so this writer reads its parts without an import cycle.
from .sections import ENABLEMENT_EVENT_SECTIONS

log = logging.getLogger(__name__)

EVENT_TYPE = "enablement"
EVENT_KIND = "enablement"

EVENT_COMPONENT = "enablement"

#: A literal, not a read of ``state.phase``: a lane's rounds are ruled in a
#: different phase from its trigger, so a phase-scoped id would halve it.
EVENT_PHASE = "enablement"

#: Also a literal: a lane opened in cycle 0 can still be rearming in cycle 4.
EVENT_CYCLE = 0

PRODUCER = "orchestrator"

SECTION_EVENT = "enablement_event"

#: One row per authoring round, keyed by its specialist task. The dispatch
#: writes the gap and the rearm merges in the outcome, so a round killed
#: between the two survives as a dispatch with no outcome.
SECTION_ATTEMPT = "enablement_attempt"

#: One row per revalidation window, keyed by its generation. Eval-origin only:
#: a KEEP there is provisional until a genuine baseline re-measures accuracy.
SECTION_REVALIDATION = "enablement_revalidation"

#: The fields one event's rows are ordered by, per section.
_ROW_ORDER: dict[str, tuple[str, ...]] = {
    SECTION_ATTEMPT: ("attempt", "dispatched_at"),
    SECTION_REVALIDATION: ("generation",),
}

#: The lane was opened by a baseline that could not launch at all.
ORIGIN_BOOT = "boot"

#: The lane was opened by a baseline that launched and failed its accuracy eval.
ORIGIN_EVAL = "eval"

# Round statuses, in the integrate gate's own words. ``advanced``: the patch
# did not make the combo runnable but the boot now stops deeper, and that is
# scored as progress.
ROUND_KEPT = "kept"
ROUND_ADVANCED = "advanced"
ROUND_REVERTED = "reverted"

# ``stalled`` is the terminal that stops the run; ``pending`` is a lane still
# working when the session ended, which is not a lane that gave up.
OUTCOME_SUCCEEDED = "succeeded"
OUTCOME_STALLED = "stalled"
OUTCOME_PENDING = "pending"

# How a revalidation window ended. ``stopped`` is a pause the run imposed, not
# a verdict; ``cleared`` is a window a recovery pass closed with no result.
VERDICT_PROMOTED = "promoted"
VERDICT_REJECTED = "rejected"
VERDICT_STOPPED = "stopped"
VERDICT_CLEARED = "cleared"

# A lane that ran rounds without landing one is degraded rather than failed:
# the run continued and those rounds may still have moved the boot forward.
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
STATUS_DEGRADED = "degraded"
STATUS_SKIPPED = "skipped"

#: Logs are clipped from the front: the tail is the part that names the gap.
MAX_LOG_EXCERPT_CHARS = 2000


def enablement_event_id() -> str:
    """Build the enablement lane's event id, ``enablement:0:enablement``."""
    return event_id(EVENT_PHASE, EVENT_CYCLE, EVENT_COMPONENT)


def _open(*, mode: str = "", origin: str = "") -> int | None:
    """Put the lane on the timeline, once, however many callers ask.

    :func:`open_event` returns an earlier open's sequence rather than writing a
    second shell, so no entry point below owns the lane's lifetime. ``None``
    means the shell write failed; the caller still records, because finalize
    recovers the event from the fragments.
    """
    shell: dict[str, Any] = {}
    if mode:
        shell["mode"] = str(mode)
    if origin:
        shell["origin"] = str(origin)
    if shell:
        # Onto the fragment too: assembly rebuilds ``ext`` from fragments,
        # so a shell-only field dies at the first close.
        sink = bound_sink(enablement_event_id(), producer=PRODUCER)
        if sink is not None:
            sink.record(SECTION_EVENT, dict(shell))
    return open_event(
        EventHeader(EVENT_TYPE, enablement_event_id(), EVENT_KIND, _now()),
        event_section=SECTION_EVENT,
        producer=PRODUCER,
        ext=shell,
    )


@dataclass(frozen=True)
class LaneTrigger:
    """The failure that opened the lane; the accuracy fields are eval-origin only."""

    origin: str
    mode: str
    kind: str = ""
    evidence: Any = ""
    observed_accuracy: Any = None
    accuracy_floor: Any = None
    observed_task: Any = None
    observed_metric: Any = None
    eval_definition_digest: Any = None
    probe_config_path: Any = None

    def block(self) -> dict[str, Any]:
        """The ``trigger`` block this trigger persists as."""
        return {
            "kind": str(self.kind or ""),
            "recorded_at": _now(),
            "evidence_excerpt": _tail(self.evidence),
            "observed_accuracy": _float_or_none(self.observed_accuracy),
            "accuracy_floor": _float_or_none(self.accuracy_floor),
            "observed_task": _text_or_none(self.observed_task),
            "observed_metric": _text_or_none(self.observed_metric),
            "eval_definition_digest": _text_or_none(self.eval_definition_digest),
            "probe_config_path": _text_or_none(self.probe_config_path),
        }


def record_trigger(trigger: LaneTrigger) -> None:
    """Open the lane and record what opened it. Never raises.

    The first call wins the ``trigger`` block: a lane reopened by a second
    failure is the same lane on the same gap, and letting the newest failure
    overwrite the oldest is how an eval-less re-baseline downgrades a measured
    ``accuracy_below_floor`` to an empty ``accuracy_unavailable``.
    """
    sink = bound_sink(enablement_event_id(), producer=PRODUCER)
    if sink is None:
        return
    _open(mode=trigger.mode, origin=trigger.origin)
    if _recorded_trigger():
        # Keyed rows deep-merge, so a second trigger would overwrite the
        # first field by field; mode and origin are already on the shell.
        return
    sink.record(
        SECTION_EVENT,
        {
            "mode": str(trigger.mode or ""),
            "origin": str(trigger.origin or ""),
            # Under its own key so a later write cannot flatten it.
            "trigger": trigger.block(),
        },
    )


@dataclass(frozen=True)
class AuthoringDispatch:
    """An authoring round as it was dispatched, with the gap it was asked to repair."""

    task_id: str
    attempt: int
    failure_kind: str = ""
    launch_log: Any = ""
    mode: str = ""
    origin: str = ""

    def row(self) -> dict[str, Any]:
        """The attempt row this dispatch opens."""
        return {
            "attempt": int(self.attempt or 0),
            "task_id": str(self.task_id or ""),
            "failure_kind": str(self.failure_kind or ""),
            "dispatched_at": _now(),
            "launch_log_excerpt": _tail(self.launch_log),
        }


def record_dispatch(dispatch: AuthoringDispatch) -> None:
    """Record an authoring round at the moment it is dispatched. Never raises.

    Written before the specialist has done anything, because what the round was
    asked to repair is lost once the lane moves on: ``launch_log`` is replaced
    by every advance, and the classified kind only ever existed in the params
    this dispatch built.
    """
    sink = bound_sink(enablement_event_id(), producer=PRODUCER)
    if sink is None:
        return
    _open(mode=dispatch.mode, origin=dispatch.origin)
    sink.record(
        SECTION_ATTEMPT,
        dispatch.row(),
        row_type="attempt",
        natural_ids=_row_id(dispatch.task_id, dispatch.attempt),
    )


@dataclass(frozen=True)
class AuthoringRound:
    """How an authoring round settled."""

    task_id: str
    attempt: int
    result: Mapping[str, Any] | None
    stall_streak: int

    def row(self) -> dict[str, Any]:
        """The attempt row fields this round settles."""
        res = _as_dict(self.result)
        status = str(res.get("status") or "")
        return {
            "attempt": int(self.attempt or 0),
            "task_id": str(self.task_id or ""),
            "settled_at": _now(),
            "status": status,
            "advanced": status == ROUND_ADVANCED,
            "reason": str(res.get("reason") or ""),
            "stall_streak_after": int(self.stall_streak or 0),
            "patches_applied": [str(p) for p in _as_list(res.get("patches_applied")) if str(p)],
            "artifacts_applied": [
                _artifact_row(a) for a in _as_list(res.get("artifacts_applied")) if isinstance(a, dict)
            ],
            "setup_commands_applied": [str(c) for c in _as_list(res.get("setup_commands_applied")) if str(c)],
            "patches_dropped_by_grounding": [str(d) for d in _as_list(res.get("patches_dropped_by_grounding"))[:8]],
            "patches_span_multiple_roots": bool(res.get("patches_span_multiple_roots")),
            "framework_root": _text_or_none(res.get("framework_root")),
            "effective_config": _config_row(res.get("enablement_effective_config")),
            "stack_action": _stack_action_row(res.get("enablement_kept_stack_action")),
            "runtime": _runtime_row(res.get("enablement_active_runtime")),
            # The next round's gap, on the round that revealed it.
            "next_launch_log_excerpt": _tail(res.get("enablement_launch_log")),
        }


def record_round(round_: AuthoringRound) -> None:
    """Record how an authoring round settled. Never raises.

    Merges onto the row :func:`record_dispatch` opened; a round nothing
    dispatched opens its own row here, being still a round the lane spent.
    """
    sink = bound_sink(enablement_event_id(), producer=PRODUCER)
    if sink is None:
        return
    _open()
    sink.record(SECTION_ATTEMPT, round_.row(), row_type="attempt", natural_ids=_row_id(round_.task_id, round_.attempt))


def record_revalidation(
    *,
    generation: int,
    task_id: str = "",
    config_path: str = "",
    reason: str = "",
) -> None:
    """Record a revalidation window opening, keyed by ``generation``."""
    sink = bound_sink(enablement_event_id(), producer=PRODUCER)
    if sink is None:
        return
    _open()
    row: dict[str, Any] = {"generation": int(generation or 0), "opened_at": _now()}
    if task_id:
        row["task_id"] = str(task_id)
    if config_path:
        row["config_path"] = str(config_path)
    if reason:
        row["reason"] = str(reason)
    _record_window(sink, row)


@dataclass(frozen=True)
class RevalidationOutcome:
    """How one revalidation window closed on the baseline that measured it."""

    generation: int
    promoted: bool
    task_id: str = ""
    accuracy: Any = None
    accuracy_floor: Any = None
    error_class: str = ""
    reason: str = ""

    def row(self) -> dict[str, Any]:
        """The window row fields this outcome closes."""
        row: dict[str, Any] = {
            "generation": int(self.generation or 0),
            "closed_at": _now(),
            "promoted": bool(self.promoted),
            "verdict": VERDICT_PROMOTED if self.promoted else VERDICT_REJECTED,
            "accuracy": _float_or_none(self.accuracy),
            "accuracy_floor": _float_or_none(self.accuracy_floor),
        }
        if self.task_id:
            row["task_id"] = str(self.task_id)
        if self.error_class:
            row["error_class"] = str(self.error_class)
        if self.reason:
            row["reason"] = str(self.reason)
        return row


def record_revalidation_outcome(outcome: RevalidationOutcome) -> None:
    """Record how a revalidation window closed.

    ``error_class`` is set only when the baseline failed rather than measuring
    under the floor. A window that did not promote is ``rejected``; one the run
    stopped goes through :func:`record_revalidation_stopped`.
    """
    sink = bound_sink(enablement_event_id(), producer=PRODUCER)
    if sink is None:
        return
    _open()
    _record_window(sink, outcome.row())


def record_revalidation_stopped(*, generation: int, task_id: str = "", accuracy_floor: Any = None) -> None:
    """Record a window the run stopped, which measured nothing and leaves its KEEP pending."""
    _record_window_end(generation, VERDICT_STOPPED, "stopped by the run", task_id, accuracy_floor)


def record_revalidation_cleared(*, generation: int, task_id: str = "") -> None:
    """Record a window a recovery pass closed with no result, so nothing is waiting on its KEEP."""
    _record_window_end(generation, VERDICT_CLEARED, "closed without a result", task_id, None)


def _record_window_end(generation: int, verdict: str, reason: str, task_id: str, accuracy_floor: Any) -> None:
    sink = bound_sink(enablement_event_id(), producer=PRODUCER)
    if sink is None:
        return
    _open()
    row: dict[str, Any] = {
        "generation": int(generation or 0),
        "closed_at": _now(),
        "promoted": False,
        "verdict": verdict,
        "accuracy_floor": _float_or_none(accuracy_floor),
        "reason": reason,
    }
    if task_id:
        row["task_id"] = str(task_id)
    _record_window(sink, row)


def _record_window(sink: EventSink, row: dict[str, Any]) -> None:
    """Write one window row under its generation."""
    sink.record(SECTION_REVALIDATION, row, row_type="revalidation", natural_ids=str(row["generation"]))


def record_fault(
    *,
    stage: str,
    exc: BaseException | None = None,
    error_class: str = "",
    message: Any = "",
) -> None:
    """Name a fault that struck mid-lane, without ending the lane.

    The enablement pump is phase-independent and swallows its own exceptions so
    a wedged enqueue cannot strand the run in PRELUDE. Without this row those
    exceptions reached the timeline nowhere, and a lane that had blown up on
    every tick still closed clean on its eventual terminal. Only the first
    fault is kept, matching the KERNEL and FRAMEWORK phase-spanning events.

    No-ops when the lane has not opened yet or has already finished: there is
    then no event to attach to, and fabricating one would invent a lane the
    session never engaged.
    """
    rows = _event_rows()
    if not rows or any(_as_dict(row.get("result")) or _as_dict(row.get("failure")) for row in rows):
        return
    sink = bound_sink(enablement_event_id(), producer=PRODUCER)
    if sink is None:
        return
    sink.record(
        SECTION_EVENT,
        {
            "failure": _failure_row(
                stage=stage,
                exc=exc,
                error_class=error_class or ("" if exc is not None else f"{stage}_failed"),
                message=message,
            )
        },
    )


@dataclass(frozen=True)
class LaneTerminal:
    """The terminal the lane reached.

    ``outcome`` is :data:`OUTCOME_SUCCEEDED` or :data:`OUTCOME_STALLED`.
    """

    outcome: str
    reason: str = ""
    stall_streak: int = 0

    def settled_outcome(self) -> str:
        """The outcome as the event reports it; an empty one is still pending."""
        return str(self.outcome or "").strip().lower() or OUTCOME_PENDING

    def result(self) -> dict[str, Any]:
        """The ``result`` block this terminal persists as."""
        return {
            "outcome": self.settled_outcome(),
            "reason": str(self.reason or ""),
            "stall_streak": int(self.stall_streak or 0),
        }


def finish(terminal: LaneTerminal) -> None:
    """Close the lane on the terminal it reached.

    Called where the terminal is *set*, not where it is later observed. A lane
    still working when the session ended is not closed here at all: finalize
    recovers it as ``interrupted``, because nothing judged it.

    A spool that cannot be read at close is noted and dropped: the lane
    teardown that asked for this close must not raise, and finalize recovers
    an event left open as interrupted.
    """
    from .assembler import event_parts

    sink = bound_sink(enablement_event_id(), producer=PRODUCER)
    if sink is None:
        return
    sequence = _open()
    end_time = _now()
    settled = terminal.settled_outcome()
    result = terminal.result()
    # Recorded on the close, on every path that reaches a terminal: the close is
    # the only writer of the verdict, so a path that skipped it would drop it.
    sink.record(SECTION_EVENT, {"result": result, "end_time": end_time})

    try:
        ext, derived = assemble_enablement_ext(
            event_parts(ENABLEMENT_EVENT_SECTIONS, event=enablement_event_id()),
            event=enablement_event_id(),
        )
        finish_event(
            EventHeader(EVENT_TYPE, enablement_event_id(), EVENT_KIND, _start_time()),
            sequence=sequence,
            status=derived or _status_for(settled, attempts=0),
            ext=ext,
            end_time=end_time,
        )
    except RECORDING_ERRORS as exc:
        note_failure(section=SECTION_EVENT, error=exc, detail=f"closing enablement event {enablement_event_id()}")


def assemble_enablement_ext(
    parts: Mapping[str, list[dict[str, Any]]],
    *,
    event: str,
) -> tuple[dict[str, Any], str]:
    """Assemble the enablement event's ``ext`` from its recorded rows.

    The returned status is empty when no write has closed the event, which
    leaves the caller's own reading standing.
    """
    header = _header(rows_for_event(parts.get(SECTION_EVENT) or [], event))
    rows = {
        section: wire_rows(sort_rows(rows_for_event(parts.get(section) or [], event), keys=keys), drop=("event_id",))
        for section, keys in _ROW_ORDER.items()
    }
    attempts = rows[SECTION_ATTEMPT]
    result = _as_dict(header.get("result"))
    failure = _as_dict(header.get("failure")) or None
    ext: dict[str, Any] = {
        "mode": str(header.get("mode", "")),
        "origin": str(header.get("origin", "")),
        "trigger": _as_dict(header.get("trigger")) or None,
        "attempts": {"rows": attempts},
        "revalidations": {"rows": rows[SECTION_REVALIDATION]},
        "result": result or None,
        "failure": failure,
    }
    status = _status_for(result.get("outcome"), attempts=len(attempts)) if result else ""
    # A fault the lane survived outranks a clean terminal: the exception is
    # what says the outcome was not come by cleanly, matching KERNEL/FRAMEWORK.
    if failure:
        status = STATUS_FAILED
    return ext, status


def _status_for(outcome: str, *, attempts: int) -> str:
    """The status the event reports: degraded when the lane closed on neither
    terminal, skipped when it ran no round at all."""
    settled = str(outcome or "").strip().lower()
    if settled == OUTCOME_SUCCEEDED:
        return STATUS_SUCCEEDED
    if settled == OUTCOME_STALLED:
        return STATUS_FAILED
    return STATUS_DEGRADED if attempts else STATUS_SKIPPED


def _header(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fold the event-level fragments into one header, rather than take
    ``rows[0]``, so a spool holding two does not drop the second."""
    header: dict[str, Any] = {}
    for row in rows:
        if isinstance(row, Mapping):
            header.update({key: value for key, value in row.items() if value not in (None, "")})
    return header


def _event_rows() -> list[dict[str, Any]]:
    """The lane's own event-level fragments, read back from the spool.

    Read from the spool rather than memory because nothing here holds the lane:
    its facts are written by six modules on different ticks and, on resume, by
    different processes.
    """
    from .assembler import recorded_rows

    return recorded_rows(SECTION_EVENT, event=enablement_event_id())


def _recorded_trigger() -> bool:
    """Whether the lane already recorded what opened it."""
    return any(_as_dict(row.get("trigger")) for row in _event_rows())


def _start_time() -> str:
    """The start time the open write stored, read back for the close."""
    for row in _event_rows():
        recorded = str(row.get("start_time") or "")
        if recorded:
            return recorded
    return ""


def _row_id(task_id: Any, attempt: Any) -> str:
    """The natural id of an authoring round's row: the specialist task id the
    dispatch and rearm both name it by, or its ordinal for a synthesised round.
    """
    task = str(task_id or "").strip()
    if task:
        return task
    return f"round{int(attempt or 0)}"


def _tail(value: Any) -> str | None:
    """The tail of a log, which is the part that names the gap."""
    text = str(value or "")
    if not text.strip():
        return None
    return text[-MAX_LOG_EXCERPT_CHARS:]


def _artifact_row(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Project one installed artifact, dropping the ``backup`` / ``source`` /
    ``existed`` bookkeeping, which is not a fact about the repair."""
    row = _as_dict(artifact)
    return {
        "target": str(row.get("target") or ""),
        "rel_target": str(row.get("rel_target") or ""),
        "kind": str(row.get("kind") or ""),
    }


def _config_row(config: Any) -> dict[str, Any] | None:
    """Project the env/arg layers a bench ran with."""
    row = _as_dict(config)
    if not row:
        return None
    return {
        "extra_server_args": str(row.get("extra_server_args") or ""),
        "extra_envs": {str(k): str(v) for k, v in _as_dict(row.get("extra_envs")).items()},
    }


def _stack_action_row(action: Any) -> dict[str, Any] | None:
    """Project the stack action a round acquired its capability through."""
    row = _as_dict(action)
    if not row:
        return None
    return {
        "framework": str(row.get("framework") or ""),
        "capability": str(row.get("capability") or ""),
        "acquisition_method": str(row.get("acquisition_method") or ""),
        "repo_url": str(row.get("repo_url") or ""),
        "ref": str(row.get("ref") or ""),
        "index_url": str(row.get("index_url") or ""),
        "reason": str(row.get("reason") or ""),
    }


def _runtime_row(runtime: Any) -> dict[str, Any]:
    """Project one provisioned framework runtime."""
    row = _as_dict(runtime)
    if not row:
        return {}
    return {
        "venv_root": str(row.get("venv_root") or ""),
        "bin_path": str(row.get("bin_path") or ""),
        "python_path": str(row.get("python_path") or ""),
        "installed_versions": {str(k): str(v) for k, v in _as_dict(row.get("installed_versions")).items()},
        "promoted": True,
    }


__all__ = [
    "AuthoringDispatch",
    "AuthoringRound",
    "LaneTerminal",
    "ENABLEMENT_EVENT_SECTIONS",
    "EVENT_COMPONENT",
    "EVENT_CYCLE",
    "EVENT_KIND",
    "EVENT_PHASE",
    "EVENT_TYPE",
    "MAX_LOG_EXCERPT_CHARS",
    "ORIGIN_BOOT",
    "ORIGIN_EVAL",
    "OUTCOME_PENDING",
    "OUTCOME_STALLED",
    "OUTCOME_SUCCEEDED",
    "PRODUCER",
    "ROUND_ADVANCED",
    "ROUND_KEPT",
    "ROUND_REVERTED",
    "SECTION_ATTEMPT",
    "SECTION_EVENT",
    "SECTION_REVALIDATION",
    "STATUS_DEGRADED",
    "STATUS_FAILED",
    "STATUS_SKIPPED",
    "STATUS_SUCCEEDED",
    "assemble_enablement_ext",
    "enablement_event_id",
    "finish",
    "record_dispatch",
    "record_fault",
    "record_revalidation",
    "record_revalidation_outcome",
    "record_round",
    "record_trigger",
]
