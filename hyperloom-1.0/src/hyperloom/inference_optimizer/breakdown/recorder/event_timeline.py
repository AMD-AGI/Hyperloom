# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The two timeline writes every recorded event makes, the envelope the CLI's preflight events share, and what a killed
session leaves."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from .event_ids import event_id, parse_event_id
from .event_rows import EVENT_ID_FIELD
from .event_sink import EventSink
from .recorder_warnings import RECORDING_ERRORS

__all__ = [
    "EVENT_STATUS_INTERRUPTED",
    "EVENT_STATUS_RUNNING",
    "OPEN_EVENT_STATUSES",
    "RESIDUAL_NO_EVENT",
    "RESIDUAL_RUNNING",
    "TIMELINE_SEQUENCE_FIELD",
    "EventHeader",
    "ResidualEvent",
    "build_envelope",
    "finish_event",
    "open_event",
    "preflight_envelope",
    "residual_events",
]

log = logging.getLogger(__name__)

#: The field the event-level fragment stores its timeline sequence under.
TIMELINE_SEQUENCE_FIELD = "timeline_sequence"

#: Status of an event whose shell has been written and which is still running.
EVENT_STATUS_RUNNING = "running"

#: Status of an event that never got its closing write. Distinct from every
#: terminal status because nothing judged the run: the fragments survived, the
#: verdict was never reached.
EVENT_STATUS_INTERRUPTED = "interrupted"

#: Statuses that mean an event is still open: the one :func:`open_event` writes,
#: and the absence of an event behind the fragments. Every other status is one a
#: closing write put there, so finalize leaves it alone. Stated this way round
#: because the terminal vocabulary is each event type's own -- a warm replay
#: closes ``rejected`` -- and an allowlist here would silently recover a status
#: it had not been told about, overwriting a real verdict with ``interrupted``.
OPEN_EVENT_STATUSES: frozenset[str] = frozenset({"", EVENT_STATUS_RUNNING})

#: An event on disk as ``running`` whose closing write never ran. Its sequence
#: is on the event-level fragment, so finalize updates that same entry.
RESIDUAL_RUNNING = "running"

#: Fragments with no event behind them. Finalize has to allocate a sequence.
RESIDUAL_NO_EVENT = "no_event"


@dataclass(frozen=True)
class EventHeader:
    """Which timeline event a write is about, and when it started."""

    event_type: str
    event: str
    kind: str = ""
    start_time: str = ""


class ResidualEvent(NamedTuple):
    """One event a killed session left behind."""

    event_id: str
    sequence: int | None
    state: str


def build_envelope(
    header: EventHeader,
    *,
    status: str,
    end_time: str = "",
    ext: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the envelope every event type shares."""
    from ..workflow_contract import event_semantics

    parse_event_id(header.event)
    envelope: dict[str, Any] = {
        "type": str(header.event_type),
        "id": str(header.event),
        "status": str(status),
    }
    if header.kind:
        envelope["kind"] = str(header.kind)
    if header.start_time:
        envelope["start_time"] = str(header.start_time)
    if end_time:
        envelope["end_time"] = str(end_time)
    envelope["ext"] = dict(ext or {})
    envelope.update(event_semantics(header.event_type, status, envelope["ext"]))
    return envelope


def preflight_envelope(event: Mapping[str, Any]) -> dict[str, Any]:
    """Build the envelope of an event the CLI authors whole during preflight.

    ``install`` and ``model_gate`` run before the Coordinator exists, so outside
    any phase and macro cycle: the id names the stage itself, the way
    ``stage_reached`` does. A stored event keeps its timeline sequence, so
    writing the envelope updates that entry rather than adding one.
    """
    from ...session.sbd_v6 import set_timeline_sequence, timeline_sequence

    event_type = str(event["type"])
    envelope = build_envelope(
        EventHeader(event_type, event_id(event_type, 0, event_type), str(event["kind"]), str(event["start_time"])),
        status=str(event["status"]),
        end_time=str(event.get("end_time") or ""),
        ext=event["ext"],
    )
    sequence = timeline_sequence(event)
    if sequence is not None:
        set_timeline_sequence(envelope, sequence)
    return envelope


def open_event(
    header: EventHeader,
    *,
    event_section: str,
    producer: str,
    ext: Mapping[str, Any] | None = None,
) -> int | None:
    """Write the event shell and store its sequence on the event-level fragment."""
    from ...session.sbd_v6 import record_write_warning, timeline_sequence, write_timeline_event

    already = _opened_sequence(header.event, event_section=event_section)
    if already is not None:
        return already

    envelope = build_envelope(header, status=EVENT_STATUS_RUNNING, ext=ext)
    try:
        write_timeline_event(envelope)
    except RECORDING_ERRORS as exc:
        log.debug("timeline: failed to open %s event %s", header.event_type, header.event, exc_info=True)
        _park(record_write_warning, component=f"timeline.{header.event_type}.open", exc=exc)
        return None

    sequence = timeline_sequence(envelope)
    sink = EventSink(header.event, producer=producer)
    payload: dict[str, Any] = {TIMELINE_SEQUENCE_FIELD: sequence}
    if header.start_time:
        payload["start_time"] = str(header.start_time)
    sink.record(event_section, payload)
    from .outcome_stage import EVENT_STAGES, record_stage_reached

    if header.event_type in EVENT_STAGES:
        from ...session.session_binding import bound_session

        record_stage_reached(bound_session(), header.event_type)
    return sequence


def finish_event(
    header: EventHeader,
    *,
    sequence: int | None,
    status: str,
    ext: Mapping[str, Any],
    end_time: str = "",
) -> Path | None:
    """Update the event in place with its assembled ``ext`` and final status."""
    from ...session.sbd_v6 import record_write_warning, set_timeline_sequence, write_timeline_event

    envelope = build_envelope(header, status=status, end_time=end_time, ext=ext)
    if sequence is not None:
        set_timeline_sequence(envelope, sequence)
    try:
        return write_timeline_event(envelope)
    except RECORDING_ERRORS as exc:
        log.debug("timeline: failed to close %s event %s", header.event_type, header.event, exc_info=True)
        _park(record_write_warning, component=f"timeline.{header.event_type}.finish", exc=exc)
        return None


def _opened_sequence(event: str, *, event_section: str) -> int | None:
    """The sequence an earlier :func:`open_event` took, from the event-level fragment.

    ``None`` when the event has not been opened yet or the spool cannot be read.
    """
    from ...session.sbd_v6 import timeline_sequence

    from .assembler import recorded_section

    rows = recorded_section(event_section, detail=f"checking whether event {event} is already open")
    for row in rows:
        if str(row.get(EVENT_ID_FIELD) or "") != str(event):
            continue
        sequence = timeline_sequence(row)
        if sequence is not None:
            return sequence
    return None


def residual_events(
    event_rows: Iterable[Mapping[str, Any]],
    *,
    event_type: str,
) -> list[ResidualEvent]:
    """Classify the events that fragments describe but the timeline does not."""
    from ...session.sbd_v6 import read_timeline_events, timeline_sequence

    from ...session.session_binding import bound_session_or_none

    session = bound_session_or_none()
    on_disk: dict[str, str] = {}
    if session is not None:
        for stored in read_timeline_events(session):
            if str(stored.get("type") or "") != str(event_type):
                continue
            stored_id = str(stored.get("id") or "")
            if stored_id:
                on_disk[stored_id] = str(stored.get("status") or "")

    residual: list[ResidualEvent] = []
    seen: set[str] = set()
    for row in event_rows:
        if not isinstance(row, Mapping):
            continue
        event = str(row.get(EVENT_ID_FIELD) or "")
        if not event or event in seen:
            continue
        seen.add(event)
        if on_disk.get(event, "") not in OPEN_EVENT_STATUSES:
            continue
        sequence = timeline_sequence(row)
        residual.append(
            ResidualEvent(
                event_id=event,
                sequence=sequence,
                state=RESIDUAL_RUNNING if sequence is not None else RESIDUAL_NO_EVENT,
            )
        )
    return residual


def _park(record_warning: Any, *, component: str, exc: BaseException) -> None:
    """Persist a writer failure for the next export, best-effort."""
    from ...session.session_binding import bound_session_or_none

    session = bound_session_or_none()
    if session is None:
        log.warning("timeline: %s failed with no session bound, so it cannot be parked: %r", component, exc)
        return
    try:
        record_warning(session, component=component, exc=exc)
    except RECORDING_ERRORS:
        # The sidecar is what makes the parked failures above visible in the export, so losing it is the point at
        # which the original failure would otherwise go unreported entirely.
        log.warning(
            "timeline: cannot park the %s failure %r; it will not reach the export", component, exc, exc_info=True
        )
