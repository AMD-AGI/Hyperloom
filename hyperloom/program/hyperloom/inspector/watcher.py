# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Polls a ``hyperloom run`` session directory and keeps what a client needs, in live or replay mode.

Two kinds of data come out of here:

* **Streams** are append-only and time-stamped: the scheduler's decisions, and, live, this machine's memory and GPU
  samples. Each is kept sorted by time; a client holds a count per stream and receives the items released since then.
  In replay a decision is released once the virtual clock passes its time, so a backward scrub shrinks the released
  prefix and the client gets a reset.
* **Views** are recomputed at the clock on every request (run facts, tests with their state and health, the branch
  graph, the timeline's bars and phase bands, measured rounds, graded gains, LLM spend, judge calls, badges).
  The blackboard behind them is read only by the watcher thread, on each poll: live as it stands, in replay as it stood
  at the clock. A replay seek only moves the clock; until the next poll has read the blackboard at it, a view of the
  past shows no blackboard rather than one later than the clock, and :meth:`Watcher.board_snapshot` waits for that
  poll.

Nothing here writes into the session directory, and every payload is redacted before it leaves the process.
"""

from __future__ import annotations

import bisect
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.blackboard.codec import encode
from hyperloom.inspector import artifacts as artifacts_mod
from hyperloom.inspector import host
from hyperloom.inspector.redact import redact
from hyperloom.inspector.session import (
    WRITERS,
    AgentResources,
    BoardView,
    GradedGain,
    PhaseBand,
    RunEnd,
    RunSession,
    TestBar,
    TestEntry,
    TestHealth,
    run_end,
)
from hyperloom.scheduling.decisions import DecisionKind
from hyperloom.session.manifest import SessionManifest
from hyperloom.session.processes import SchedulerState, SchedulerStatus

log = logging.getLogger(__name__)

DECISION = "decision"
METRICS = "metrics"
STREAMS = (DECISION, METRICS)
_INDEX_EVERY_SEC = 10.0
_METRIC_SAMPLES = 4000
_METRIC_EVERY_SEC = 5.0
_INFO, _WARNING, _ERROR = "info", "warning", "error"
NO_CLAIMS_IN_REPLAY = "Replay shows no claims: the session keeps only each claim's current state, not its history."
BOARD_PENDING = "The blackboard as it stood at the replay clock is being read."


class Clock:
    """Wall time in live mode; in replay, virtual time that runs at *speed* from the session start."""

    def __init__(self, replay: bool = False, speed: float = 1.0) -> None:
        self.replay = replay
        self.speed = speed
        self.start: float | None = None
        self.end: float | None = None
        self._anchor_virtual = 0.0
        self._anchor_wall = time.monotonic()
        self.paused = False

    def now(self) -> float:
        if not self.replay:
            return time.time()
        if self.start is None:
            return 0.0
        t = self._anchor_virtual
        if not self.paused:
            t += (time.monotonic() - self._anchor_wall) * self.speed
        return min(t, self.end) if self.end is not None else t

    def set_range(self, start: float | None, end: float | None) -> None:
        if not self.replay or start is None:
            return
        if self.start is None:
            self._anchor_virtual, self._anchor_wall = start, time.monotonic()
        self.start, self.end = start, end

    def seek(self, t: float | None = None, speed: float | None = None, paused: bool | None = None) -> None:
        current = self.now()
        if speed is not None and speed > 0:
            self.speed = speed
        if paused is not None:
            self.paused = paused
        self._anchor_virtual = current if t is None else max(self.start or t, t)
        self._anchor_wall = time.monotonic()

    def info(self) -> dict:
        return {
            "mode": "replay" if self.replay else "live",
            "now": self.now(),
            "start": self.start,
            "end": self.end,
            "speed": self.speed,
            "paused": self.paused,
        }


class Stream:
    """Time-sorted item list with release-by-clock.

    Cursors (``released``, ``upto``, ``between``) are absolute indices: trimming the head bumps ``dropped``, so a
    client's cursor stays valid after old items are gone.
    """

    def __init__(self) -> None:
        self.times: list[float] = []
        self.items: list[dict] = []
        self.dropped = 0

    def add(self, rec: dict, t: float | None) -> None:
        t = t if t is not None else (self.times[-1] if self.times else 0.0)
        i = bisect.bisect_right(self.times, t)
        self.times.insert(i, t)
        self.items.insert(i, {**rec, "_t": t})

    def released(self, clock: float) -> int:
        return self.dropped + bisect.bisect_right(self.times, clock)

    def upto(self, n: int) -> list[dict]:
        return self.items[: max(0, n - self.dropped)]

    def between(self, a: int, b: int) -> list[dict]:
        return self.items[max(0, a - self.dropped) : max(0, b - self.dropped)]

    def trim(self, keep: int) -> None:
        extra = len(self.items) - keep
        if extra > 0:
            del self.items[:extra], self.times[:extra]
            self.dropped += extra


@dataclass(frozen=True)
class SessionFiles:
    """What the session's own files said at the last poll: its manifest, or why it could not be read, its report once
    written, why parts of its blackboard cannot be read, and when the blackboard's latest entry was written."""

    manifest: SessionManifest | None = None
    manifest_error: str | None = None
    report: dict | None = None
    unreadable: tuple[str, ...] = ()
    board_last_entry_at: float | None = None


@dataclass(frozen=True)
class WatchOptions:
    """How a :class:`Watcher` reads the session: on the wall clock, or with *replay* on a virtual clock running at
    *speed*; it polls every *poll_sec* seconds."""

    replay: bool = False
    speed: float = 1.0
    poll_sec: float = 1.5


class Watcher:
    """Owns the session's readers and answers snapshot/stream queries; thread-safe."""

    def __init__(self, session_dir: Path, options: WatchOptions | None = None) -> None:
        options = options or WatchOptions()
        self.session_dir = Path(session_dir)
        self.session = RunSession(self.session_dir)
        self.clock = Clock(replay=options.replay, speed=options.speed)
        self.poll_sec = options.poll_sec
        self.lock = threading.RLock()
        self._board_read = threading.Condition(self.lock)
        self._seeks = 0
        self._board_seeks = -1
        self.version = 0
        self.streams = {name: Stream() for name in STREAMS}
        self.judge_calls: list[dict] = []
        self.files = SessionFiles()
        self.board: BoardView | None = None
        self.skipped_rows = 0
        self.scheduler: SchedulerStatus | None = None
        self.run_end: RunEnd | None = None
        self.agent_resources = AgentResources()
        self.gpu_problem: str | None = None
        self.watcher_error: str | None = None
        self.artifact_index = artifacts_mod.ArtifactIndex()
        self._last_index = -math.inf
        self._index_stale = True
        self._last_sample = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ----- polling -------------------------------------------------------------------------------------------

    def start(self) -> None:
        self._tick()
        self._thread = threading.Thread(target=self._run, name="inspector-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self.poll_sec):
            self._tick()

    def _tick(self) -> None:
        """One poll, the first one at :meth:`start` included. A poll that fails is logged with its traceback once per
        distinct error and shown as :attr:`watcher_error` (``run.watcher_error`` and an error badge) until a poll
        succeeds."""
        error = None
        try:
            self.poll()
        except Exception as exc:  # outermost loop of the watcher thread: logged, and shown in the snapshot
            error = f"polling {self.session_dir}: {type(exc).__name__}: {exc}"
            if error != self.watcher_error:
                log.warning("inspector: %s", error, exc_info=True)
        with self.lock:
            if error != self.watcher_error:
                self.watcher_error, self.version = error, self.version + 1

    def poll(self) -> None:
        """Read what the session wrote since the last poll, then the blackboard at the clock and, live, whether the run
        still runs; then, live and every few seconds, sample this machine. Only one thread polls: :meth:`start` once,
        then the watcher thread."""
        self._read_session()
        if self.clock.replay or time.time() - self._last_sample < _METRIC_EVERY_SEC:
            return
        self._last_sample = time.time()
        if self.scheduler is not None and self.scheduler.state is SchedulerState.OTHER_ENVIRONMENT:
            return  # this machine's figures would not be the run's
        sample = host.read_host()  # amd-smi can take seconds, so it runs without the lock that page requests take
        with self.lock:
            self._record_sample(sample)

    def _read_session(self) -> None:
        decisions, calls = self.session.new_decisions(), self.session.new_judge_calls()
        files, resources = self._read_files(), self.session.agent_resources()
        scheduler = None if self.clock.replay else self.session.scheduler()
        with self.lock:
            for rec in decisions:
                self.streams[DECISION].add(rec, float(rec["at"]))
            self.judge_calls.extend(calls)
            changed = bool(decisions or calls) or files != self.files
            self.files = files
            self._update_range()
            replay, at, seeks = self.clock.replay, self.clock.now(), self._seeks
        board = self.session.board_at(at) if replay else self.session.board_now()
        skipped = self.session.skipped_rows
        with self.lock:
            end = (
                None
                if replay
                else run_end(scheduler, self.streams[DECISION].items, files.report, self._last_activity(), board.tests)
            )
            facts = (board, skipped, scheduler, end, resources)
            changed |= facts != (self.board, self.skipped_rows, self.scheduler, self.run_end, self.agent_resources)
            self.board, self.skipped_rows, self.scheduler, self.run_end, self.agent_resources = facts
            self._board_seeks = seeks
            self._board_read.notify_all()
            # The index stays stale until a rebuild on a poll that saw no change: the last files a session writes (the
            # report's Markdown right after its JSON) come with no later change to rebuild on.
            self._index_stale |= changed
            now = time.monotonic()
            if self._index_stale and now - self._last_index > _INDEX_EVERY_SEC:
                self.artifact_index = artifacts_mod.index(self.session_dir)
                self._last_index, self._index_stale = now, changed
            if changed:
                self.version += 1

    def _record_sample(self, sample: host.HostSample) -> None:
        if sample.gpu_problem is not None and sample.gpu_problem != self.gpu_problem:
            log.warning("inspector: GPU metrics unavailable: %s", sample.gpu_problem)
        self.gpu_problem = sample.gpu_problem
        stream = self.streams[METRICS]
        stream.add({"memory": encode(sample.memory), "gpus": encode(sample.gpus)}, sample.t)
        stream.trim(_METRIC_SAMPLES)
        self.version += 1

    def _read_files(self) -> SessionFiles:
        session = self.session
        report, unreadable, last_entry = session.report(), session.unreadable(), session.board_last_entry_at
        try:
            return SessionFiles(session.manifest(), None, report, unreadable, last_entry)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            why = f"cannot read the run's manifest {session.layout.manifest}: {type(exc).__name__}: {exc}"
            return SessionFiles(None, why, report, unreadable, last_entry)

    def _update_range(self) -> None:
        """The replay runs from the run's start to its last record: a decision, a judge call, a blackboard entry or the
        report's close."""
        decisions, report, manifest = self.streams[DECISION].times, self.files.report, self.files.manifest
        ends = [float(report["closed_at"])] if report is not None else []
        if (last := self._last_activity()) is not None:
            ends.append(last)
        start = manifest.started_at if manifest is not None else (decisions[0] if decisions else None)
        self.clock.set_range(start, max(ends, default=start))

    def _last_activity(self) -> float | None:
        """When the session last recorded anything: its latest decision, judge call or blackboard entry."""
        times = [*self.streams[DECISION].times[-1:], *(float(c["at"]) for c in self.judge_calls[-1:])]
        if self.files.board_last_entry_at is not None:
            times.append(self.files.board_last_entry_at)
        return max(times, default=None)

    # ----- views ---------------------------------------------------------------------------------------------

    def _board_at(self, clock: float) -> BoardView | None:
        """The blackboard view to show at *clock*: ``None`` in replay while the last poll read it later than *clock*."""
        if self.clock.replay and self.board is not None and self.board.at > clock:
            return None
        return self.board

    def _report_at(self, clock: float) -> dict | None:
        """The report once *clock* has passed its close, unless a decision or judge call by then is later than it: that
        record belongs to a leg resumed since, which has not closed yet."""
        report = self.files.report
        if report is None:
            return None
        closed_at = float(report["closed_at"])
        return report if closed_at <= clock and self._last_record_at(clock) <= closed_at else None

    def _last_record_at(self, clock: float) -> float:
        """The time of the latest decision or judge call at or before *clock*."""
        decisions = self.streams[DECISION].times
        released = bisect.bisect_right(decisions, clock)
        calls = (float(call["at"]) for call in self.judge_calls if float(call["at"]) <= clock)
        return max([*decisions[released - 1 : released], *calls], default=-math.inf)

    def _ended_at(self, clock: float) -> float | None:
        """When the run had ended by *clock*, ``None`` while it runs: live, its end (a stop or its report, or the last
        result or withdrawal of the tests requested after it; for a scheduler that exited without either, its last
        activity); in replay, its report's close once that is shown."""
        if not self.clock.replay:
            return None if self.run_end is None else self.run_end.at
        report = self._report_at(clock)
        return None if report is None else float(report["closed_at"])

    def _judge_calls_at(self, clock: float) -> list[dict]:
        return [
            {"call_id": i, "at": call["at"], "failed": bool(call["error"])}
            for i, call in enumerate(self.judge_calls)
            if not self.clock.replay or float(call["at"]) <= clock
        ]

    def _summary(self, board: BoardView | None, decisions: list[dict]) -> dict:
        """The phase the run last entered among the decisions released, and what the blackboard says of its baseline, commits and
        spend (``None`` while it is not shown)."""
        shown = board is not None
        return {
            "phase": _current_phase(decisions),
            "board_at": board.at if shown else None,
            "baseline": encode(board.baseline) if shown else None,
            "commits": encode(board.commits) if shown else None,
            "llm_usd": board.llm_usd if shown else None,
            "gpu_hours": board.gpu_hours if shown else None,
            "held_card_hours": board.held_card_hours if shown else None,
        }

    def _gain(self, board: BoardView | None) -> dict | None:
        """Each commit's graded gain in the session's metric; ``None`` while the blackboard or the manifest is not
        shown."""
        manifest = self.files.manifest
        if board is None or manifest is None:
            return None
        return encode(GradedGain.of(board, manifest.metric))

    def run_info(self, clock: float) -> dict:
        return {
            "session_dir": str(self.session_dir),
            "session_id": self.session.layout.session_id,
            "manifest": encode(self.files.manifest) if self.files.manifest is not None else None,
            "report": self._report_at(clock),
            "scheduler": encode(self.scheduler) if self.scheduler is not None else None,
            "end": encode(self.run_end) if self.run_end is not None else None,
            "watcher_error": self.watcher_error,
        }

    def _graph(self, board: BoardView | None) -> dict:
        return {
            "writers": [role.value for role in WRITERS],
            "branches": encode(board.branches) if board is not None else [],
            "edges": encode(board.edges) if board is not None else [],
        }

    def _timeline(self, tests: tuple[TestEntry, ...], decisions: list[dict], clock: float, ended: float | None) -> dict:
        """The bars and phase bands; a test in flight runs to *clock*, one the run left unfinished to its end."""
        end = clock if ended is None else ended
        return {
            "bars": encode(
                tuple(TestBar.at(test, end if test.health is TestHealth.UNFINISHED else clock) for test in tests)
            ),
            "bands": encode(PhaseBand.all_of(decisions)),
        }

    def seek(self, t: float | None = None, speed: float | None = None, paused: bool | None = None) -> None:
        """Move the replay clock (see :meth:`Clock.seek`); the blackboard read before it no longer answers
        :meth:`board_snapshot`."""
        with self.lock:
            self.clock.seek(t, speed=speed, paused=paused)
            self._seeks += 1

    def board_snapshot(self) -> dict | None:
        """Live, :meth:`snapshot`; in replay, the snapshot at the clock the latest poll read the blackboard at, once a
        poll after the latest seek has read it at or after the clock this was asked at (any poll after the latest
        seek, when a seek came since): ``None`` when none has within two poll periods."""
        if not self.clock.replay:
            return self.snapshot()
        with self._board_read:
            seeks, asked = self._seeks, self.clock.now()

            def read() -> BoardView | None:
                if self._board_seeks != self._seeks:
                    return None
                assert self.board is not None, "a poll that read the blackboard left none"
                return self.board if self._seeks != seeks or self.board.at >= asked else None

            board = self._board_read.wait_for(read, timeout=2 * self.poll_sec)
            return None if board is None else self.snapshot(at=board.at)

    def snapshot(self, include_streams: bool = True, at: float | None = None) -> dict:
        """Everything a client needs, at *at* (the current clock by default); redacted. The stream is optional (SSE
        view ticks)."""
        with self.lock:
            clock = self.clock.now() if at is None else at
            released = {name: s.released(clock) for name, s in self.streams.items()}
            board, ended = self._board_at(clock), self._ended_at(clock)
            # A test requested by the run's end and still without a result is unfinished, and its bar stops at the end.
            tests = () if board is None else tuple(test.ended_by(ended) for test in board.tests)
            artifacts = self._artifacts_at(clock)
            decisions = self.streams[DECISION].upto(released[DECISION])
            view = {
                "version": self.version,
                "clock": {**self.clock.info(), "now": clock},
                "run": self.run_info(clock),
                "summary": self._summary(board, decisions),
                "tests": encode(tests),
                "claims": encode(board.claims) if board is not None else None,
                "graph": self._graph(board),
                "timeline": self._timeline(tests, decisions, clock, ended),
                "points": encode(board.points) if board is not None else [],
                "gain": self._gain(board),
                "usage": encode(board.usage) if board is not None else [],
                "agent_resources": encode(
                    self.agent_resources.at(clock) if self.clock.replay else self.agent_resources
                ),
                "judge_calls": self._judge_calls_at(clock),
                "badges": self._badges(board is not None),
                "artifact_count": len(artifacts),
                "artifacts_cut_at": artifacts_mod.MAX_FILES if self.artifact_index.truncated else None,
                "released": released,
            }
            if include_streams:
                view["streams"] = {name: self.streams[name].upto(n) for name, n in released.items()}
            return redact(view)

    def _badges(self, board_shown: bool) -> list[dict]:
        """A badge for each reason what is shown may be incomplete or stale."""
        errors = (
            self.watcher_error,
            self.files.manifest_error,
            *self.files.unreadable,
            self.agent_resources.unreadable,
        )
        badges = [{"level": _ERROR, "text": why} for why in errors if why]
        if self.gpu_problem:
            badges.append({"level": _WARNING, "text": f"GPU metrics unavailable: {self.gpu_problem}"})
        if self.skipped_rows:
            skipped = f"{self.skipped_rows} rows of the session could not be read and are not shown."
            badges.append({"level": _WARNING, "text": skipped})
        if self.clock.replay:
            badges.append({"level": _INFO, "text": NO_CLAIMS_IN_REPLAY})
            if not board_shown:
                badges.append({"level": _INFO, "text": BOARD_PENDING})
        return badges

    def delta(self, cursors: dict[str, int]) -> dict:
        """Stream items released since *cursors*; ``reset`` when the clock moved back past one."""
        with self.lock:
            clock = self.clock.now()
            out: dict[str, Any] = {"clock": self.clock.info(), "version": self.version, "items": {}}
            for name, stream in self.streams.items():
                n = stream.released(clock)
                have = cursors.get(name, 0)
                if n < have:
                    return {"reset": True, "clock": out["clock"]}
                if n > have:
                    out["items"][name] = stream.between(have, n)
                cursors[name] = n
            return redact(out)

    def artifacts_at(self, clock: float) -> list[dict]:
        with self.lock:
            return self._artifacts_at(clock)

    def _artifacts_at(self, clock: float) -> list[dict]:
        """In replay, a file appears once the clock passes its mtime; files written after the last recorded event
        (or copied without their mtimes) all appear when the replay reaches its end."""
        if not self.clock.replay or (self.clock.end is not None and clock >= self.clock.end):
            return list(self.artifact_index)
        return [a for a in self.artifact_index if a["mtime"] <= clock]

    def conversation(self, call_id: str) -> dict | None:
        """The prompt, reply and error of judge call *call_id* (its number in the judge's log), redacted; ``None`` when
        there is no such call, or, in replay, it is later than the clock."""
        if not call_id.isdigit():
            raise ValueError(f"call_id is the number of a judge call, got {call_id!r}")
        with self.lock:
            index = int(call_id)
            if index >= len(self.judge_calls):
                return None
            call = self.judge_calls[index]
            if self.clock.replay and float(call["at"]) > self.clock.now():
                return None
            return redact({"call_id": index, **call})


def _current_phase(decisions: list[dict]) -> str:
    """The phase the time-ordered ``decisions`` last record the session entering; empty before the first."""
    return next((d["reason"] for d in reversed(decisions) if d["kind"] == DecisionKind.PHASE.value), "")
