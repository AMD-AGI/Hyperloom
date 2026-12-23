# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the bounds a turn runs under: the bench turn's end at its output, the turn's minutes, a phase's cap.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from arbor import checkpoints, component
from arbor import outcome as oc
from arbor.records import turn_metrics as _turn_metrics

from arbor.policy.claude_loop.values import _AGENT, _MINUTE_S, _MINUTE_WHOLE_S
from arbor.policy.claude_loop.shapes import _Watch
from arbor.policy.claude_loop.turn import _REACH, _Reach
from arbor.policy.claude_loop.bench import _detached_bench_pid

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


#: The bench turn: the harness ends it this long after the bench's output is written, if the agent has not
#: (an agent's wait loop that matched its own shell once never ended). Checked every DONE_POLL_S.
DONE_GRACE_S, DONE_POLL_S = 90.0, 10.0
#: How often the wait for a detached bench asks who else is on the node (arbor/measure/company.py).
COMPANY_POLL_S = _MINUTE_S


def _output_fresh(done: Path, since: float) -> bool:
    """Whether the bench's output file ``done`` is written and is this turn's: no older than a second before
    ``since``. A file that cannot be read is not."""
    try:
        return done.is_file() and done.stat().st_mtime >= since - 1
    except OSError:
        return False


async def _end_turn_at_output(task, done: Path, grace: float) -> str | None:
    """The bench's output is written and the turn's ``task`` still runs: the turn gets ``grace`` seconds to end by
    itself, then the harness ends it. The line saying that the harness ended it, which is the turn's output then;
    None when the turn ended by itself inside the grace, and its own result stands."""
    finished, _ = await asyncio.wait({task}, timeout=grace)
    if task in finished:
        return None
    # The turn's work is done and the harness ends it: its account says so, not that it was cut.
    _turn_metrics.harness_ends("the bench's output was written")
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:  # the end asked for above
        pass
    except Exception:  # noqa: BLE001 - the harness ends the turn whatever its task raised meanwhile
        _logger.debug("the turn the harness ended raised: %s", checkpoints.redact(traceback.format_exc()))
    print(
        f"[arbor] {done.name} is written: the harness ended the turn {grace:.0f} s later", file=sys.stderr, flush=True
    )
    return f"[arbor] the harness ended this turn: {done} was written and the agent had not finished {grace:.0f} s later"


def _wait_in_time(since: float, wait_cap: float | None) -> bool:
    """Whether the wait for a detached bench is inside its own bound still: ``wait_cap`` seconds after ``since``,
    or no bound at all (None: the turn's cap bounds the wait)."""
    return wait_cap is None or time.time() < since + wait_cap


async def _wait_while_bench_runs(watch: _Watch, since: float, pid: int, wait_cap: float | None) -> bool:
    """The wait for the detached bench ``pid`` while it runs, its output is not written and the wait is in time,
    asking about once a minute whether the campaign's own work shares the node (``watch.company``): True once it
    says so, where the wait ends; False when the wait ended any other way."""
    done, bench_dir, company = watch.done, watch.bench_dir, watch.company
    asked, shared = time.monotonic(), False
    while not _output_fresh(done, since) and _detached_bench_pid(bench_dir) == pid and _wait_in_time(since, wait_cap):
        await asyncio.sleep(DONE_POLL_S)
        if company is not None and time.monotonic() - asked >= COMPANY_POLL_S:
            asked = time.monotonic()
            shared = bool(await asyncio.to_thread(company))
            if shared:
                break
    return shared


async def _wait_detached_bench(task, watch: _Watch, since: float, grace: float, wait_cap: float | None) -> None:
    """The harness's wait for a detached bench that outlives its turn, whose ``task`` has ended: nothing where no
    bench is detached, none runs or its output is written already. It says what it waits for and how the wait
    ended."""
    done, bench_dir = watch.done, watch.bench_dir
    # The turn ended on its own (its text, or its error) before the output was written. A detached bench that still
    # runs is healthy until shown otherwise: an agent whose wait expired ends its turn over a replay that is half
    # done. So the harness waits, inside this turn's cap (_run_phase), while the bench's PID lives and the output
    # is not written; then a moment for the bench to end by itself, as the agent gets. A turn with no cap would
    # leave a hung bench waited on without end, no agent left to see it: that wait has its own bound (``wait_cap``,
    # component.bench_wait_seconds).
    pid = _detached_bench_pid(bench_dir) if bench_dir is not None and not task.cancelled() else None
    if pid is not None and not _output_fresh(done, since):
        t0 = time.monotonic()
        print(
            f"[arbor] the bench turn ended before {done.name} was written and the detached bench (pid {pid}) "
            f"still runs: the harness waits for it, "
            + (
                "within the turn's cap"
                if wait_cap is None
                else f"until {wait_cap / _MINUTE_WHOLE_S:.0f} min after the turn began (it has no cap)"
            ),
            file=sys.stderr,
            flush=True,
        )
        shared = await _wait_while_bench_runs(watch, since, pid, wait_cap)
        if shared:
            print(
                f"[arbor] waited {time.monotonic() - t0:.0f} s for the detached bench: the campaign's own work "
                f"shares the node with it, so the wait ends and its reading is not booked",
                file=sys.stderr,
                flush=True,
            )
            return
        until = time.monotonic() + grace
        while _output_fresh(done, since) and _detached_bench_pid(bench_dir) == pid and time.monotonic() < until:
            await asyncio.sleep(DONE_POLL_S)
        print(
            f"[arbor] waited {time.monotonic() - t0:.0f} s for the detached bench: "
            + (
                f"{done.name} is written"
                if _output_fresh(done, since)
                else "it ended without writing its output"
                if _wait_in_time(since, wait_cap)
                else "the wait ran out, and it wrote no output"
            ),
            file=sys.stderr,
            flush=True,
        )


async def _until_done(coro, watch: _Watch, since: float, grace: float = DONE_GRACE_S, wait_cap: float | None = None):
    """The turn, ended by the harness ``grace`` seconds after ``done`` is written (newer than ``since``); its output,
    or a line saying the harness ended it. With ``bench_dir``, a turn that ends first is followed by a wait for the
    detached bench there, until ``wait_cap`` seconds after ``since`` when the turn has no cap of its own.

    ``company``: asked about once a minute during that wait (arbor/measure/company.py); when it says true, the
    campaign's own work shares the node with the bench, and the wait ends there: the caller stops the bench and
    does not book its reading.

    ``done``, ``bench_dir`` and ``company`` are ``watch``'s (``_Watch``). Its ``floor_minutes`` is not read here:
    it is the bound's, which ``_run_phase`` asks for."""
    done = watch.done
    task = asyncio.ensure_future(coro)
    while not task.done():
        if _output_fresh(done, since):
            ended = await _end_turn_at_output(task, done, grace)
            if ended is None:
                return task.result()
            return ended
        await asyncio.sleep(DONE_POLL_S)
    await _wait_detached_bench(task, watch, since, grace, wait_cap)
    return task.result()


#: The row's count of the proposing turns the harness ended at the config's ``agent_turn_minutes`` (``_turns_within``).
TURNS_ENDED = "agent_turns_ended"
#: How much of what an ended turn said last the next turn's prompt holds; the session's account holds it whole.
SAID_LAST_CHARS = 3000


async def _end_turn_task(task) -> bool:
    """Cancel a turn's task and wait until it is through: the turn stops what it started as it ends
    (``_run_claude_once``), and that is waited for. True when this coroutine was itself cancelled meanwhile (the
    phase's cap, a stop): the caller raises it then, once the turn is through."""
    task.cancel()
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    return cancelled


async def _turns_within(turn, text: str, bound_s: float, again) -> str:
    """The proposing agent's turns of one iteration, none running longer than ``bound_s`` (the config's
    ``agent_turn_minutes``, component.agent_turn_seconds): the output of the turn that ends by itself.

    ``turn(text)`` is one turn (``_run_claude``). A turn still running at the bound is ended as a phase's cap ends
    one: it is cancelled, and what it started and left running is stopped before anything else happens, on this
    host and in the container (``_run_claude_once``). What differs from the cap is everything after: the iteration
    is not over and nothing is booked. What the turn changed stays in the trees, and the next turn is started with
    ``again(n, seconds)``'s prompt (``n``: how many turns were ended so far), which holds the notes that arrived
    meanwhile.

    The bound counts from the moment the turn reaches its model (``_Reach``: the first message a model wrote), and
    not before: a turn that waits for a model it cannot reach (``_run_claude_starts``, up to
    ``ARBOR_AGENT_CONNECT_WAIT_S``) has not run, and its end is that wait's. Ended inside the wait, the next turn
    would start the wait again and the model's being out of reach would never reach the loop. So that wait's error
    is raised here as without the bound, and a turn reached after part of the wait has the whole bound from then.
    A note so waits for the bound and a turn's wait for its model at most, not for the iteration's end.

    The whole runs inside the phase's own cap and a host's time bounds (``_run_phase``), which end it as they end
    one turn, in the wait for a model too. With no cap and no deadline, turns follow one another for as long as
    each runs to the bound."""
    ended = 0
    while True:
        reach = _Reach()
        token = _REACH.set(reach)
        try:
            task = asyncio.ensure_future(turn(text))  # the task keeps this context, and so this ``reach``
        finally:
            _REACH.reset(token)
        began = time.monotonic()
        try:
            while not task.done():
                if reach.waiting:  # not at its model yet: no bound of this key, until it is or the turn ends
                    await asyncio.wait({task, reach.contact}, return_when=asyncio.FIRST_COMPLETED)
                    continue
                left = (reach.at or began) + bound_s - time.monotonic()
                if left <= 0:
                    break
                await asyncio.wait({task}, timeout=left)
        except asyncio.CancelledError:
            await _end_turn_task(task)
            raise
        if task.done():
            return task.result()
        if await _end_turn_task(task):
            raise asyncio.CancelledError
        if not task.cancelled():  # it ended by itself in the moment it was being ended: its own end stands
            return task.result()
        ended += 1
        text = again(ended, time.monotonic() - (reach.at or began))


def _turn_bound_says(bound_s: float) -> str:
    """The proposing turn's prompt block when the config bounds a turn (``agent_turn_minutes``)."""
    return (
        f"## ONE TURN'S LENGTH\n"
        f"The harness ends a turn of yours after {bound_s / _MINUTE_WHOLE_S:.0f} min and starts the next turn of this same "
        f"iteration (the config's `agent_turn_minutes`). Nothing is booked for that and no work is discarded: "
        f"what the turn changed stays in the workspace, and its files stay where it wrote them. What it started "
        f"and left running is stopped, and the next turn knows only what is written down. So write what you "
        f"find into files as you go, and start no single command that needs longer than a turn has.\n"
    )


def _said_last(session_dir, iteration: int, limit: int = SAID_LAST_CHARS) -> str:
    """The last words of the iteration's proposing turn that was cut, from the session's account
    (arbor/records/account.py); "" when the account holds none (a turn that said nothing, an agent whose turns write no
    account). Never raises."""
    try:
        from arbor.records import account

        cut = [r for r in account.read(session_dir, iteration, _AGENT) if r.get("ended") == account.CUT]
        said = (
            "\n".join(
                str(b.get("text") or "")
                for b in (cut[-1].get("blocks") or [])
                if isinstance(b, dict) and not b.get("sub")
            )
            if cut
            else ""
        )
    except Exception:  # the next turn starts without it
        _logger.debug("the last words of the turn that was cut were not read", exc_info=True)
        return ""
    said = said.strip()
    return said if len(said) <= limit else "[...] " + said[-limit:]


def _turn_goes_on(ended: int, seconds: float, said: str = "", notes: str = "") -> str:
    """What the turn after one the harness ended at the config's ``agent_turn_minutes`` reads first: that it goes
    on with the same iteration, what the ended turn left, its last words (``said``), and the host's notes that
    arrived since the iteration's first prompt (``notes``, inbox.note_block)."""
    quoted = "\n".join(f"> {line}" for line in said.splitlines())
    return (
        f"## THIS ITERATION GOES ON\n"
        f"The turn before this one ran {seconds / _MINUTE_WHOLE_S:.0f} min, the longest one turn runs here (the config's "
        f"`agent_turn_minutes`), and the harness ended it: this is turn {ended + 1} of the same iteration. "
        f"Nothing was booked.\n"
        f"- What that turn changed is in the workspace as it left it, uncommitted, and its files are where it "
        f"wrote them. Read what is there first (`git status`, `git diff`, the iteration's directory) and go on "
        f"from it: do not start the work again.\n"
        f"- Everything it had started and left running was stopped with it: a build, a measurement, a server "
        f"it had started itself. Start again what you still need, and ask the server's health before you rely "
        f"on it.\n"
        f"- A measurement that was stopped gave no reading: take none from a file it left half written.\n"
        + (
            f"- What that turn said last (the session's `account.jsonl` holds all of it):\n\n{quoted}\n"
            if quoted
            else ""
        )
        + (f"\n{notes}" if notes else "")
    )


def _cut_by(bound: str | None) -> str:
    """The symptom of an iteration one of a host's time bounds cut (arbor/outcome.py): ``handoff`` for the hand-off
    time, after which the campaign goes on in the next job; ``deadline`` for the campaign's own end. ``bound`` is
    ``component.bound_name``'s, or a ``PhaseTimeout``'s."""
    return oc.HANDOFF if bound == component.HANDOFF else oc.DEADLINE


def _bound_says(bound: str | None) -> str:
    """The bound's name in a row's reason and the log."""
    return "the hand-off time" if bound == component.HANDOFF else "the deadline"


def _run_phase(coro, phase: str, config: dict, watch: _Watch | None = None):
    """``asyncio.run(coro)``: one agent turn (``phase`` is agent, server, bench or critic).

    Bounded by component.turn_seconds: in component mode the phase's cap or the time
    left before the earlier of a host's bounds (its deadline, its hand-off time),
    whichever is less; standalone, the turn's cap (the
    config's ``phase_minutes``; 0 is none). Past it the turn is cancelled and
    PhaseTimeout raised, which the caller books as NOT MEASURED: the turn's own cap
    counts toward the not-measured streak, and a host's bound (``by_deadline``, with
    ``bound`` naming which) does not.
    Unbounded, one agent turn can hang for hours (a critic's ``find /`` over network
    storage), and a session can keep iterating past its deadline. The harness's wait
    for a detached bench (``bench_dir``) is inside the same bound; with no bound, that
    wait alone has one (component.bench_wait_seconds).

    ``watch``: the bench turn's watch (``_Watch``), which the bench turn's call says whole and no other
    call says: ``done``, ``floor_minutes`` and ``bench_dir`` below are its fields.
    """
    done, floor_minutes, bench_dir = (
        (watch.done, watch.floor_minutes, watch.bench_dir) if watch is not None else (None, None, None)
    )
    timeout = component.turn_seconds(config, phase, floor_minutes=floor_minutes)
    bound = component.bound_name(config, phase, floor_minutes=floor_minutes)
    if done is not None:  # the bench turn: over once its output is written (_until_done)
        uncapped = bench_dir is not None and timeout is None
        coro = _until_done(
            coro,
            replace(watch, done=Path(done)),
            time.time(),
            wait_cap=component.bench_wait_seconds(config, floor_minutes) if uncapped else None,
        )
    component.phase(phase, timeout)  # the heartbeat's: the turn, and when it would be stuck
    if timeout is None:
        return asyncio.run(coro)
    if timeout <= 0:
        coro.close()
        raise component.PhaseTimeout(
            phase,
            0,
            f"{phase} phase not started: no time is left before {_bound_says(bound)} (component mode)",
            bound=bound or component.DEADLINE,
        )
    t0 = time.monotonic()
    try:
        return asyncio.run(asyncio.wait_for(coro, timeout))
    except (TimeoutError, asyncio.TimeoutError):  # one class from Python 3.11; two on 3.10, which images ship
        if time.monotonic() - t0 < timeout * 0.99:
            raise  # the agent's own, not the phase's
        why = (
            f"{phase} phase cut by {_bound_says(bound)} after {timeout:.0f} s (component mode)"
            if bound
            else None
            if component.is_component(config)
            else f"{phase} turn ran past its {timeout / _MINUTE_WHOLE_S:.0f}-min cap (standalone; the config's phase_minutes sets it)"
        )
        raise component.PhaseTimeout(phase, timeout, why, bound=bound) from None
