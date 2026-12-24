# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: between passes: the inbox's commands, a stop that was asked, the budget, a revisit, before_pass and a round's end.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from arbor import component, directions, lifecycle, triggers
from arbor.cli import review
from arbor.directions import revisit
from arbor.launcher import rounds
from arbor.lifecycle import conflicts
from arbor.records import inbox, retraction
from arbor.pack import load_campaign
from arbor.state import CampaignState

from arbor.master.layout import (
    BUDGET_SAID,
    _ABORTED_FILE,
    _DEADLINE_ATTR,
    _DEADLINE_REASON,
    _EVENT_KIND,
    _EXIT_OUTCOME,
    _HANDOFF_OUTCOME,
    _MINUTE_S,
    _MINUTE_S_FLOAT,
    _PENDING_OUTCOME,
    _STAMP,
    _STEP_EXIT,
    _STEP_RUN,
    _STOP_OUTCOME,
)
from arbor.master.clock import _aborted_exit, _best_text, _now, _record_spent, _target_reached
from arbor.master.session import Session, _cluster

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.master")


def _next_kind(s, state) -> str | None:
    """The next iteration's kind for its estimate (``component.next_kind``): a chapter's own, or an ordinary one. A
    master whose dossier took two hours ended there with its map written and no work order, because the next
    iteration was estimated at the dossier's length."""
    return component.next_kind(s.campaign, state, s.session_dir, s.arbor_root)


def _round_end(campaign, session_dir: Path, state_path: Path, roll) -> str:
    """Run the pending round end's A/B and book it (arbor/launcher/rounds.py).

    "next" (confirmed: the next round starts), "pending" (incomplete: try again),
    "stop" (STOP written for the operator), "handoff" (too little time left in a
    rolling chunk: the next chunk runs the A/B first) or "exit" (too little time
    left in a job that does not roll).
    """
    pend = rounds.pending(session_dir)
    state = CampaignState.load(state_path)
    if not rounds.hook(campaign):
        out = rounds.stop(
            state,
            session_dir,
            f"round end {pend['end']} ({pend['trigger']}) is pending, "
            f"but this launch has no A/B hook ({rounds.ENV_HOOK}, the config's "
            "round_ab, or Arbor's own)",
        )
        state.save(state_path)
        return out
    need = rounds.ab_minutes(campaign, pend.get("trigger")) * _MINUTE_S
    now = time.time()
    if roll:
        deadline = roll.switch_at()
    else:
        deadline = now + 2 * need
        job = os.environ.get("SLURM_JOB_ID")
        chain = _cluster() if job else None
        if chain is not None:
            left = chain.job_timeleft(job)
            if left is not None:
                deadline = min(deadline, now + left - 15 * _MINUTE_S)
    # Under a host (one whose campaign owns its KEEPs: the only kind that ends a round), the A/B ends by the
    # earlier of the host's deadline and this job's hand-off time, less the margin every phase keeps.
    bound = component.bound_of(session_dir)[0] if component.is_component(campaign) else None
    if bound is not None:
        deadline = min(deadline, bound - component.DEADLINE_MARGIN_S)
    if now + need > deadline:
        print(
            f"[arbor] round: end {pend['end']}'s A/B needs {need / _MINUTE_S:.0f} min and "
            f"{max(0.0, deadline - now) / _MINUTE_S:.0f} remain -- "
            + ("handing off; the next chunk runs it first" if roll else "exiting; the next launch runs it first")
        )
        return _HANDOFF_OUTCOME if roll else _EXIT_OUTCOME
    summary = rounds.run_ab(campaign, session_dir, deadline)
    state = CampaignState.load(state_path)
    outcome = rounds.apply(campaign, state, session_dir, summary)
    if outcome == "next" and directions.after_round_end(campaign, state, session_dir, pend["trigger"]) == _STOP_OUTCOME:
        outcome = _STOP_OUTCOME
    state.save(state_path)
    if outcome == _PENDING_OUTCOME and roll:
        return _HANDOFF_OUTCOME
    return outcome


# ── what each pass must clear ─────────────────────────────────────────────────


@dataclass
class Step:
    """What ``before_pass`` decided: ``run`` the pass at ``iteration``; a pending ``round_end``; loop ``again``;
    ``exit`` the loop; or ``return`` ``rc`` at once (a rolling chunk's handoff). The driver's loop adds ``handover``:
    the next pass is the other side's, and this command stops before it (``arbor master``, ``arbor worker``)."""

    kind: str
    iteration: int = 0
    state: CampaignState | None = None
    rc: int = 0


def _reload_measurement(s: Session) -> None:
    """RELOAD THE MEASUREMENT BLOCK EACH ITERATION.

    `state` is re-read from disk every iteration, so the BAR can be
    corrected between iterations (a campaign's bar-fixing script does
    exactly that). The BANDS could not: load_campaign() runs once before
    this loop, and gate.py reads threshold_rel / noise_band_pct /
    secondary_noise_band_pct off that in-memory pack. Editing pack.yaml
    mid-run did nothing, and the only way to widen a band was to resubmit
    the job -- which, since the driver IS the batch script, costs the
    allocation and a container rebuild.

    That asymmetry mattered. A band narrower than the measurement noise
    silently rejects real work, and the noise is routinely underestimated:
    a spread from a pair of runs on one node can be several times smaller
    than what re-measuring a byte-identical tree on its own node shows.
    Without the refresh, a widened band takes effect only when the next
    campaign starts, after every iteration under a bar it cannot reach.

    Only the measurement block is refreshed. Validators, protected paths
    and tools stay pinned to what the campaign started with, so a
    mid-run pack edit cannot change what is measured or what is allowed
    to change -- only the thresholds that interpret the result.
    """
    try:
        _fresh = load_campaign(s.config_path, s.arbor_root)
        _new_meas = _fresh.pack.objective.get("measurement", {})
        _old_meas = s.campaign.pack.objective.get("measurement", {})
        if _new_meas and _new_meas != _old_meas:
            changed = {k: (_old_meas.get(k), v) for k, v in _new_meas.items() if _old_meas.get(k) != v}
            s.campaign.pack.objective["measurement"] = _new_meas
            for k, (was, now) in sorted(changed.items()):
                print(f"[arbor] measurement.{k}: {was} -> {now} (pack reloaded)")
    except Exception as e:  # a pack that cannot be read again leaves the loaded measurement block in use
        _logger.debug("the pack was not reloaded for its measurement block", exc_info=True)
        print(f"[arbor] pack reload failed ({e}) — keeping the loaded measurement block")


# ── the inbox (arbor/records/inbox.py): what each message does here ───────────────────


def _signed(m: dict) -> str:
    return f"message {m['id']}" + (f" from {m['from']}" if m.get("from") else "")


def _stop_by(session_dir, m: dict) -> tuple[str, str]:
    """``stop``: its alias, STOP, which the boundary (or the start's wait) acts on."""
    reason = (m.get("body") or {}).get("reason") or ""
    (Path(session_dir) / "STOP").write_text(f"stop: {_signed(m)}" + (f": {reason}" if reason else "") + "\n")
    return inbox.APPLIED, "STOP is written: the run ends at this boundary"


def _pause_by(session_dir, m: dict) -> tuple[str, str]:
    """``pause``: its alias, PAUSE, which the boundary acts on, as ``arbor pause`` asks."""
    from arbor import checkpoints

    reason = (m.get("body") or {}).get("reason") or ""
    checkpoints.request_pause(session_dir, f"{_signed(m)}" + (f": {reason}" if reason else ""))
    return inbox.APPLIED, "PAUSE is written: the run pauses at this boundary"


def _move_deadline(comp, session_dir, m: dict) -> tuple[str, str]:
    """``deadline``: a host's deadline moved (component.json, which the phase caps read, and the run's own)."""
    if comp is None:
        return inbox.REFUSED, "a standalone run has no host deadline: its time is time_budget_minutes"
    epoch = float(m["body"]["epoch"])
    component.move_deadline(session_dir, epoch, m["id"])
    comp.deadline = epoch
    return inbox.APPLIED, (
        f"the deadline is {component.iso(epoch)}" + ("; it has passed, so the run ends" if epoch <= time.time() else "")
    )


def _book_verdict(state_path, m: dict) -> tuple[str, str]:
    """``verdict``: the host's judgement of the session's KEEP ``keep``, booked as a NOTE row (the history the agent
    reads; no counter moves). Booking only: an ``invalid`` verdict starts no retraction."""
    body = m["body"]
    state = CampaignState.load(state_path)
    # Read again after a stop between its booking and its answer (delivery is at least once): booked once.
    booked = next(
        (
            r["host_verdict"]
            for r in state.lessons
            if isinstance(r, dict) and (r.get("host_verdict") or {}).get("message") == m["id"]
        ),
        None,
    )
    if booked is not None:
        return inbox.APPLIED, f"booked already: KEEP {booked['keep']} {booked['verdict']}"
    keeps = [r for r in state.lessons if isinstance(r, dict) and r.get("decision") == "KEEP"]
    n = body["keep"]
    if n > len(keeps):
        return inbox.REFUSED, f"no KEEP {n}: the session has {len(keeps)}"
    row, why = keeps[n - 1], body.get("why") or ""
    said = (
        f"the host's verdict on KEEP {n} (iteration {row.get('iteration')}: {str(row.get('change') or '')[:160]})"
        f": {body['verdict']}" + (f": {why}" if why else "")
    )
    state.lessons.append(
        {
            "iteration": state.iteration,
            "decision": "NOTE",
            "change": said,
            "ts": time.time(),
            "host_verdict": {
                "keep": n,
                "iteration": row.get("iteration"),
                "verdict": body["verdict"],
                "why": why,
                "message": m["id"],
                "from": m.get("from"),
            },
        }
    )
    state.save(state_path)
    print(f"[arbor] {said}")
    return inbox.APPLIED, f"booked: KEEP {n} {body['verdict']}" + (
        "; booking only: no retraction is started" if body["verdict"] == "invalid" else ""
    )


def _review_by(session_dir, config_path, m: dict) -> tuple[str, str]:
    """``review``: the review gate's decision, as ``arbor review approve|reject`` makes it."""
    body = m["body"]
    if review.status(session_dir) != review.PENDING:
        return inbox.REFUSED, f"no review waits (it is {review.status(session_dir) or 'not asked for'})"
    by = body.get("by") or m.get("from")
    problems = (
        review.approve(session_dir, config_path, body.get("note") or "", by)
        if body["decision"] == "approve"
        else review.reject(session_dir, body.get("note") or "", by)
    )
    if problems:
        return inbox.REFUSED, "; ".join(problems)
    return inbox.APPLIED, {"approve": "approved", "reject": "rejected"}[body["decision"]]


def _conflict_by(session_dir, arbor_root, m: dict) -> tuple[str, str]:
    """``conflict``: a person's decision on a skill conflict, as ``arbor conflicts pick|merge`` makes it."""
    body = m["body"]
    asked = conflicts.Decision(
        body["choice"], keep=body.get("keep"), note=body.get("note") or "", by=body.get("by") or m.get("from")
    )
    problems = conflicts.decide(session_dir, body["id"], asked, root=arbor_root)
    if problems:
        return inbox.REFUSED, "; ".join(problems)
    return inbox.APPLIED, f"{body['id']}: {body['choice']}"


def _review_decided(campaign, config_path, arbor_root, session_dir) -> None:
    """``review_decided``, once per decision of the review gate (review.json approved or rejected), when a start reads
    it: after its wait, or made before the start (``arbor review``, a review message). A decision already journaled,
    by its time, is not again; a gate a host or a flag skipped decided nothing."""
    doc = review.load(session_dir) or {}
    if doc.get("status") not in (review.APPROVED, review.REJECTED):
        return
    when = doc.get("decided_at_iso")
    if (lifecycle.last(session_dir, _EVENT_KIND, "review_decided") or {}).get("decided_at") == when:
        return
    triggers.fire(
        lifecycle.Scene(campaign, session_dir, arbor_root, config_path),
        "review_decided",
        None,
        budget_s=0,
        decision=doc["status"],
        by=doc.get("by"),
        decided_at=when,
        **({"note": doc["note"]} if doc.get("note") else {}),
    )


def _while_waiting(campaign, config_path, arbor_root, session_dir, comp):
    """The inbox while the start waits for a person (the review, a skill conflict): a stop, a deadline, the review and
    a conflict act; the rest waits for the first pass boundary. Each answered as a ``message`` event."""
    scene = lifecycle.Scene(campaign, session_dir, arbor_root, config_path)

    def fire(event, at=None, budget_s=None, **detail):
        return triggers.fire(scene, event, at, budget_s=0, **detail)

    handlers = {
        inbox.STOP: lambda m: _stop_by(session_dir, m),
        inbox.DEADLINE: lambda m: _move_deadline(comp, session_dir, m),
        inbox.REVIEW: lambda m: _review_by(session_dir, config_path, m),
        inbox.CONFLICT: lambda m: _conflict_by(session_dir, arbor_root, m),
    }
    return lambda: inbox.process(session_dir, handlers, fire=fire)


def _clear_by(s: Session, m: dict) -> tuple[str, str]:
    """``clear``: a person has put right what ended the run, and it goes on. ABORTED.md is set aside (kept, under
    its time), the streak that ended the run starts again, and a NOTE row says who cleared which cause and why.

    Refused when nothing ended the run, and for a stop that has its own way back and its own proof: a moved
    validator (``arbor repin`` pins it again), an unreachable model and a stuck server that is gone (each is set
    aside at a start). A node's stop reaches here only on the node it was written on (a start elsewhere sets it
    aside before the inbox is read): a person who has freed that node clears it."""
    state = CampaignState.load(s.state_path)
    # Read again after a stop between its booking and its answer (delivery is at least once): cleared once.
    done = next(
        (
            r["cleared"]
            for r in state.lessons
            if isinstance(r, dict) and (r.get("cleared") or {}).get("message") == m["id"]
        ),
        None,
    )
    if done is not None:
        return inbox.APPLIED, f"cleared already: {done.get('aborted')}"
    aborted = s.session_dir / _ABORTED_FILE
    ok, why = component.clearable(s.session_dir)
    if not ok:
        return inbox.REFUSED, why
    cause, by = component.aborted_cause(s.session_dir) or (None, None)
    moved = s.session_dir / f"ABORTED-cleared-{time.strftime(_STAMP, time.gmtime())}.md"
    aborted.rename(moved)
    reason = m["body"]["reason"].strip()
    said = (
        f"cleared by {_signed(m)}: {reason} (the run had stopped: "
        + (f"{cause}, by {by}" if cause else "no cause on its record")
        + ")"
    )
    state.invalid_streak = 0
    state.lessons.append(
        {
            "iteration": state.iteration,
            "decision": "NOTE",
            "change": said,
            "ts": time.time(),
            "cleared": {
                "cause": cause,
                "by": by,
                "reason": reason,
                "message": m["id"],
                "from": m.get("from"),
                "aborted": moved.name,
            },
        }
    )
    state.save(s.state_path)
    print(f"[arbor] {said}: ABORTED.md is now {moved.name}, and the not-measured streak starts again")
    return inbox.APPLIED, f"ABORTED.md set aside as {moved.name}: the run goes on"


def _read_inbox(s: Session) -> None:
    """The inbox at a pass boundary, before the boundary's own checks: a stop or pause in it acts at this boundary,
    through its alias; a verdict is booked; a deadline moves. A note waits for the iteration's prompt."""
    none_waits = {
        inbox.REVIEW: "no review waits: a review message acts while a new session waits for one",
        inbox.CONFLICT: "no skill conflict waits: a conflict message acts while the start waits for one",
    }

    def stop(m: dict) -> tuple[str, str]:
        s.exit_detail = f"stop: {_signed(m)}" + (
            f": {m['body']['reason']}" if (m.get("body") or {}).get("reason") else ""
        )
        return _stop_by(s.session_dir, m)

    inbox.process(
        s.session_dir,
        {
            inbox.STOP: stop,
            inbox.PAUSE: lambda m: _pause_by(s.session_dir, m),
            inbox.VERDICT: lambda m: _book_verdict(s.state_path, m),
            inbox.DEADLINE: lambda m: _move_deadline(s.comp, s.session_dir, m),
            inbox.CLEAR: lambda m: _clear_by(s, m),
            **{kind: (lambda m, why=why: (inbox.REFUSED, why)) for kind, why in none_waits.items()},
        },
        fire=getattr(s, "fire", None),
    )


def _stop_asked(s: Session) -> Step | None:
    """The run asked to end before anything is read: a STOP file, a pause, ABORTED.md, a KEEP that could not be
    taken back. The step that ends the loop, or None."""
    if (s.session_dir / "STOP").exists():
        print("[arbor] STOP file — exiting.")
        return Step(_STEP_EXIT)

    # `arbor pause` (arbor/checkpoints/): at this boundary, the driver's loop stops the server, writes the checkpoint
    # pause-NNNN and exits 76; `arbor run` with the same config continues.
    from arbor import checkpoints

    asked = checkpoints.pause_requested(s.session_dir)
    if asked is not None:
        print(f"[arbor] PAUSE asked{(': ' + asked['reason']) if asked.get('reason') else ''} — pausing here.")
        s.exit_reason, s.exit_detail = "paused", str(asked.get("reason") or "")
        return Step(_STEP_EXIT)

    # Checked here, not only inside the pass: a run of not-measured iterations writes
    # ABORTED.md and returns normally, so without this the loop would keep retrying a
    # broken harness until the allocation ran out.
    if (s.session_dir / _ABORTED_FILE).exists():
        print("[arbor] ABORTED.md present — exiting.")
        print((s.session_dir / _ABORTED_FILE).read_text())
        s.exit_reason, s.exit_detail = _aborted_exit(s.session_dir)
        return Step(_STEP_EXIT)

    # A KEEP the agent found invalid that could not be taken back (arbor/records/retraction.py):
    # the run ends, exit 0, saying so, with the finding as the detail. A host retires the
    # branch rather than import a tree that holds the invalid change.
    conflict = s.session_dir / retraction.CONFLICT_FILE
    if conflict.exists():
        detail = (conflict.read_text().splitlines() or [""])[0]
        print(f"[arbor] {retraction.CONFLICT_FILE} present — exiting: {detail}")
        s.exit_reason, s.exit_detail = retraction.CONFLICT_REASON, detail
        return Step(_STEP_EXIT)
    return None


def _budget_stop(s: Session, state: CampaignState, iteration: int) -> Step | None:
    """The run's own limits: the iteration count, the time budget spent, an iteration that does not fit what is
    left of it. Records the time spent on the way. The step that ends the loop, or None."""
    if s.args.max_iters and iteration > s.args.max_iters:
        print(f"[arbor] Reached max iterations ({s.args.max_iters}) — exiting.")
        return Step(_STEP_EXIT)

    elapsed_min = (_now(s) - s.start_time) / _MINUTE_S_FLOAT
    if not s.comp:
        _record_spent(s.session_dir, elapsed_min * _MINUTE_S_FLOAT)
    if s.time_budget and elapsed_min >= s.time_budget:
        print(f"[arbor] Time budget exhausted ({elapsed_min:.1f}/{s.time_budget} min) — exiting.")
        # The record says why a run with work left ended: `done` alone read as a campaign that had finished.
        s.exit_detail = f"{BUDGET_SAID} is spent ({elapsed_min:.0f} of {s.time_budget:g} min)"
        return Step(_STEP_EXIT)
    # And an iteration starts only if it fits what is left (a standalone run's budget, a worker's share of one), as
    # under a host's deadline: by the session's own measured iterations. With none measured the estimate is a guess,
    # and a guess does not end a run that still has time.
    if s.time_budget:
        est, basis = component.estimate(state.lessons, _next_kind(s, state), s.campaign.config)
        if basis != "default" and elapsed_min + est / _MINUTE_S_FLOAT > s.time_budget:
            print(
                f"[arbor] The next iteration (est {est / _MINUTE_S:.0f} min, {basis}) does not fit the time budget "
                f"({elapsed_min:.1f} of {s.time_budget} min spent) — exiting."
            )
            s.exit_detail = (
                f"the next iteration (est {est / _MINUTE_S:.0f} min) does not fit {BUDGET_SAID} "
                f"({elapsed_min:.0f} of {s.time_budget:g} min spent)"
            )
            return Step(_STEP_EXIT)
    return None


def _arm_revisit(s: Session, state: CampaignState, iteration: int) -> None:
    """Arm the revisit of a NOT MEASURED change for this iteration, where one is due and fits."""
    # The revisit phase (arbor/directions/revisit.py): with every direction closed and time for one more iteration, a NOT
    # MEASURED change is measured once more before the round closes. Under a host or a rolling job the deadline was
    # checked above; a standalone run checks its time budget here.
    cfg = s.campaign.config
    if cfg.get("docker_container") and cfg.get("workspace_root"):
        try:
            ok, line = revisit.time_fits(state, None if s.comp else s.time_budget, s.start_time)
            waiting = len(revisit.pending(s.session_dir))
            armed = revisit.arm(
                revisit.Where(cfg["docker_container"], cfg, s.session_dir),
                iteration,
                state,
                ok,
                last=bool(waiting) and _last_that_fit(s, state, iteration, waiting),
            )
            if armed:
                print(
                    f"[arbor] revisit: iteration {iteration} measures iteration {armed['of']}'s change again ({line})"
                )
        except Exception as exc:  # without it the round closes as it did before
            _logger.debug("no revisit was armed before a pass", exc_info=True)
            print(f"[arbor] WARNING: no revisit armed: {exc}")


def before_pass(s: Session) -> Step:
    """What the next pass must clear, in the order the loop has always checked it, the inbox first (arbor/records/inbox.py):
    a stop or pause message acts at this boundary through its alias."""
    s.map_set()
    _read_inbox(s)
    stop = _stop_asked(s)
    if stop is not None:
        return stop

    state = CampaignState.load(s.state_path)
    iteration = state.iteration + 1
    _reload_measurement(s)

    stop = _budget_stop(s, state, iteration)
    if stop is not None:
        return stop

    # A round end (arbor/launcher/rounds.py) runs its A/B before any iteration. Never under a host
    # that gates and merges every KEEP (component.host_gates): rounds.hook is None there.
    owns = not component.host_gates(s.campaign)
    if owns and rounds.pending(s.session_dir):
        return Step("round_end", iteration, state)

    # The target a confirmed round-end A/B set, else the config's. Not under a host that
    # gates: what Arbor keeps is the host's to gate, and its deadline ends the run.
    target = s.target()
    if owns and _target_reached(state, target, s.direction):
        if not rounds.hook(s.campaign):
            print(f"[arbor] Target reached: {_best_text(state, s.unit)} — exiting.")
            return Step(_STEP_EXIT)
        # Not a stop: the round ends, with a same-node A/B first.
        rounds.request(s.session_dir, state, "target", f"target {target} {s.unit} reached: {_best_text(state, s.unit)}")
        state.save(s.state_path)
        return Step("again")

    # Start an iteration only if it can finish before the switch; else hand off.
    if s.roll and not s.roll.may_start_iteration(state, _next_kind(s, state)):
        return Step("return", rc=s.roll.handoff(state))

    # The host's dossier pass (component.stop_at "map") ends once its map is set,
    # before any iteration works it: the host splits it among its Arbors.
    if s.comp and component.stops_at_map(s.campaign.config):
        mapped = component.map_ready(s.campaign, state, s.session_dir)
        if mapped:
            s.exit_reason, s.exit_detail = "mapped", mapped
            return Step(_STEP_EXIT)

    # Component mode: likewise before the host's deadline; else exit 0, saying why
    # (`deadline`, or `map_exhausted` when the map's update round is what did not fit).
    if s.comp and not s.comp.may_start(state, _next_kind(s, state)):
        s.exit_reason = s.comp.reason
        return Step(_STEP_EXIT)
    # deadline_near: this iteration fits the host's deadline, and by the estimate the next would not.
    if s.comp and s.fired_near["iteration"] != iteration:
        near = component.last_that_fits(
            state.lessons, getattr(s.comp, _DEADLINE_ATTR, None), s.comp.clock(), _next_kind(s, state)
        )
        if near:
            s.fired_near["iteration"] = iteration
            s.fire("deadline_near", iteration, **near)

    _arm_revisit(s, state, iteration)
    return Step(_STEP_RUN, iteration, state)


def _last_that_fit(s: Session, state: CampaignState, iteration: int, waiting: int) -> bool:
    """Whether the iterations that still fit are no more than ``waiting`` (the changes in the revisit queue): by the
    host's deadline or the time budget against the next iteration's estimate, and by the iteration limit. A run with
    none of the three never ends by itself, so nothing is "last"."""
    est = max(1.0, component.estimate(state.lessons, component.ITERATION_KIND)[0])  # a revisit is an ordinary one
    fits: list[float] = []
    deadline = getattr(s.comp, _DEADLINE_ATTR, None) if s.comp else None
    if deadline is not None:
        fits.append((deadline - component.DEADLINE_MARGIN_S - s.comp.clock()) / est)
    elif s.time_budget:
        fits.append((s.time_budget * _MINUTE_S_FLOAT - (_now(s) - s.start_time)) / est)
    if s.args.max_iters:
        fits.append(s.args.max_iters - iteration + 1)
    return bool(fits) and int(min(fits)) <= waiting


def round_end(s: Session, iteration: int) -> Step:
    """The pending round end's A/B, booked (``_round_end``), and what the loop does next."""
    outcome = _round_end(s.campaign, s.session_dir, s.state_path, s.roll)
    if outcome != _PENDING_OUTCOME:
        s.fire("round_end", iteration, outcome=outcome)
    if outcome == _HANDOFF_OUTCOME:
        return Step("return", rc=s.roll.handoff(CampaignState.load(s.state_path)))
    if outcome == _EXIT_OUTCOME:
        if s.comp:
            # A host's run: the round end's A/B did not fit the host's time. It stays pending, and the exit says
            # which bound it was, as an iteration that did not fit says it (component.gate).
            name = component.bound_of(s.session_dir)[1]
            # With no bound of the host's (a run with no deadline and no hand-off time), what did not fit is the
            # scheduler's own job: the campaign goes on in the next one, as after a hand-off.
            s.exit_reason = _DEADLINE_REASON if name == component.DEADLINE else component.HANDED_OFF
            s.exit_detail = (
                "a round's end is pending: its A/B did not fit"
                + (" this job's own time" if name is None else "")
                + "; the next start runs it first"
            )
        return Step(_STEP_EXIT)
    if outcome == _PENDING_OUTCOME:
        time.sleep(s.args.cooldown)
    return Step("again")
