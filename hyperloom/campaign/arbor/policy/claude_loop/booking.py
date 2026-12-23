# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: how an iteration that ended is booked: its outcome, a row not measured, the revert, the dead ends.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path
from arbor import outcome as oc
from arbor.state import Recorded

from arbor.policy.claude_loop.values import (
    _CHECKOUT,
    _CLEAN,
    _CLEAN_UNTRACKED,
    _DEAD_END,
    _INVALID,
    _KEEP,
    _PROBE,
    _REVERT,
    _SESSION_FILE,
)
from arbor.policy.claude_loop.shapes import _Pass, _Rejected, _Said
from arbor.policy.claude_loop.turn import _write_aborted


def _streak_stop(state, by: str | None, reason: str) -> str:
    """ABORTED.md's message, and the exit record's detail, when as many iterations in a row as the run allows had
    no measurement: what happened and by whose doing, so its reader looks in the right place. The rows say whose
    each was (``by``, arbor/outcome.py): the agent's (its turn could not run, left undone what it owed, or its own
    doing took the measurement away: a bench that shared the node with its other work, a change it never built),
    the node's, or else the harness's, which is the sentence this stop always had.

    The iterations it names are the ones that counted: a deliberate stop from outside (a host's deadline, its
    hand-off time) is not measured either, and holds the count where it was, so it is not one of them."""
    n = state.invalid_streak
    rows = [
        row
        for row in state.lessons or ()
        if isinstance(row, dict) and row.get("decision") == _INVALID and row.get("cause") not in oc.OUTSIDE_STOPS
    ][-n:]
    which = "each" if len(rows) == n and all(row.get("by") == by for row in rows) else "the last"
    between = _between(state, rows)
    if by == oc.AGENT:
        return (
            f"{n} iterations in a row had no measurement, {which} on the agent's side (its turn could not run, "
            f"left undone what it owed, or its own doing took the measurement away): the run stops until that "
            f"is put right.{between} Last: {reason}"
        )
    if by == oc.ENVIRONMENT:
        return (
            f"{n} iterations in a row had no measurement, {which} because of the node: the run stops on this "
            f"node.{between} Last: {reason}"
        )
    return f"{n} consecutive not-measured iterations — the harness is broken, not the campaign.{between} Last: {reason}"


def _between(state, rows: list[dict]) -> str:
    """For the streak's stop: the iterations that lay between the unmeasured ones and did not start the count
    again, because they stopped before the step that failed (arbor/state.py ``_streak_starts_again``). "" when
    the unmeasured ones followed one another."""
    its = [row.get("iteration") for row in rows if isinstance(row.get("iteration"), int)]
    if len(its) < 2:
        return ""
    mine = set(its)
    others = sorted(
        {
            row["iteration"]
            for row in state.lessons or ()
            if isinstance(row, dict)
            and isinstance(row.get("iteration"), int)
            and min(its) < row["iteration"] < max(its)
            and row["iteration"] not in mine
            and row.get("decision") in (_KEEP, _REVERT, _PROBE)
        }
    )
    if not others:
        return ""
    name = oc.PHASES[min(max(int(state.invalid_streak_step or 0), 0), len(oc.PHASES) - 1)]
    return (
        f" They are iterations {', '.join(map(str, its))}: of the {len(others)} between them "
        f"({', '.join(map(str, others))}) none got as far as the {name} step, the furthest step that failed "
        f"among them, so none says that step works, and the count went on."
    )


def _moved_stop(moved: dict[str, tuple[str, str]]) -> str:
    """ABORTED.md's message for pinned validators that moved, each with its pinned digest and the one it has now. Its
    first words are the mark ``arbor repin`` and the next start know it by (arbor/cli/repin.py)."""
    from arbor.cli import repin

    files = "; ".join(f"{path}: pinned {old[:12]}, now {new[:12]}" for path, (old, new) in sorted(moved.items()))
    return (
        f"{repin.ABORT_MARKS[0]}, so no iteration can be measured until it is restored or pinned again "
        f"({files}). Restore it and start the same command again; or, when its new content is the one to judge "
        f'by, pin it with `python3 -m arbor repin --session <session> --reason "<why>"`, then start again.'
    )


def _outcome(state, phase: str, symptom: str, **evidence) -> "oc.Outcome":
    """What the iteration that stopped here books (arbor/outcome.py, the one place a verdict is decided), with its
    cause and whose fault it is on the row about to be recorded. A serving failure is read with what the node has
    shown (``state.node``); one only a control can attribute comes here with its control run
    (``_serving_evidence``). What the iteration showed of the node in turn is noted for the next one."""
    if symptom in oc.SERVING and "clean_ever" not in evidence:
        evidence = {**state.node_evidence(), **evidence}
    out = oc.classify(oc.Obs(phase, symptom, **evidence))
    if out == oc.NEEDS_CONTROL:  # a programming error: the site did not gather the node's evidence
        raise RuntimeError(f"{symptom} in {phase} needs a control, and none was run")
    state.iteration_notes["cause"], state.iteration_notes["by"] = out.cause, out.by
    state.node_note(clean=out.clean, fault=out.fault)
    state._step = oc.step(out)  # how far it got: what the unmeasured streak reads when the row is recorded
    return out


def _control_restored(state) -> bool:
    """Whether this iteration's control put the kept tree back: its candidate is out of the tree already, and a
    REVERT has nothing left to undo."""
    return bool((state.iteration_notes.get("control") or {}).get("restored"))


def _control_says(reason: str, state) -> str:
    """The row's reason, with what the control found, or the kept tree's own failure."""
    same = state.iteration_notes.get("base_unstable")
    if same:
        return (
            f"{reason} [the kept tree shows this failure too ({same}), so this change is not what failed: a "
            f"FIX-STABILITY change is the way out]"
        )
    control = state.iteration_notes.get("control")
    if not control:
        return reason
    if control.get("stuck"):  # the stop's own message, for the row and for ABORTED.md
        return control["detail"]
    said = {
        "pass": "the kept tree served on this node when asked again (the control), so the change is what failed",
        "fail": "the kept tree did not serve on this node either (the control), so the node is what failed, not "
        "this change",
        "unavailable": "whether the change or the node failed is not known: no control could be run",
    }
    return f"{reason} [{said[control['result']]}: {control['detail']}]"


def _settle(out, at: _Pass, said: _Said, undo: str | None = None) -> dict:
    """Book an iteration as its outcome says: NOT MEASURED (``_not_measured``), or the change's REVERT, its commit
    reverted when ``undo`` gives the workspace (in the pass's container, with its config). ``said.tell``: what the
    REVERT's result carries beside its decision. ``said.stop``: ABORTED.md's message when the outcome ends the run
    (its reason without one)."""
    state, session_dir_p, iteration = at.state, at.session_dir_p, at.iteration
    change, reason, claim_class, findings = said.change, said.reason, said.claim_class, said.findings
    verdict = oc.booked(out)
    nothing = out.verdict == oc.NO_CANDIDATE  # the row's word; the counters take it as ``verdict``
    reason = _control_says(reason, state)
    # The row, made once for either booking: a REVERT's also says its metric.
    recorded = Recorded(
        iteration=iteration,
        change=change,
        tier=state.tier,
        reason=reason,
        claim_class=claim_class,
        findings=findings,
        no_candidate=nothing,
    )
    if verdict == oc.NOT_MEASURED:
        return _not_measured(
            state, session_dir_p, recorded, hold=out.streak == oc.HOLD, stop=(said.stop or reason) if out.stop else None
        )
    if verdict != oc.REVERT:
        raise RuntimeError(f"an iteration that ended before the gate cannot be booked {verdict} ({out.cause})")
    restored = _control_restored(state)  # read before the row takes the notes
    state.record_revert(replace(recorded, metric=0.0))
    state.save(session_dir_p / _SESSION_FILE)
    if undo is not None and not restored:
        _safe_revert(at.container, undo, at.config)
    return {"iteration": iteration, "decision": _REVERT, "metric": 0.0, "change": change, **(said.tell or {})}


def _not_measured(state, session_dir_p: Path, said: Recorded, hold: bool = False, stop: str | None = None) -> dict:
    """Book the iteration NOT MEASURED: counters unchanged (the driver restores the kept tree), ABORTED.md after too
    many in a row. ``said``: the row, as ``state.record_invalid`` takes it; where it names no claim class the result
    says "B", as the row does. ``hold``: what ended it says nothing about whether the next iteration can be measured
    (a deadline), so the not-measured streak stays where it was. ``said.no_candidate``: it ended before a change was
    committed, and its row says NO_CANDIDATE. ``stop``: no later iteration can be measured either, so ABORTED.md is
    written now, with this message."""
    if said.reason is None:
        # The reason was a required argument before the row was one value, and a call without it was refused
        # before anything was said or booked. It still is.
        raise TypeError("_not_measured() needs the row's reason")
    iteration, change, reason, findings = said.iteration, said.change, said.reason, said.findings
    claim_class = "B" if said.claim_class is None else said.claim_class
    no_candidate = said.no_candidate
    cause, by = state.iteration_notes.get("cause"), state.iteration_notes.get("by")  # the row takes them next
    # One opening for both: the collector counts the lines that start "[arbor] NOT MEASURED".
    print(
        f"[arbor] NOT MEASURED{' (no candidate)' if no_candidate else ''} — {reason}. Counters unchanged; the kept "
        f"tree is restored.",
        file=sys.stderr,
        flush=True,
    )
    streak, step = state.invalid_streak, state.invalid_streak_step
    state.record_invalid(said)
    if hold:
        state.invalid_streak, state.invalid_streak_step = streak, step
    state.save(session_dir_p / _SESSION_FILE)
    node = state.node.get("container")
    if stop:
        print(f"[arbor] ABORT: {stop}", file=sys.stderr, flush=True)
        _write_aborted(session_dir_p, stop, cause, by, node)
    elif state.harness_broken():
        msg = _streak_stop(state, by, reason)
        print(f"[arbor] ABORT: {msg}", file=sys.stderr, flush=True)
        _write_aborted(session_dir_p, msg, cause, by, node)
    return {
        "iteration": iteration,
        "decision": _INVALID,
        "metric": None,
        "change": change,
        "claim_class": claim_class,
        "findings": findings or [],
        "reason": reason,
    }


def _open_leads(campaign, finding_ids: list[str], note: dict) -> list[str]:
    """After a REVERT on a reading close under the bar: each DEAD_END the agent recorded this iteration is filed again
    as an open question, so the next prompt does not show the idea as closed on one sample. The ids filed again."""
    from dataclasses import replace

    from arbor.knowledge import ledger as _ledger

    if not finding_ids or not campaign.session_root:
        return []
    lpath = _ledger.ledger_path(campaign.session_root)
    now = {f.id: f for f in _ledger.current(_ledger.load(lpath))}
    done = []
    bar = note.get("bar_pct")
    against = (f"a {bar:g}% bar and " if bar is not None else "") + f"a {note['band_pct']:g}% noise band"
    for fid in finding_ids:
        f = now.get(fid)
        if f is None or f.type != _DEAD_END:
            continue
        _ledger.append(
            lpath,
            replace(
                f,
                type="UNKNOWN",
                status="open",
                ts=time.time(),
                claim=(
                    f"Tried once: {note['delta_pct']:+.2f}% against {against}. One sample this close under the bar "
                    f"settles nothing, and a second decides at the revisit. As recorded: {f.claim}"
                ),
            ),
        )
        done.append(fid)
    if done:
        print(
            f"[arbor] Ledger: {', '.join(done)} filed as open, not a dead end: one sample close under the bar",
            file=sys.stderr,
            flush=True,
        )
    return done


def _persist_findings(campaign, agent_output: str, iteration: int, scope: dict | None = None) -> list[str]:
    """Write the agent's LEDGER records and return their ids.

    Stamps each record with the iteration and, when it declares ``config_keys``,
    a fingerprint of the config it was measured under — that is what lets a
    later iteration notice the fact has gone stale. A DEAD_END or FACT also
    gets the iteration's image and operating point (arbor/measure/scope.py),
    unless the agent gave its own.
    """
    from arbor.knowledge import ledger as _ledger

    findings = _ledger.parse_agent_blocks(agent_output)
    if not findings or not campaign.session_root:
        return []
    lpath = _ledger.ledger_path(campaign.session_root)
    ids: list[str] = []
    for f in findings:
        f.iteration = iteration
        if f.config_keys and not f.config_fingerprint:
            f.config_fingerprint = _ledger.fingerprint(campaign.config, f.config_keys)
        if scope and f.scope is None and f.type in (_DEAD_END, "FACT"):
            f.scope = scope
        _ledger.append(lpath, f)
        ids.append(f.id)
    print(f"[arbor] Ledger: +{len(ids)} record(s) — {', '.join(ids)}", file=sys.stderr, flush=True)
    return ids


def _synthesize_dead_end(
    campaign, rejected: _Rejected, scope: dict | None = None, bundle: dict | None = None
) -> list[str]:
    """Write the DEAD_END a rejected iteration owes but did not record (``rejected``: the iteration, its change,
    the reason it was reverted, the gate's result and the class it claimed).

    A REVERT that emits no `LEDGER:` line teaches the campaign nothing: the
    change is undone, the history row scrolls out of the window after ten more
    iterations, and the next agent is free to try the same thing. Only a ledger
    entry lets a later reader find that reverted iterations were NULL (a bar
    set at the maximum of its own cohort is unreachable by most identical runs),
    and nothing else in the harness requires one.

    This record is deliberately worse than one the agent writes. It knows the
    number and the gate's reason; it does not know what the agent now believes
    about why. `revisit_if` says so, so a later iteration reads it as a lead to
    re-open rather than a settled question -- which matters precisely because a
    reverted iteration may have been refused by the instrument rather than by
    its own merits.

    A reverted bundle (arbor/measure/bundles.py) is one dead end, named for the
    bundle: its members were tried together, and none of them alone.
    """
    from arbor.knowledge import ledger as _ledger

    iteration, change, reason = rejected.iteration, rejected.change, rejected.reason
    gate, claim_class = rejected.gate, rejected.claim_class
    if not campaign.session_root:
        return []
    if bundle:
        change = f"bundle {bundle['id']} ({', '.join(bundle.get('members', []))}): {change}"

    def _pct(v) -> str:
        return "not measured" if v is None else f"{v:+.2f}%"

    # A REVERT reached WITHOUT a measurement — a correctness failure, or a
    # critic override on an iteration the gate never scored — leaves delta_pct
    # at its 0.0 default. Printing "+0.00%" there would read as a measured
    # null, which is the single most misleading thing this record could say: a
    # later iteration would take it as evidence the change is inert.
    if not gate.correctness_passed:
        what = "accuracy" if reason.startswith("accuracy") else "correctness"
        axes = f"no measurement — {what} failed before the metric was scored"
    else:
        axes = f"{campaign.pack.objective.get('metric', 'primary')} {_pct(gate.delta_pct)}"
        sec_key = campaign.pack.objective.get("measurement", {}).get("secondary_metric")
        if sec_key:
            axes += f", {sec_key} {_pct(gate.secondary_delta_pct)}"

    f = _ledger.Finding(
        id=f"iter-{iteration}-reverted",
        type=_DEAD_END,
        claim=f"[{claim_class}] {change or '(no DONE line)'} — REVERTED: {reason}",
        evidence=f"iter_{iteration}/ ({axes})",
        revisit_if=(
            "the agent recorded no reason, so this says only that the change "
            "did not survive the gate on this run -- re-open if the "
            "measurement frame is later shown to have moved, or if the "
            "mechanism is re-derived from a different direction"
        ),
        iteration=iteration,
        scope=scope,
    )
    _ledger.append(_ledger.ledger_path(campaign.session_root), f)
    print(
        f"[arbor] Ledger: synthesized DEAD_END {f.id} — a REVERT with no agent record ({axes})",
        file=sys.stderr,
        flush=True,
    )
    return [f.id]


def _safe_revert(container: str, workspace: str, config: dict | None = None) -> None:
    """Revert the iteration: the workspace's commit, and the same iteration's commits in the other editable trees
    (arbor/execute/trees.py), found by the commit's subject."""
    from arbor.execute import trees as _trees
    from arbor.execute.workspace import git, revert as _revert

    try:
        subject = git(container, workspace, "log", "-1", "--format=%s")
    except RuntimeError:
        subject = ""
    try:
        git(container, workspace, _CHECKOUT, "--", ".")
        git(container, workspace, _CLEAN, _CLEAN_UNTRACKED)
    except RuntimeError:  # the revert below says what is wrong with the tree
        pass
    try:
        _revert(container, workspace)
    except RuntimeError as e:
        print(f"[arbor] revert failed: {e}", file=sys.stderr, flush=True)
    others = _trees.paths(config or {})
    if others and subject.startswith("iter-"):
        reverted = _trees.revert(container, others, subject)
        if reverted:
            print(f"[arbor] reverted in {', '.join(reverted)} too", file=sys.stderr, flush=True)
