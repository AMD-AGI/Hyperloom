# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the judge: its stages in order, and what follows its ruling: the checks at a KEEP, the records, the booking.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import replace
from arbor import component
from arbor import outcome as oc
from arbor.measure.intents import resolve
from arbor.state import Recorded

from arbor.policy.claude_loop.values import (
    _AT_JUDGE,
    _DEFAULT_METRIC,
    _DOCUMENT,
    _KEEP,
    _PROBE,
    _REVERT,
    _SESSION_FILE,
    _SHORT_PROMPTS,
)
from arbor.policy.claude_loop.shapes import (
    _Gathered,
    _Judged,
    _Measured,
    _Proposed,
    _Rejected,
    _Ruling,
    _Said,
    _Turn,
    _Work,
)
from arbor.policy.claude_loop.booking import (
    _open_leads,
    _outcome,
    _safe_revert,
    _settle,
    _synthesize_dead_end,
)
from arbor.policy.claude_loop.restarts import _check_switches, _relaunch_own_server
from arbor.policy.claude_loop.evidence import _request_ref
from arbor.policy.claude_loop.ruling import _judge_critic, _judge_evidence, _judge_ruling

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


def _judge_switches(case: _Judged, seen: _Gathered, ruling: _Ruling) -> _Ruling | dict:
    """The judge's fourth stage, S4: the switches a KEEP lands (arbor/measure/switches.py; ``_check_switches``).
    The ruling, as it was or a REVERT that says what the check refused. The settled result (``_settle``) where the
    tree could not be served with its switches on for a reason that is not the change's."""
    campaign, at = case.turn.campaign, case.turn.at
    state = at.state
    change, claim_class, work = case.proposed.change, case.proposed.claim_class, case.work
    # Off by default, served on with the accuracy check, no JIT while serving, a
    # dispatch line from every rank. Before the short-prompt check, whose second
    # launch serves the tree as kept again. A document workload serves nothing.
    if (
        ruling.decision == _KEEP
        and seen.served
        and (getattr(campaign.pack, "workload", None) or {}).get("kind") != _DOCUMENT
    ):
        refusal, unmeasured = _check_switches(at, work, seen.git_diff, seen.pair)
        if unmeasured:
            # Not the change's: nothing is booked for or against it, and it is measured again.
            return _settle(
                _outcome(state, _AT_JUDGE, unmeasured[0]),
                at,
                _Said(
                    change,
                    unmeasured[1] if unmeasured[0] == oc.SERVER_STUCK else f"S4: {unmeasured[1]}",
                    claim_class,
                    ruling.finding_ids,
                ),
            )
        if refusal and oc.booked(_outcome(state, _AT_JUDGE, oc.RULE)) == oc.REVERT:
            return replace(ruling, decision=_REVERT, reason=f"S4: {refusal}")
    return ruling


def _judge_short_prompts(case: _Judged, ruling: _Ruling) -> _Ruling:
    """The judge's fifth stage, in component mode: the short-prompt check at a KEEP
    (arbor/measure/short_prompts.py), with the second launch's server log kept. The ruling, as it was or a REVERT
    that names the defect."""
    campaign, at = case.turn.campaign, case.turn.at
    state, session_dir_p = at.state, at.session_dir_p
    iter_dir = case.work.iter_dir
    # A second process of the same tree, probed and compared with the first: a
    # disagreement above the session's floor is a defect GSM8K can miss
    # under a host (arbor/measure/short_prompts.py). One that cannot finish refuses
    # nothing: under a host that gates, the host re-gates every KEEP; where the campaign owns
    # its KEEPs it is noted. The config's `keep_checks` turns it off (component.keep_checks).
    if ruling.decision == _KEEP and component.keep_checks(campaign.config)["short_prompts"]:
        from arbor.measure import short_prompts as _sp

        try:
            sp = _sp.check_keep(
                campaign.config,
                session_dir_p,
                iter_dir,
                relaunch=lambda: _relaunch_own_server(campaign.config),
                probe_seconds=lambda: component.phase_seconds(campaign.config, _SHORT_PROMPTS),
            )
        except Exception as e:  # a check that fails is recorded as not run
            _logger.debug("the short-prompts check failed", exc_info=True)
            sp = {"verdict": "not_run", "reason": f"the check failed: {e}"}
        # The second process's server log, before the next launch overwrites it.
        log = component.server_paths(component.session_root(campaign.config))[1]
        if (iter_dir / "short_prompts_2.json").is_file() and log.is_file():
            try:
                import shutil

                shutil.copyfile(log, iter_dir / "server_2.log")
            except OSError as e:
                print(f"[arbor] WARNING: second launch's server log not kept: {e}", file=sys.stderr, flush=True)
        state.iteration_notes["short_prompts"] = _sp.brief(sp)
        print(f"[arbor] Short prompts at KEEP: {sp['verdict']} — {sp.get('reason', '')}", file=sys.stderr, flush=True)
        if sp["verdict"] == "defect" and oc.booked(_outcome(state, _AT_JUDGE, oc.RULE)) == oc.REVERT:
            return replace(ruling, decision=_REVERT, reason=f"short prompts: {sp['reason']}")
    return ruling


def _judge_revert_record(case: _Judged, seen: _Gathered, ruling: _Ruling) -> _Ruling:
    """The judge's sixth stage: the record a REVERT owes. On a reading close under the bar the agent's dead ends
    are filed as open; else, where the turn recorded nothing, a dead end is written for it. The ruling, with the
    ledger records that stand for the iteration."""
    campaign, iteration = case.turn.campaign, case.turn.at.iteration
    change, claim_class = case.proposed.change, case.proposed.claim_class
    decision, reason, gate, finding_ids = ruling.decision, ruling.reason, ruling.gate, ruling.finding_ids
    # Placed after the critic so it captures the FINAL reason, including a
    # critic override. Bookkeeping, so a failure here must never change the
    # verdict -- that mistake has been made more than once in this function.
    if decision == _REVERT and gate.inconclusive:
        # Nothing closes on one sample close under the bar: no dead end of the harness's, and the agent's is open.
        try:
            _open_leads(campaign, finding_ids, gate.inconclusive)
        except Exception as e:  # bookkeeping after a verdict: the verdict stands
            _logger.debug("the ledger's dead ends were not filed as open", exc_info=True)
            print(f"[arbor] the ledger's dead ends were not filed as open: {e}", file=sys.stderr, flush=True)
    elif decision == _REVERT and not finding_ids:
        try:
            finding_ids = _synthesize_dead_end(
                campaign,
                _Rejected(iteration, change, reason, gate, claim_class),
                seen.scope,
                bundle=seen.claimed_bundle,
            )
        except Exception as e:  # bookkeeping after a verdict: the verdict stands
            _logger.debug("no dead end was written for a REVERT", exc_info=True)
            print(f"[arbor] DEAD_END synthesis failed: {e}", file=sys.stderr, flush=True)
    return replace(ruling, finding_ids=finding_ids)


def _judge_archive(case: _Judged, ruling: _Ruling) -> _Ruling:
    """Archive what a KEEP or a PROBE holds: the iteration's diff, and the agent's scratch beside the landed patch.
    Bookkeeping: a failure is said and the verdict stands. The ruling, its reason saying so where the diff was not
    archived."""
    # save_patch is used further down to archive a KEEP/PROBE's diff. Import it
    # here: the `except` around that call reinterprets ANY failure as "downgrade
    # to REVERT", so a NameError there would record REVERT even when the gate
    # returned PROBE and the critic upheld it. An undefined name inside a try
    # whose handler turns a crash into a verdict is the hazard.
    from arbor.execute.workspace import save_patch, save_scratch_patch

    campaign, container, session_dir_p = case.turn.campaign, case.turn.at.container, case.turn.at.session_dir_p
    workspace, iter_dir = case.work.workspace, case.work.iter_dir
    decision, reason = ruling.decision, ruling.reason
    # Archiving the diff is BOOKKEEPING, not judgement. It must never
    # overturn a verdict the gate reached and the critic upheld: an
    # infrastructure failure here (an undefined name, or a container
    # recreated mid-iteration that took its repository with it) is not a
    # scientific conclusion. Record the failure, keep the verdict.
    try:
        save_patch(container, workspace, str(iter_dir / "patch.diff"))
    except Exception as e:  # bookkeeping after a verdict: the verdict stands, and its reason says what failed
        _logger.debug("the iteration's patch was not archived", exc_info=True)
        print(f"[arbor] WARNING: save_patch failed: {e}", file=sys.stderr)
        print(f"[arbor] keeping {decision} — patch archival does not affect the verdict", file=sys.stderr)
        reason = f"{reason} [patch not archived: {e}]"
    # The agent's scratch (arbor/eval/ probes and evaluators) beside landed.patch,
    # which no longer carries it: both verdicts keep the commit that holds it.
    try:
        save_scratch_patch(container, workspace, str(session_dir_p / "scratch.patch"), campaign.config)
    except Exception as e:  # bookkeeping after a verdict: the verdict stands
        _logger.debug("scratch.patch was not written", exc_info=True)
        print(f"[arbor] WARNING: scratch.patch not written: {e}", file=sys.stderr)
    return replace(ruling, reason=reason)


def _judge_land(case: _Judged) -> None:
    """Mirror what a KEEP landed to shared storage: the cumulative landed patch, the other editable packages, and
    the record of what the served tree links to outside itself. Bookkeeping: a failure is said and the verdict
    stands."""
    from arbor.execute.workspace import save_landed_patch

    campaign, container, session_dir_p = case.turn.campaign, case.turn.at.container, case.turn.at.session_dir_p
    workspace = case.work.workspace
    # Mirror the CUMULATIVE landed tree to shared storage. The repo is
    # node-local and dies with the container; without this, every KEEP dies
    # with it. Same rule as above — bookkeeping never overturns a verdict.
    try:
        save_landed_patch(container, workspace, str(session_dir_p / "landed.patch"), campaign.config)
    except Exception as e:  # bookkeeping after a verdict: the verdict stands
        _logger.debug("landed.patch was not written", exc_info=True)
        print(
            f"[arbor] WARNING: landed.patch not written: {e} — the landed "
            f"tree is NOT recoverable if this container dies",
            file=sys.stderr,
        )
    # The other editable packages (AITER) beside it: landed.patch is the workspace
    # only, and a KEEP's AITER edit the agent never wrote into landed_aiter.py would die
    # with its container (arbor/execute/packages.py). Bookkeeping too.
    try:
        from arbor.execute import packages as _packages

        kept = _packages.capture(container, campaign.config, session_dir_p)
        if kept:
            print(
                "[arbor] landed packages: " + ", ".join(f"{n} {len(v['files'])} file(s)" for n, v in kept.items()),
                flush=True,
            )
    except Exception as e:  # bookkeeping after a verdict: the verdict stands
        _logger.debug("the landed packages were not captured", exc_info=True)
        print(
            f"[arbor] WARNING: landed packages not captured: {e} — an edit outside "
            f"the workspace is NOT recoverable if this container dies",
            file=sys.stderr,
        )
    # What the served tree links to outside itself (AITER's JIT modules, for one) and how it
    # is rebuilt: recorded, never stored (arbor/execute/outside.py). Bookkeeping too.
    try:
        from arbor.execute import outside as _outside

        doc = _outside.record(container, workspace, campaign.config, session_dir_p / _outside.RECORD)
        if doc["counts"]["links"]:
            print(f"[arbor] outside the tree: {doc['counts']}", flush=True)
    except Exception as e:  # bookkeeping after a verdict: the verdict stands
        _logger.debug("what the tree links to outside itself was not recorded", exc_info=True)
        print(f"[arbor] WARNING: outside.json not written: {e}", file=sys.stderr)


def _judge_book_keep(case: _Judged, seen: _Gathered, ruling: _Ruling, metric_value) -> None:
    """Book a KEEP: its snapshot where a host imports every KEEP, the kept tree's readings for the next candidate,
    and the row."""
    from arbor.measure import guards as _guards

    campaign, at = case.turn.campaign, case.turn.at
    state, container, session_dir_p, iteration = at.state, at.container, at.session_dir_p, at.iteration
    change, claim_class = case.proposed.change, case.proposed.claim_class
    workspace, iter_dir, bench_output = case.work.workspace, case.work.iter_dir, case.measured.bench_output
    gate, finding_ids, measurement_block = ruling.gate, ruling.finding_ids, seen.measurement_block
    if component.host_gates(campaign.config):
        # A host that imports every KEEP: the KEEP's snapshot (docs/component-mode.md §4), written
        # BEFORE record_keep, so it is whole before the KEEP count the host polls in
        # session.json moves. Bookkeeping, like landed.patch: a failure is logged
        # and the verdict stands; the next snapshot's `previous` shows the gap.
        try:
            component.snapshot_keep(
                campaign.config,
                session_dir_p,
                component.Keep(
                    number=component.keep_count(state.lessons) + 1,
                    iteration=iteration,
                    metric=metric_value,
                    change=change,
                    intent=resolve(claim_class).name,
                ),
                container=container,
                workspace=workspace,
            )
        except Exception as e:  # bookkeeping after a verdict: the verdict stands
            _logger.debug("the KEEP's snapshot was not written", exc_info=True)
            print(
                f"[arbor] WARNING: KEEP snapshot not written: {e} — the host reads this KEEP from the live workspace",
                file=sys.stderr,
                flush=True,
            )
    # Did this KEEP actually move the metric, or did it ship on evidence? The gate distinguishes these; only a real
    # advance resets the escalation counter.
    # The gate already decided whether this cleared the BOOKING bar; do not re-derive it here against a different
    # threshold. `booked` is what resets the escalation counter — a change kept for clearing the noise band, or kept
    # as a frontier trade, is retained but is not a claimed advance.
    # The kept tree's readings of a host's guards (arbor/measure/guards.py), for the next candidate.
    state.guard_ref = {**state.guard_ref, **_guards.reading(measurement_block, bench_output)}
    state.request_ref = _request_ref(iter_dir, bench_output, measurement_block, len(state.lessons))
    state.record_keep(
        Recorded(
            iteration=iteration,
            metric=metric_value,
            change=change,
            tier=state.tier,
            claim_class=claim_class,
            findings=finding_ids,
            advanced_metric=gate.booked,
            secondary=gate.secondary_value,
            frontier=gate.frontier,
        )
    )


def _judge_book_probe(case: _Judged, seen: _Gathered, ruling: _Ruling, metric_value) -> None:
    """Book a PROBE: the tree's readings for the next candidate where its bench ended well, and the row."""
    from arbor.measure import guards as _guards

    state, iteration, change = case.turn.at.state, case.turn.at.iteration, case.proposed.change
    iter_dir, bench_output = case.work.iter_dir, case.measured.bench_output
    reason, finding_ids, measurement_block = ruling.reason, ruling.finding_ids, seen.measurement_block
    # The tree is NOT reverted. A probe's deliverable — a new evaluator, an
    # instrument, a ledger entry — is exactly what we want to keep.
    if bench_output.get("status") == "ok":
        state.guard_ref = {**state.guard_ref, **_guards.reading(measurement_block, bench_output)}
        state.request_ref = _request_ref(iter_dir, bench_output, measurement_block, len(state.lessons))
    state.record_probe(
        Recorded(
            iteration=iteration,
            change=change,
            tier=state.tier,
            findings=finding_ids,
            reason=reason,
            metric=metric_value,
        )
    )


def _judge_book_revert(case: _Judged, ruling: _Ruling, metric_value) -> None:
    """Book a REVERT: the change noted for its second sample where its one reading settled nothing, the row, the
    session saved, and the tree reverted where the gate's result says so and no control put the kept tree back."""
    campaign, at = case.turn.campaign, case.turn.at
    state, container, session_dir_p, iteration = at.state, at.container, at.session_dir_p, at.iteration
    change, claim_class, workspace = case.proposed.change, case.proposed.claim_class, case.work.workspace
    reason, gate, finding_ids, restored = ruling.reason, ruling.gate, ruling.finding_ids, ruling.restored
    if gate.inconclusive:
        # Its second sample comes from the revisit queue, after the NOT MEASURED changes: noted now, while its
        # commit is still the tree's head.
        from arbor.execute import kept as _kept

        try:
            _kept.note_invalid(
                container,
                campaign.config,
                session_dir_p,
                _kept.Invalid(
                    iteration,
                    {"change": change, "claim_class": claim_class, "reason": reason},
                    extra={"inconclusive": {**gate.inconclusive, "metric": metric_value}},
                ),
            )
        except Exception as e:  # bookkeeping: the verdict stands
            _logger.debug("the change was not noted for its second sample", exc_info=True)
            print(f"[arbor] WARNING: the change was not noted for its second sample: {e}", file=sys.stderr, flush=True)
    state.record_revert(
        Recorded(
            iteration=iteration,
            metric=metric_value,
            change=change,
            tier=state.tier,
            reason=reason,
            claim_class=claim_class,
            findings=finding_ids,
            # Only the GATE's own reading counts toward the suspect streak. A
            # critic override is a judgement about the diff, not a measurement
            # of the second axis, so it must not accumulate evidence against
            # the incumbent.
            secondary_decided=(gate.secondary_decided and gate.verdict == _REVERT),
        )
    )
    state.save(session_dir_p / _SESSION_FILE)
    if gate.revert_tree and not restored:  # a control put the kept tree back already
        _safe_revert(container, workspace, campaign.config)


def _judge_apply(case: _Judged, seen: _Gathered, ruling: _Ruling, metric_value) -> _Ruling:
    """The judge's seventh stage: the verdict applied. A KEEP's and a PROBE's diff archived, a KEEP's tree mirrored
    to shared storage, the verdict booked on its row (a REVERT's tree reverted), and the session saved. The ruling,
    its reason saying so where the diff was not archived."""
    state, session_dir_p = case.turn.at.state, case.turn.at.session_dir_p
    if ruling.decision in (_KEEP, _PROBE):
        ruling = _judge_archive(case, ruling)

    if ruling.decision == _KEEP:
        _judge_land(case)

    if ruling.decision == _KEEP:
        _judge_book_keep(case, seen, ruling, metric_value)
    elif ruling.decision == _PROBE:
        _judge_book_probe(case, seen, ruling, metric_value)
    else:
        _judge_book_revert(case, ruling, metric_value)

    state.save(session_dir_p / _SESSION_FILE)
    return ruling


def _judge_retractions(case: _Judged, finding_ids: list) -> list[dict]:
    """The judge's last stage, retractions: a KEEP this iteration's ledger shows invalid, taken back
    (arbor/records/retraction.py). What was retracted; where the step failed, what it still owes is written down."""
    campaign, at = case.turn.campaign, case.turn.at
    state, container, session_dir_p, iteration = at.state, at.container, at.session_dir_p, at.iteration
    workspace = case.work.workspace
    # After the verdict, on the tree it left (arbor/records/retraction.py). A retraction that
    # cannot be made ends the run; one that fails some other way must not pass as
    # made either, so it ends the run the same way.
    retracted: list[dict] = []
    if finding_ids and campaign.session_root:
        from arbor.knowledge import ledger as _ledger
        from arbor.records import retraction

        mine: list = []
        try:
            ids = set(finding_ids)
            mine = [
                f
                for f in _ledger.load(_ledger.ledger_path(campaign.session_root))
                if f.iteration == iteration and f.id in ids
            ]
            retracted = retraction.after_iteration(
                retraction.Run(state, campaign, container=container, workspace=workspace, session_dir=session_dir_p),
                findings=mine,
                iteration=iteration,
                save=lambda: state.save(session_dir_p / _SESSION_FILE),
            )
        except Exception as e:  # the verdict stands; what the retraction still owes is said below
            _logger.debug("the retraction step failed", exc_info=True)
            print(f"[arbor] WARNING: the retraction step failed: {e}", file=sys.stderr, flush=True)
            wanted = retraction.wanted(mine, state.lessons)
            if wanted:
                f, n = wanted[0]
                retraction.write_conflict(
                    session_dir_p,
                    {"iteration": n, "keep": retraction.keep_number(state.lessons, n), "finding": f.id},
                    f"the retraction failed: {e}",
                )
    return retracted


def _finalize_iteration(*, turn: _Turn, proposed: _Proposed, work: _Work, measured: _Measured) -> dict:
    """Integrity, gate, critic, record. Shared by the full and read-only paths.

    ``turn`` is the proposing turn's context, of which the campaign, the iteration at hand and the Arbor checkout
    are read; ``proposed``, the change and the class claimed for it; ``work``, where the iteration worked and what
    its turn said; ``measured``, what its measurement left.

    ``measured.served_healthy``: the harness saw this iteration's server answer its health check (the full path), so
    a server that answers nothing after a failure hung or died under the change (``_server_lost``).

    Order matters: the GATE decides first, mechanically, using the claim class.
    The critic runs second and may only downgrade. Previously the critic was the
    only decision-maker while its own prompt claimed a mechanical gate had
    already run — so no component applied the threshold at all.

    ``measured.arm`` is the live server's comparison with the arm's claim
    (arbor/measure/armcheck.py); None where no server ran or the pack turned
    the check off. ``measured.scope`` is the iteration's image and operating point
    (arbor/measure/scope.py), stamped on the dead ends it records.
    """
    campaign, iteration = turn.campaign, turn.at.iteration
    change, claim_class = proposed.change, proposed.claim_class
    bench_output = measured.bench_output

    case = _Judged(turn, proposed, work, measured)
    seen = _judge_evidence(case)
    if isinstance(seen, dict):
        return seen
    ruling = _judge_ruling(case, seen)
    if isinstance(ruling, dict):
        return ruling
    ruling = _judge_critic(case, seen, ruling)
    if isinstance(ruling, dict):
        return ruling
    ruling = _judge_switches(case, seen, ruling)
    if isinstance(ruling, dict):
        return ruling
    ruling = _judge_short_prompts(case, ruling)
    ruling = _judge_revert_record(case, seen, ruling)

    # ── Apply ───────────────────────────────────────────────────────────────
    metric_key = campaign.pack.objective.get("metric", _DEFAULT_METRIC)
    metric_value = bench_output.get(metric_key, 0.0)
    if not isinstance(metric_value, (int, float)):
        metric_value = 0.0
    ruling = _judge_apply(case, seen, ruling, metric_value)
    retracted = _judge_retractions(case, ruling.finding_ids)

    result = {
        "iteration": iteration,
        "decision": ruling.decision,
        "metric": metric_value,
        "change": change,
        "claim_class": claim_class,
        "findings": ruling.finding_ids,
        "critic_reason": ruling.reason,
        "retracted": retracted,
    }
    print(json.dumps(result), flush=True)
    return result
