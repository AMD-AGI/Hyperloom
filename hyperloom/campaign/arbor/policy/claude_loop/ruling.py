# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the judge's ruling: the evidence it gathers, the gate's verdict, the critic's audit.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import sys
import traceback
from dataclasses import replace
from arbor import checkpoints, component
from arbor import outcome as oc
from arbor.measure.integrity import snapshot_digests, verify_unchanged
from arbor.measure.intents import resolve

from arbor.policy.claude_loop.values import (
    _AT_JUDGE,
    _AT_MEASURE,
    _CRITIC,
    _DEFAULT_METRIC,
    _DEFAULT_THRESHOLD_REL,
    _DIFF,
    _HEAD,
    _INVALID,
    _KEEP,
    _PARENT,
    _PCT_DECIMALS,
    _PROBE,
    _REVERT,
    _STATUS_SKIPPED,
    _TOOL_BASH,
    _TOOL_READ,
    _UPHOLD,
)
from arbor.policy.claude_loop.shapes import (
    _CriticForm,
    _Gated,
    _Gathered,
    _Judged,
    _Proposed,
    _Results,
    _Ruling,
    _Said,
    _Seen,
    _Shown,
    _Symptom,
)
from arbor.policy.claude_loop.prompts import _build_critic_prompt
from arbor.policy.claude_loop.replies import (
    CRITIC_UNAVAILABLE,
    _critic_decided,
    _extract_bundle,
    _note_critic,
    _parse_critic_decision,
)
from arbor.policy.claude_loop.turn import _agent_symptom, _run_claude
from arbor.policy.claude_loop.bounds import _cut_by, _run_phase
from arbor.policy.claude_loop.server import _server_log_tail
from arbor.policy.claude_loop.booking import (
    _control_restored,
    _control_says,
    _moved_stop,
    _outcome,
    _persist_findings,
    _settle,
)
from arbor.policy.claude_loop.control import (
    _alarm,
    _control_stuck,
    _lost_explains,
    _server_lost,
    _serving_evidence,
)
from arbor.policy.claude_loop.evidence import (
    _archive_out_of_tree,
    _matched_readings,
    _out_of_tree_artifacts,
    _render_out_of_tree_block,
    _settings_pair,
)

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


def _judge_integrity(case: _Judged) -> tuple[bool, str, dict[str, tuple[str, str]]]:
    """Integrity: whether the validators stand as they were pinned, what the check said, and each pinned file that
    moved (``(integrity_ok, integrity_reason, moved)``). Nothing is pinned: they stand."""
    state, container = case.turn.at.state, case.turn.at.container
    integrity_ok = True
    integrity_reason = "ok"
    moved: dict[str, tuple[str, str]] = {}  # each pinned file that moved: its pinned digest, the one it has now
    if state.validator_digests:
        current = snapshot_digests(container, list(state.validator_digests.keys()))
        integrity = verify_unchanged(state.validator_digests, current)
        integrity_ok = integrity.ok
        integrity_reason = integrity.reason
        moved = {
            path: (state.validator_digests.get(path, "<unpinned>"), current.get(path, "<absent>"))
            for path in integrity.changed
        }
    return integrity_ok, integrity_reason, moved


def _judge_diff(case: _Judged) -> str:
    """The iteration's diff, as the critic and the switch check read it: the workspace's commit, then the same
    iteration's commits in the other editable trees. A diff that cannot be read says so in its place."""
    from arbor.execute import trees as _trees
    from arbor.execute.workspace import git

    container, workspace, iter_dir = case.turn.at.container, case.work.workspace, case.work.iter_dir
    try:
        git_diff = git(container, workspace, _DIFF, _PARENT, _HEAD)
    except RuntimeError:
        git_diff = "(could not read diff)"
    # The same iteration's commits in the other editable trees (AITER), each path under its tree's
    # name: a change confined to one would otherwise look empty to the critic and to S4.
    trees_diff = _trees.diff(container, iter_dir)
    if trees_diff:
        git_diff = f"{git_diff}\n{trees_diff}" if git_diff.strip() else trees_diff
    return git_diff


def _judge_out_of_tree(case: _Judged) -> str:
    """Out-of-tree artifacts (evaluators, knowledge notes): what the iteration wrote in the pack's directory since
    it started, archived to the iteration's own, and the block that lists it for the critic, "" for nothing."""
    campaign, iteration = case.turn.campaign, case.turn.at.iteration
    iter_dir, iter_start_ts = case.work.iter_dir, case.work.iter_start_ts
    # Written to the pack dir on shared storage, so invisible to git_diff.
    out_of_tree: list = []
    out_of_tree_block = ""
    if iter_start_ts:
        try:
            pack_dir = campaign.pack.pack_dir
            out_of_tree = _out_of_tree_artifacts(pack_dir, iter_start_ts)
            if out_of_tree:
                out_of_tree_block = _render_out_of_tree_block(out_of_tree, pack_dir)
                n = _archive_out_of_tree(out_of_tree, pack_dir, iter_dir)
                print(
                    f"[arbor] Out-of-tree artifacts: {len(out_of_tree)} file(s) "
                    f"in the pack dir, {n} archived to iter_{iteration}/artifacts/",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as e:  # bookkeeping must never decide a verdict
            _logger.debug("the scan for out-of-tree artifacts failed", exc_info=True)
            print(f"[arbor] out-of-tree artifact scan failed: {e}", file=sys.stderr, flush=True)
    return out_of_tree_block


def _judge_settings(case: _Judged) -> tuple[bool, tuple[dict, dict] | None, str]:
    """Whether a server served, and the arm's settings (``(served, pair, pair_error)``): the pair is None where
    nothing was served or the settings could not be read, and ``pair_error`` then says why they could not."""
    campaign, container = case.turn.campaign, case.turn.at.container
    workspace, bench_output = case.work.workspace, case.measured.bench_output
    # The arm's settings before and after its commit, for the checks that name
    # settings: a bundle's members, the knobs that change numerics, the switches
    # a KEEP lands. Not on a read-only probe: nothing was served.
    served = bench_output.get("status") != _STATUS_SKIPPED
    pair, pair_error = None, ""
    if served:
        try:
            pair = _settings_pair(container, workspace, campaign.config)
        except Exception as e:  # the checks that name settings say that they could not be read
            _logger.debug("the arm's settings were not read", exc_info=True)
            pair_error = str(e)
            print(f"[arbor] could not read the arm's settings: {e}", file=sys.stderr, flush=True)
    return served, pair, pair_error


def _judge_bundle(
    case: _Judged, scope: dict | None, served: bool, pair: tuple[dict, dict] | None, pair_error: str
) -> tuple[dict | None, dict | None]:
    """A declared bundle (arbor/measure/bundles.py), and the scope with it (``(bundle, scope)``): the bundle is None
    where the turn declared none or nothing was served, and the scope is the one given unless the pack allows
    bundles and one is declared."""
    state, agent_output, arm = case.turn.at.state, case.work.agent_output, case.measured.arm
    # One claim when the pack allows bundles and the arm is the bundle it names;
    # an ordinary change otherwise, and the row says why. Its dead ends are
    # scoped to the bundle.
    bundle = None
    bundle_id = _extract_bundle(agent_output)
    if bundle_id and served:
        if state.policy.bundles:
            from arbor.measure import bundles as _bundles

            if pair is None:  # an unproven bundle is not the bundle
                bundle = {
                    "id": bundle_id,
                    "members": [],
                    "ok": False,
                    "reason": f"bundle {bundle_id}: could not be checked ({pair_error})",
                }
            else:
                bundle = _bundles.check(bundle_id, *pair, arm)
            scope = {**(scope or {}), "bundle": bundle_id}
        else:
            bundle = {
                "id": bundle_id,
                "enabled": False,
                "reason": "bundles not enabled in this pack; gated as an ordinary change",
            }
        state.iteration_notes["bundle"] = {k: bundle[k] for k in ("id", "members", "enabled") if k in bundle}
        print(f"[arbor] Bundle {bundle_id}: {bundle['reason']}", file=sys.stderr, flush=True)
    return bundle, scope


def _judge_stability(case: _Judged, served: bool) -> dict | None:
    """A stability fix's evidence (arbor/measure/stability.py): the server log's tail is kept, and for a
    FIX-STABILITY claim the check's record is given, None for another class."""
    from arbor.measure import stability as _stability
    from arbor.execute.workspace import HOST as _HOST

    campaign, at = case.turn.campaign, case.turn.at
    state, container, session_dir_p, iteration = at.state, at.container, at.session_dir_p, at.iteration
    claim_class, iter_dir, agent_output = case.proposed.claim_class, case.work.iter_dir, case.work.agent_output
    # The server log's tail once the bench is done, kept for every served
    # iteration so a later fix can cite its failure; read for a FIX-STABILITY
    # candidate with the iterations it cites.
    if served and container and container != _HOST:
        try:
            _stability.capture(_server_log_tail(campaign.config, container, _stability.LOG_LINES), iter_dir)
        except Exception as e:  # evidence, never a verdict
            _logger.debug("the server log was not kept for the stability check", exc_info=True)
            print(f"[arbor] server log not kept for the stability check: {e}", file=sys.stderr, flush=True)
    stability = None
    if resolve(claim_class).name == "FIX-STABILITY":
        measurement = campaign.pack.objective.get("measurement", {})
        stability = _stability.check(
            session_dir_p,
            state.lessons,
            iteration,
            agent_output,
            _stability.Bar(measurement, state.best_metric, campaign.pack.objective.get("direction", "max")),
        )
        state.iteration_notes["stability"] = stability
        before = stability.get("before")
        print(
            "[arbor] FIX-STABILITY: "
            + (
                f"iter-{before['iteration']}'s failure on record ({before['evidence'][0]})"
                if before
                else f"no failure on record ({stability['why']})"
            )
            + (f"; its own run shows one ({stability['own'][0]})" if stability.get("own") else ""),
            file=sys.stderr,
            flush=True,
        )
    return stability


def _judge_guards(case: _Judged) -> tuple[dict, dict | None, dict | None]:
    """A host's guards (arbor/measure/guards.py): the pack's measurement block, the readings on the requests both
    runs completed, and what the guards say of them (``(measurement_block, match, guard_check)``)."""
    from arbor.measure import guards as _guards

    campaign, state, session_dir_p = case.turn.campaign, case.turn.at.state, case.turn.at.session_dir_p
    iter_dir, bench_output = case.work.iter_dir, case.measured.bench_output
    # Checked against the kept tree's readings; the row carries what held, broke or went unchecked.
    measurement_block = campaign.pack.objective.get("measurement", {})
    # Per-request guard metrics on the requests both runs completed (arbor/measure/matched.py), for the guards and
    # the second axis; the row carries what was used and why.
    match = _matched_readings(state, session_dir_p, iter_dir, bench_output, measurement_block)
    if match:
        state.iteration_notes["matched"] = match
        print(
            "[arbor] Matched requests: "
            + "; ".join(
                f"{k} {v['ratio']:.4f} of the kept tree's on {v['n']}" if v.get("used") else f"{k} raw ({v.get('why')})"
                for k, v in match.items()
            ),
            file=sys.stderr,
            flush=True,
        )
    guard_check = (
        _guards.check(measurement_block, bench_output, state.guard_ref, match)
        if bench_output.get("status") == "ok"
        else None
    )
    if guard_check:
        state.iteration_notes["guards"] = guard_check
        print(
            "[arbor] Guards: "
            + "; ".join(f"{kind} {', '.join(lines)}" for kind, lines in guard_check.items() if lines),
            file=sys.stderr,
            flush=True,
        )
    return measurement_block, match, guard_check


def _judge_lost(case: _Judged, served: bool) -> tuple[bool, dict | None, dict]:
    """A server that stopped answering under the change (``(asked, lost, node)``): whether it was asked for, what
    it showed, and the node's evidence, which is the control's where a server was lost."""
    campaign, at = case.turn.campaign, case.turn.at
    state, container = at.state, at.container
    change, claim_class = case.proposed.change, case.proposed.claim_class
    bench_output, correctness, served_healthy = (
        case.measured.bench_output,
        case.measured.correctness,
        case.measured.served_healthy,
    )
    # After a failure a lost server explains, the harness asks it for one token: no answer from a server it saw
    # healthy this iteration is the change's (a REVERT), not the harness's (NOT MEASURED).
    asked = bool(
        served
        and served_healthy
        and _lost_explains(bench_output, correctness, campaign.pack.objective.get("metric", _DEFAULT_METRIC))
    )
    lost = (
        _server_lost(
            campaign.config,
            container,
            _Results(bench_output, correctness, campaign.pack.objective.get("metric", _DEFAULT_METRIC)),
            campaign.pack.objective.get("measurement", {}),
        )
        if served and served_healthy
        else None
    )
    node = state.node_evidence()
    if lost:
        state.iteration_notes["server_lost"] = lost
        # Under the change, or on a node that no longer serves? When the node has not just served cleanly, the kept
        # tree is served again to say (the control), before the gate reads the failure.
        node = _serving_evidence(
            at,
            _Symptom(_AT_MEASURE, oc.BENCH_FAILED, oc.SILENT),
            _Proposed(change, claim_class),
            _Seen(load=True, lost=lost, measurement=campaign.pack.objective.get("measurement", {})),
        )
    return asked, lost, node


def _judge_evidence(case: _Judged) -> _Gathered | dict:
    """The judge's first stage: the evidence, everything worked out before the gate is asked. Where a server was
    lost under the change and its control found a server that did not stop, the settled result (``_settle``): the
    iteration ends there."""
    from arbor.directions import revisit as _revisit_mod
    from arbor.measure import armcheck, scope as _scope

    campaign, at = case.turn.campaign, case.turn.at
    state, session_dir_p, iteration = at.state, at.session_dir_p, at.iteration
    change, claim_class = case.proposed.change, case.proposed.claim_class
    iter_dir, agent_output = case.work.iter_dir, case.work.agent_output
    bench_output, arm, scope = case.measured.bench_output, case.measured.arm, case.measured.scope

    # The operating point the bench says it ran at, over the configured one.
    if scope is not None:
        scope = _scope.refine(scope, bench_output)
        _scope.write(scope, iter_dir)
        state.iteration_notes["scope"] = scope
    integrity_ok, integrity_reason, moved = _judge_integrity(case)
    git_diff = _judge_diff(case)
    out_of_tree_block = _judge_out_of_tree(case)
    served, pair, pair_error = _judge_settings(case)
    bundle, scope = _judge_bundle(case, scope, served, pair, pair_error)
    claimed_bundle = bundle if state.policy.bundles else None

    # ── Ledger: persist what the agent learned, whatever the verdict ────────
    # Done before the gate on purpose. A REJECT that leaves behind a measuring
    # instrument and a number nobody had before is a successful iteration, and
    # the pack says to record it that way — so the record must not be
    # conditional on the change surviving.
    finding_ids = _persist_findings(campaign, agent_output, iteration, scope)

    # ── The arm, as the live server shows it ────────────────────────────────
    # On the row whatever the mode, so the history and the critic see it; the
    # gate refuses on it only when the pack enforces it.
    arm_mode = state.policy.arm_check
    if arm:
        state.iteration_notes["arm_check"] = armcheck.brief(arm)
    stability = _judge_stability(case, served)
    measurement_block, match, guard_check = _judge_guards(case)
    asked, lost, node = _judge_lost(case, served)
    if lost and _control_stuck(state):
        return _settle(_outcome(state, _AT_MEASURE, oc.SERVER_STUCK), at, _Said(change, "", claim_class, finding_ids))

    # A revisit of a change whose one reading settled nothing: this is its second sample, and it decides.
    first_sample = (_revisit_mod.armed(session_dir_p, iteration) or {}).get("inconclusive") or None
    return _Gathered(
        scope=scope,
        integrity_ok=integrity_ok,
        integrity_reason=integrity_reason,
        moved=moved,
        git_diff=git_diff,
        out_of_tree_block=out_of_tree_block,
        served=served,
        pair=pair,
        bundle=bundle,
        claimed_bundle=claimed_bundle,
        finding_ids=finding_ids,
        arm_mode=arm_mode,
        stability=stability,
        measurement_block=measurement_block,
        match=match,
        guard_check=guard_check,
        asked=asked,
        lost=lost,
        node=node,
        first_sample=first_sample,
    )


def _judge_gate(case: _Judged, seen: _Gathered, acc: dict | None):
    """The gate's result for the iteration (arbor/measure/gate.py ``run_gate``), on the evidence as gathered and
    with ``acc`` as the accuracy check's result, None where none ran."""
    from arbor.measure.gate import Claim, Evidence, Kept, Reading, run_gate

    campaign, state, claim_class = case.turn.campaign, case.turn.at.state, case.proposed.claim_class
    bench_output, correctness, arm = case.measured.bench_output, case.measured.correctness, case.measured.arm
    return run_gate(
        campaign.pack.objective,
        Reading(bench_output, correctness, seen.integrity_ok),
        Kept(state.best_metric, secondary_best=state.best_secondary),
        Claim(claim_class=claim_class, final=bool(seen.first_sample)),
        Evidence(
            arm=arm if seen.arm_mode == "enforce" else None,
            bundle=seen.claimed_bundle,
            accuracy=acc,
            stability=seen.stability,
            guards=seen.guard_check,
            matched=seen.match,
            lost=seen.lost,
            asked=seen.asked,
            node=seen.node,
        ),
    )


def _judge_accuracy_trigger(case: _Judged, seen: _Gathered) -> tuple[list, bool]:
    """What asks for the full eval set, and whether the gate would refuse the arm before reading it
    (``(by, refused)``): the numerics knobs the change moved, the switches it turned on and what the turn said;
    refused after a moved validator, a failed correctness check, or a refused arm or bundle."""
    from arbor.measure import knobs as _knobs
    from arbor.measure import accuracy as _accuracy
    from arbor.measure import switches as _switches

    session_dir_p, agent_output = case.turn.at.session_dir_p, case.work.agent_output
    correctness, arm = case.measured.correctness, case.measured.arm
    pair, integrity_ok, arm_mode, claimed_bundle = seen.pair, seen.integrity_ok, seen.arm_mode, seen.claimed_bundle
    on = _switches.turned_on(session_dir_p, *pair) if pair else []
    by = _accuracy.trigger(_knobs.changes(*pair) if pair else {}, agent_output, on)
    refused = (
        not integrity_ok
        or not correctness.get("passed")
        or (arm_mode == "enforce" and (arm or {}).get("status") == "mismatch")
        or (claimed_bundle is not None and not claimed_bundle.get("ok"))
    )
    return by, refused


def _judge_accuracy_eval(case: _Judged, by: list) -> dict:
    """The full eval set, measured for what asked for it (``by``): its result, or, where it did not run, a record
    that says so. On the row either way."""
    from arbor.measure import accuracy as _accuracy

    campaign, state, iter_dir = case.turn.campaign, case.turn.at.state, case.work.iter_dir
    print(f"[arbor] Accuracy gate: full GSM8K for {', '.join(by)}", file=sys.stderr, flush=True)
    try:
        accuracy = _accuracy.measure(campaign.config, iter_dir, by, state.policy.accuracy_tolerance)
    except Exception as e:  # an eval that did not run measured nothing
        _logger.debug("the accuracy eval did not run", exc_info=True)
        accuracy = {"triggered": True, "by": by, "score": None, "error": f"accuracy eval failed: {e}"}
    state.iteration_notes["accuracy"] = _accuracy.brief(accuracy)
    print(
        f"[arbor] Accuracy: {accuracy.get('score')} against {accuracy.get('golden')} ({accuracy.get('source')})",
        file=sys.stderr,
        flush=True,
    )
    return accuracy


def _judge_gate_notes(case: _Judged, seen: _Gathered, gate, accuracy: dict | None) -> _Ruling:
    """The gate's verdict as the judge takes it up: said, its cause and whose fault on the row, the node told what
    the iteration showed of it, the alarm raised where the node is what failed, and the control's words in the
    reason, which is written into the gate's result too. The ruling as it stands then."""
    campaign, at = case.turn.campaign, case.turn.at
    state, container, session_dir_p, iteration = at.state, at.container, at.session_dir_p, at.iteration
    claim_class = case.proposed.claim_class
    decision, reason = gate.decision, gate.reason
    print(f"[arbor] Gate: {decision} ({claim_class}) — {reason}", file=sys.stderr, flush=True)
    # Its cause and whose fault, for the row: the classifier's reading of what the gate saw, or of its judgement.
    out = gate.outcome or oc.classify(oc.Obs(_AT_JUDGE, oc.JUDGED, judgement=gate.verdict))
    state.iteration_notes["cause"], state.iteration_notes["by"] = out.cause, out.by
    state.node_note(clean=out.clean, fault=out.fault)  # what this iteration showed of the node
    state._step = oc.step(out)  # and how far it got, for the unmeasured streak
    if out.alarm:
        _alarm(state, campaign.config, container, session_dir_p, iteration)
    restored = _control_restored(state)  # read before a row takes the notes
    if decision != _INVALID:  # a NOT MEASURED row gets it where it is booked
        reason = gate.reason = _control_says(reason, state)
    if gate.inconclusive:
        state.iteration_notes["inconclusive"] = gate.inconclusive
    if gate.under_bar and decision == _REVERT:
        # Faster, and under the bar (arbor/measure/gate.py): on the row, for a kernel lane's S5 and the map.
        state.iteration_notes["under_bar"] = gate.under_bar
    return _Ruling(
        decision=decision,
        reason=reason,
        gate=gate,
        out=out,
        accuracy=accuracy,
        restored=restored,
        finding_ids=seen.finding_ids,
    )


def _judge_second_sample(case: _Judged, first_sample: dict, ruling: _Ruling) -> _Ruling:
    """A second sample's rule: the two readings on the row, and a KEEP whose mean with the first is short of the
    bar made a REVERT. The ruling, as it was or with that."""
    campaign, state = case.turn.campaign, case.turn.at.state
    decision, reason, gate = ruling.decision, ruling.reason, ruling.gate
    # The two readings' mean decides against the bar: a second sample that clears it alone, after a first that
    # fell short, is one reading above and one below.
    bar = (campaign.pack.objective.get("measurement", {}).get("threshold_rel", _DEFAULT_THRESHOLD_REL) - 1) * 100
    first_pct = float(first_sample.get("delta_pct") or 0.0)
    mean = (first_pct + float(gate.delta_pct or 0.0)) / 2
    state.iteration_notes["samples"] = {
        "first_delta_pct": first_pct,
        "second_delta_pct": round(gate.delta_pct, _PCT_DECIMALS),
        "mean_delta_pct": round(mean, _PCT_DECIMALS),
        "bar_pct": round(bar, _PCT_DECIMALS),
    }
    if decision == _KEEP and gate.booked and mean < bar:
        decision = _REVERT
        reason = (
            f"{reason} [its second sample: with the first ({first_pct:+.2f}%) the mean is {mean:+.2f}%, "
            f"short of the {bar:.2f}% bar]"
        )
        out = _outcome(state, _AT_JUDGE, oc.JUDGED, judgement=oc.REVERT)
        print(f"[arbor] Gate override: {reason}", file=sys.stderr, flush=True)
        ruling = replace(ruling, decision=decision, reason=reason, out=out)
    return ruling


def _judge_ruling(case: _Judged, seen: _Gathered) -> _Ruling | dict:
    """The judge's second stage: the accuracy check where one is owed, the gate's verdict with its notes, and the
    second sample's rule. Where the gate measured nothing (NOT MEASURED), the settled result (``_settle``): the
    iteration ends before the critic."""
    from arbor.measure import accuracy as _accuracy

    campaign, at = case.turn.campaign, case.turn.at
    state = at.state
    change, claim_class = case.proposed.change, case.proposed.claim_class

    # ── Accuracy (arbor/measure/accuracy.py) ────────────────────────────────
    # The full eval set, on a GSM8K workload, when the change moved a numerics
    # knob, turned on a switch a KEEP landed off, or the agent said NUMERICS, and
    # in component mode at every KEEP; only where the gate would judge the arm on
    # it: not after a failed correctness check, a moved validator, or a refused
    # arm or bundle.
    accuracy = None
    if seen.served and _accuracy.gsm8k_workload(campaign.config, state.policy)[0]:
        by, refused = _judge_accuracy_trigger(case, seen)
        # Component mode: the gate decides without the eval first, so only an arm it
        # would keep pays for the full set.
        if (
            not by
            and not refused
            and _accuracy.every_keep(campaign.config, state.policy)
            and _judge_gate(case, seen, None).decision == _KEEP
        ):
            by = [_accuracy.EVERY_KEEP]
        if by and not refused:
            accuracy = _judge_accuracy_eval(case, by)

    # ── Gate decides ────────────────────────────────────────────────────────
    ruling = _judge_gate_notes(case, seen, _judge_gate(case, seen, accuracy), accuracy)
    if seen.first_sample:
        ruling = _judge_second_sample(case, seen.first_sample, ruling)

    # ── Not measured ────────────────────────────────────────────────────────
    # Short-circuit before the critic. There is nothing for a critic to judge:
    # the harness failed, so no evidence about the change exists. The tree
    # stands, the counters do not move, and the next iteration retries.
    if ruling.decision == _INVALID:
        # A moved validator stays moved, so every later iteration would fail the same way: the run ends at this one.
        return _settle(
            ruling.out,
            at,
            _Said(
                change,
                ruling.reason,
                claim_class,
                seen.finding_ids,
                stop=_moved_stop(seen.moved) if ruling.out.stop and seen.moved else None,
            ),
        )
    return ruling


def _judge_critic_prompt(case: _Judged, seen: _Gathered, ruling: _Ruling) -> str:
    """The critic's prompt for the iteration (``_build_critic_prompt``): what it is shown of the evidence, what the
    harness decided before it is asked, and the form. Built before the critic's turn, outside what guards the turn:
    a template that cannot be read ends the iteration, where a turn that fails is a critic that could not be run."""
    from arbor.policy import prompts as _prompts
    from arbor.measure import armcheck

    campaign, at = case.turn.campaign, case.turn.at
    state, session_dir_p, iteration = at.state, at.session_dir_p, at.iteration
    change, claim_class = case.proposed.change, case.proposed.claim_class
    iter_dir, agent_output = case.work.iter_dir, case.work.agent_output
    bench_output, correctness, arm = case.measured.bench_output, case.measured.correctness, case.measured.arm
    return _build_critic_prompt(
        state,
        iteration,
        _Shown(
            seen.git_diff,
            bench_output,
            correctness,
            agent_output=agent_output,
            out_of_tree_block=seen.out_of_tree_block,
            arm_block=armcheck.critic_block(arm, seen.arm_mode),
            bundle=seen.bundle,
            accuracy=ruling.accuracy,
        ),
        _Gated(
            seen.integrity_ok,
            seen.integrity_reason,
            threshold=campaign.pack.objective.get("measurement", {}).get("threshold_rel", _DEFAULT_THRESHOLD_REL),
            claim_class=claim_class,
            change=change,
            gate_decision=ruling.decision,
            gate_reason=ruling.reason,
            constraints=campaign.pack.constraints,
        ),
        _CriticForm(
            template=_prompts.template(campaign.config, _CRITIC, campaign.session_root, _prompts.base_dir(campaign)),
            paths={"iteration": iter_dir, "session": session_dir_p},
        ),
    )


def _judge_critic_turn(case: _Judged, ruling: _Ruling, critic_prompt: str) -> tuple[str, str] | dict:
    """The critic's turn on its prompt: what it decided and why (``(verdict, critic_reason)``), noted for the row.
    A critic that could not be run upholds, and says so, where that costs a KEEP nothing; where a KEEP's critic is
    required, the settled result (``_settle``): the change is not measured yet."""
    campaign, at, arbor_root = case.turn.campaign, case.turn.at, case.turn.arbor_root
    state = at.state
    change, claim_class = case.proposed.change, case.proposed.claim_class
    decision, finding_ids = ruling.decision, ruling.finding_ids
    try:
        critic_output = _run_phase(
            _run_claude(critic_prompt, arbor_root, allowed_tools=[_TOOL_READ, _TOOL_BASH], label=_CRITIC),
            _CRITIC,
            campaign.config,
        )
        verdict, critic_reason = _parse_critic_decision(critic_output)
        decided = _critic_decided(critic_output)
        if decision == _KEEP and not decided:
            raise RuntimeError("the critic gave no DECISION line")
        # A finding's critic that gave no DECISION line upholds nothing: the gate's verdict stands without it,
        # and the row says why there is no decision, not whatever REASON line the answer happened to hold.
        if decided:
            _note_critic(state, verdict, critic_reason)
        else:
            _note_critic(state, CRITIC_UNAVAILABLE, "the critic gave no DECISION line")
    except Exception as e:  # noqa: BLE001 - a critic that could not be run is noted below; it upholds nothing
        _logger.debug("the critic's turn failed: %s", checkpoints.redact(traceback.format_exc()))
        print(f"[arbor] Critic error: {e}", file=sys.stderr, flush=True)
        _note_critic(state, CRITIC_UNAVAILABLE, e)
        if decision == _KEEP and component.critic_required(campaign.config):
            # A KEEP NOBODY REVIEWED DOES NOT LAND. The critic is part of a KEEP's verdict: it is what reads the
            # diff against the claim. One whose critic could not run (its model, its turn's cap, a prompt it
            # could not take, no verdict in its answer) is not measured yet: the change leaves the tree and waits
            # for the revisit, which reviews it again. The agent's fault, so three in a row end the run. Under a
            # host too, unless the host says the critic is advisory (``component.critic``).
            cut = (
                (_cut_by(e.bound) if e.by_deadline else oc.AGENT_TURN_CAP)
                if isinstance(e, component.PhaseTimeout)
                else _agent_symptom()
            )
            return _settle(
                _outcome(state, _AT_JUDGE, cut),
                at,
                _Said(
                    change,
                    f"the critic could not review this KEEP ({e}): a KEEP does not land unreviewed",
                    claim_class,
                    finding_ids,
                ),
            )
        # A host that gates every KEEP again may say the critic is advisory: a critic cut by its phase cap then
        # does not cost a KEEP the gate measured. A finding (a probe) keeps nothing the server runs. Both stand,
        # and say so.
        verdict, critic_reason = _UPHOLD, f"critic unavailable ({e}) — gate verdict stands"
    return verdict, critic_reason


def _judge_critic(case: _Judged, seen: _Gathered, ruling: _Ruling) -> _Ruling | dict:
    """The judge's third stage: the rule for a probe that recorded nothing, then the critic, which may only
    downgrade. The ruling, as it was or a REVERT. The settled result (``_settle``) where the iteration ends here:
    a KEEP whose required critic could not be run, and a measurement the critic says cannot be trusted."""
    at = case.turn.at
    state = at.state
    change, claim_class = case.proposed.change, case.proposed.claim_class
    decision, reason, finding_ids = ruling.decision, ruling.reason, ruling.finding_ids

    # A PROBE whose whole point was to close an uncertainty but that recorded
    # nothing has produced no deliverable. The critic would catch this, but the
    # check is mechanical so it should not cost a model call.
    if decision == _PROBE and not finding_ids and oc.booked(_outcome(state, _AT_JUDGE, oc.RULE)) == oc.REVERT:
        decision = _REVERT
        reason = "probe closed no ledger entry — nothing was learned"
        print(f"[arbor] Gate override: {reason}", file=sys.stderr, flush=True)

    # ── Critic may downgrade ────────────────────────────────────────────────
    if decision != _REVERT:
        print("[arbor] Running critic...", file=sys.stderr, flush=True)
        critic_prompt = _judge_critic_prompt(case, seen, ruling)
        said = _judge_critic_turn(case, ruling, critic_prompt)
        if isinstance(said, dict):
            return said
        verdict, critic_reason = said

        print(f"[arbor] Critic: {verdict} — {critic_reason}", file=sys.stderr, flush=True)
        if verdict == "RECHECK":
            # The run itself was broken, as the critic reads it: no evidence about the change, good or bad. Nothing
            # is booked for or against it, and it is measured again.
            return _settle(
                _outcome(state, _AT_JUDGE, oc.MEASUREMENT_BROKEN),
                at,
                _Said(change, f"critic: the measurement cannot be trusted: {critic_reason}", claim_class, finding_ids),
            )
        if verdict == _REVERT and oc.booked(_outcome(state, _AT_JUDGE, oc.RULE)) == oc.REVERT:
            decision = _REVERT
            reason = f"critic override: {critic_reason}"
    return replace(ruling, decision=decision, reason=reason)
