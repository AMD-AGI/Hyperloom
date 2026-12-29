# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the iteration's stages after the turn: the claim, the commit, the rules, the admission to a measurement.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import replace
from arbor import chapters, component
from arbor import outcome as oc
from arbor.measure.intents import resolve
from arbor.state import Recorded

from arbor.policy.claude_loop.values import (
    _AT_PROPOSE,
    _BENCH,
    _CHECKOUT,
    _CLEAN,
    _CLEAN_UNTRACKED,
    _CORRECTNESS,
    _DIFF,
    _DOCUMENT,
    _HEAD,
    _NAME_ONLY,
    _PARENT,
    _PROBE,
    _RESET,
    _SESSION_FILE,
    _STATUS_SKIPPED,
)
from arbor.policy.claude_loop.shapes import _Edited, _Iter, _Measured, _Proposed, _Said, _Work
from arbor.policy.claude_loop.owed import _owed_record, _say_owed_unchecked
from arbor.policy.claude_loop.booking import _outcome, _persist_findings, _settle
from arbor.policy.claude_loop.evidence import (
    READONLY_PROBE_PREFIXES,
    _aiter_table_problems,
    _fold_agent_commits,
    _golden_changes,
    _probe_is_readonly,
    _served_change,
    _update_graphs,
    _weight_precision_changes,
)
from arbor.policy.claude_loop.judge import _finalize_iteration
from arbor.policy.claude_loop.propose import _iter_note_used

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


def _iter_map_lines(it: _Iter, edited: _Edited) -> None:
    """The map lines of what the turn said (DIRECTIONS, DIRECTION) applied to the map, each said as taken or
    refused. Lines that cannot be applied are said, and the iteration goes on."""
    from arbor import directions as _directions

    session_dir_p, campaign, iteration, scope = it.session_dir_p, it.campaign, it.iteration, it.scope
    context, agent_output = edited.prompted.context, edited.agent_output
    state, map_doc = context.at.state, context.map_doc
    # The agent's map lines (DIRECTIONS / DIRECTION), applied before any return
    # path: a dossier iteration changes no workspace file and returns early.
    if map_doc is not None:
        try:
            for ev in _directions.apply_output(
                _directions.Run(campaign, state, session_dir_p), agent_output, iteration, scope=scope
            ):
                what = ev.get("note") or ev.get("status") or ev.get("error")
                print(
                    f"[arbor] map: {'OK' if ev.get('ok') else 'REJECTED'} {ev.get('id', '')} {what}".replace("  ", " "),
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as e:  # the map must not cost the iteration
            _logger.debug("the agent's map lines were not applied", exc_info=True)
            print(f"[arbor] map: could not apply the agent's map lines: {e}", file=sys.stderr, flush=True)


def _iter_demoted(it: _Iter, edited: _Edited) -> str:
    """The class the change is held to: the class the turn claimed, or "B" for a probe past its budget or with the
    sub-floor bundle due, where the map does not waive the cap."""
    from arbor import directions as _directions

    session_dir_p, campaign = it.session_dir_p, it.campaign
    context, claim_class = edited.prompted.context, edited.claim_class
    state, map_doc = context.at.state, context.map_doc
    # A probe budget the agent talked past is not a probe. Demote it to B so it
    # is held to the throughput bar rather than skipping the server run. Not
    # while the map is written or updated: that round is LEARNs by design.
    if (
        claim_class == _PROBE
        and state.probes_exhausted()
        and not _directions.waives_learn_cap(map_doc, campaign, state)
    ):
        print(
            f"[arbor] PROBE declared but budget exhausted "
            f"(probe_streak={state.probe_streak}/{state.learn_budget()}) "
            f"— demoting to class B",
            file=sys.stderr,
            flush=True,
        )
        claim_class = "B"
    from arbor.directions import subfloor

    if (
        claim_class == _PROBE
        and subfloor.due(session_dir_p, campaign, state)
        and not _directions.waives_learn_cap(map_doc, campaign, state)
    ):
        print(
            f"[arbor] PROBE declared but the sub-floor bundle is due "
            f"({subfloor.total(session_dir_p):.2f} %) — demoting to class B",
            file=sys.stderr,
            flush=True,
        )
        claim_class = "B"
    return claim_class


def _iter_claim(it: _Iter, edited: _Edited) -> _Edited | dict:
    """Step 2, after the turn: what the turns used and what they owed on the iteration's row, the turn's map lines
    applied (``_iter_map_lines``), and the class the change is held to (``_iter_demoted``), said. What the turn
    left, with that class. The iteration's result where the proposing turn left unused a skill whose skill says
    that refuses the change: nothing of the turn is taken."""
    container, workspace, iteration = it.container, it.workspace, it.iteration
    prompted, owes, chapter_owes, change = edited.prompted, edited.owes, edited.chapter_owes, edited.change
    at, uses, turn_start = prompted.context.at, prompted.uses, prompted.turn_start
    state = at.state
    _iter_note_used(at, uses)
    # What the turn owed, on the iteration's row whatever its verdict (``skills_owed``). A skill left unused whose
    # skill says so refuses the turn's change: it is discarded before any commit, and nothing of the turn is applied.
    owed_turns = [owes] if owes is not None else chapter_owes
    if owed_turns:
        noted = _owed_record(owed_turns)
        if noted:
            state.iteration_notes["skills_owed"] = noted
        for owed_turn in owed_turns:
            if not owed_turn.checked:
                _say_owed_unchecked(owed_turn.unchecked_why or "the turn ran without the agent SDK's hooks")
    if owes is not None:
        unpaid = owes.refused()
        if unpaid:
            from arbor.execute.workspace import git as _git

            _fold_agent_commits(container, turn_start)  # what the turn committed by itself is its change too
            for args in ((_RESET, "-q"), (_CHECKOUT, "--", "."), (_CLEAN, _CLEAN_UNTRACKED)):
                try:
                    _git(container, workspace, *args)
                except RuntimeError:  # each of the three is tried whatever became of the one before
                    pass
            names = ", ".join(e["skill"] for e in unpaid)
            reason = (
                f"the turn owed {names} and ended without using {'it' if len(unpaid) == 1 else 'them'}, "
                f"after it was told {owes.holds} time(s): its change is not taken"
            )
            print(f"[arbor] {reason}", file=sys.stderr, flush=True)
            return _settle(
                _outcome(state, _AT_PROPOSE, oc.SKILL_UNPAID, candidate=False),
                at,
                _Said(f"iteration {iteration} ({reason})", reason, claim_class=_PROBE, findings=[]),
            )

    _iter_map_lines(it, edited)
    claim_class = _iter_demoted(it, edited)

    print(f"[arbor] Claim class: {claim_class} — {change}", file=sys.stderr, flush=True)
    return replace(edited, claim_class=claim_class)


def _iter_no_change(it: _Iter, edited: _Edited, scan_ids: list) -> dict:
    """An iteration whose turn changed no file, booked. A finding, where a probe wrote a ledger record
    (``scan_ids``, the records the turn wrote), where the skills of a chapter's own turn each ran, or where the
    forge did the stage; else a REVERT nobody measured. The iteration's result."""
    session_dir_p, campaign, arbor_root, iteration = it.session_dir_p, it.campaign, it.arbor_root, it.iteration
    prompted, chapter_turn, forged = edited.prompted, edited.chapter_turn, edited.forged
    change, claim_class = edited.change, edited.claim_class
    at, chapter = prompted.context.at, prompted.chapter
    state = at.state
    # A chapter's turn (the dossier, the map, a round's end) is not asked for a change: what it is for is what
    # its skills write. When each of them ran, that is its deliverable, with or without a ledger line. Booked as
    # an agent that changed nothing, it read as a REVERT nobody measured, and counted against the pace.
    chapter_done = chapter_turn and chapters.delivered(campaign, chapter, session_dir_p, arbor_root)
    # A stage the forge did (arbor/forge.py) is the same: its pinned report is what the iteration leaves, and the
    # kernel is in the forge's own directory until S4 puts it in the tree.
    forge_done = bool(forged.get("forged"))
    out = _outcome(
        state,
        _AT_PROPOSE,
        oc.LEARNED if (claim_class == _PROBE and scan_ids) or chapter_done or forge_done else oc.NO_CHANGE,
        candidate=False,
    )
    if oc.booked(out) == oc.KEEP:
        pace = state.null_streak
        state.record_probe(
            Recorded(
                iteration=iteration,
                change=change,
                tier=state.tier,
                findings=scan_ids,
                reason=(
                    "scan probe — no workspace change"
                    if scan_ids or not (chapter_done or forge_done)
                    else "the chapter's skills ran — no workspace change"
                    if chapter_done
                    else "the forge did the stage — no workspace change"
                ),
            )
        )
        if (chapter_done or forge_done) and not scan_ids:
            # A finding with no ledger line counts as a null. A chapter was asked for its documents, not for a
            # gain: it says nothing about the tier's pace, so the pace stays where it was.
            state.null_streak = pace
        state.save(session_dir_p / _SESSION_FILE)
        print(f"[arbor] PROBE: scan recorded {scan_ids}", file=sys.stderr, flush=True)
        return {
            "iteration": iteration,
            "decision": _PROBE,
            "metric": 0.0,
            "change": change,
            "claim_class": claim_class,
            "findings": scan_ids,
        }
    print("[arbor] REVERT: no changes", file=sys.stderr, flush=True)
    return _settle(out, at, _Said(change, "agent made no changes to workspace", claim_class, scan_ids))


def _iter_commit(it: _Iter, edited: _Edited) -> list[str] | dict:
    """Step 3, the harness commits: what the turn committed by itself is folded into the iteration's own commit,
    the workspace and the other editable trees are committed, and the claim's file is written for a host's
    SIGTERM. The other editable trees that changed. The iteration's result where it ends before a commit: a
    submodule's content that no commit can hold, and a turn that changed no file (``_iter_no_change``)."""
    from arbor.execute.workspace import commit, has_changes

    campaign, config, container, workspace = it.campaign, it.config, it.container, it.workspace
    session_dir_p, iter_dir, iteration, scope = it.session_dir_p, it.iter_dir, it.iteration, it.scope
    prompted, agent_output = edited.prompted, edited.agent_output
    change, claim_class = edited.change, edited.claim_class
    at, turn_start, uses = prompted.context.at, prompted.turn_start, prompted.uses
    state = at.state
    # The other editable trees (AITER) count too: a change confined to one is a change
    # (arbor/execute/trees.py), committed and reverted with the workspace's.
    from arbor.execute import trees as _trees

    folded = _fold_agent_commits(container, turn_start)
    if folded:
        print(
            f"[arbor] The agent committed by itself in {', '.join(folded)}: its commits are folded into this "
            f"iteration's own",
            file=sys.stderr,
            flush=True,
        )
    trees_changed = _trees.changed(container, config)
    # A submodule's own content is in no commit of its tree (arbor/execute/trees.py). Content there that is not what
    # Arbor recorded cannot be kept and cannot be taken out: nothing is committed, persisted or benched, and the run
    # ends at this iteration (the cause ``change_uncarried``). Booked as "no changes" it stayed in the tree, and the
    # next reading was credited with it. What the turn left in the workspace and the trees themselves goes back with
    # the kept tree, as after any iteration that is not measured.
    moved = _trees.submodule_moves(container, config, session_dir_p)
    for move in moved:
        print(f"[arbor] WARNING: {_trees.submodule_said(move)}", file=sys.stderr, flush=True)
    uncarried = [move for move in moved if move["change"] in ("edited", "new")]
    if uncarried:
        state.iteration_notes["submodules"] = uncarried
        _iter_note_used(at, uses)
        return _settle(
            _outcome(state, _AT_PROPOSE, oc.CHANGE_UNCARRIED, candidate=False),
            at,
            _Said(change, _trees.submodule_refusal(moved), claim_class, findings=[], stop=_trees.submodule_stop(moved)),
        )
    if not has_changes(container, workspace) and not trees_changed:
        # A pure-scan PROBE legitimately changes no files — "I read the upstream
        # branches and there is nothing new" is a result the pack explicitly
        # asks for. It still has to produce a ledger record to count.
        scan_ids = _persist_findings(campaign, agent_output, iteration, scope)
        return _iter_no_change(it, edited, scan_ids)

    sha = commit(container, workspace, f"iter-{iteration}: {change}")
    print(f"[arbor] Committed: {sha[:12]} — {change}", file=sys.stderr, flush=True)
    if trees_changed:
        iter_dir.mkdir(parents=True, exist_ok=True)
        done = _trees.commit(container, trees_changed, f"iter-{iteration}: {change}", iter_dir)
        print(
            f"[arbor] Committed in {', '.join(f'{t} {s[:12]}' for t, s in done.items())}", file=sys.stderr, flush=True
        )
    _update_graphs(campaign, container, "after the commit")
    # What a host's SIGTERM books if it lands before the verdict (component.Run.terminated): the declared intent and
    # change, not a guess.
    try:
        iter_dir.mkdir(parents=True, exist_ok=True)
        (iter_dir / component.CLAIM_FILE).write_text(
            json.dumps({"iteration": iteration, "claim_class": claim_class, "change": change, "workspace": sha}) + "\n"
        )
    except OSError as exc:
        print(f"[arbor] WARNING: {component.CLAIM_FILE} not written: {exc}", file=sys.stderr, flush=True)
    return trees_changed


def _iter_rules(it: _Iter, edited: _Edited) -> dict | None:
    """Step 3a, the hard rules, asked of the commit before any GPU time. The iteration's result where the change
    breaks one: a REVERT, unmeasured, the commit undone. None where it breaks none."""
    campaign, config, container, workspace = it.campaign, it.config, it.container, it.workspace
    session_dir_p, iter_dir, iteration, scope = it.session_dir_p, it.iter_dir, it.iteration, it.scope
    agent_output, change, claim_class = edited.agent_output, edited.change, edited.claim_class
    at = edited.prompted.context.at
    state = at.state
    # A hard rule, before any GPU time: a change that sets another weight precision is another model's entry.
    # Reverted unmeasured, whatever its intent.
    # The same for a tuned AITER table that lacks AITER's own columns: AITER would not read it, and a host refuses to
    # import it.
    # Under a host, the keys of its golden acceptance too (golden_al in its base launch record): MB refuses a candidate
    # that touches them on import.
    weight_changes = _weight_precision_changes(container, workspace)
    golden = [] if weight_changes else _golden_changes(config, container, workspace)
    table_problems = (
        [] if weight_changes or golden else _aiter_table_problems(container, workspace, session_dir_p, iter_dir)
    )
    if weight_changes or golden or table_problems:
        if weight_changes:
            reason = "changes the model's weight precision, which no change may do: " + "; ".join(weight_changes)
        elif golden:
            reason = "changes the host's golden acceptance, which the host owns and refuses on import: " + "; ".join(
                golden
            )
        else:
            reason = (
                "a tuned AITER table lacks AITER's own columns, so AITER and a host would not read it as meant: "
                + "; ".join(table_problems)
            )
        print(f"[arbor] REVERT: {reason}", file=sys.stderr, flush=True)
        findings = _persist_findings(campaign, agent_output, iteration, scope)
        return _settle(
            _outcome(state, "admit", oc.RULE),
            at,
            _Said(change, reason, claim_class, findings, tell={"claim_class": claim_class, "reason": reason}),
            undo=workspace,
        )
    return None


def _iter_probe_readonly(it: _Iter) -> bool:
    """Whether the iteration's commit is confined to the paths a probe may write with no server run (eval/, the
    ledger), said either way. A commit whose files cannot be listed is not."""
    container, workspace = it.container, it.workspace
    from arbor.execute.workspace import git as _git

    try:
        changed = [
            p.strip() for p in _git(container, workspace, _DIFF, _NAME_ONLY, _PARENT, _HEAD).splitlines() if p.strip()
        ]
    except RuntimeError:
        changed = []
    if _probe_is_readonly(changed):
        print(
            f"[arbor] Read-only probe ({len(changed)} file(s) under "
            f"{'/, '.join(READONLY_PROBE_PREFIXES)}) — skipping server run",
            file=sys.stderr,
            flush=True,
        )
        return True
    print(
        f"[arbor] Probe touches non-inert paths {changed[:5]} — full lifecycle required",
        file=sys.stderr,
        flush=True,
    )
    return False


def _iter_unserved(it: _Iter, edited: _Edited, trees_changed: list[str]) -> dict | None:
    """Step 3b2, asked of a change that claims the metric: what its commit changed of what is served, said. The
    iteration's result where it changed nothing served: a REVERT with no bench. None where it changed
    something."""
    campaign, config, container, workspace = it.campaign, it.config, it.container, it.workspace
    iteration, scope = it.iteration, it.scope
    agent_output, change, claim_class = edited.agent_output, edited.change, edited.claim_class
    at = edited.prompted.context.at
    state = at.state
    served = _served_change(container, workspace, config, trees_changed)
    if served is None:
        scan_ids = _persist_findings(campaign, agent_output, iteration, scope)
        reason = (
            "no served change: the commit leaves the served tree, the other editable trees and the live "
            "server flags and env as the kept tree has them; not benched"
        )
        print(f"[arbor] REVERT: {reason}", file=sys.stderr, flush=True)
        return _settle(_outcome(state, "admit", oc.NO_SERVED_CHANGE), at, _Said(change, reason, claim_class, scan_ids))
    print(f"[arbor] Served change: {served}", file=sys.stderr, flush=True)
    return None


def _iter_document(it: _Iter) -> tuple[dict, dict]:
    """Step 3c, a document workload's validators, run by the harness on the committed draft: the pack's bench and
    its correctness check, each in its phase (``(bench_output, correctness)``)."""
    from arbor.execute.bench import run_bench, run_correctness

    config, workspace, session_dir_p = it.config, it.workspace, it.session_dir_p
    iter_dir, iteration = it.iter_dir, it.iteration
    print(
        "[arbor] Document workload — the harness runs the pack's bench and "
        "correctness on the committed draft; no server",
        file=sys.stderr,
        flush=True,
    )
    doc_env = {"WORKSPACE_ROOT": workspace, "ITERATION": str(iteration), "SESSION_DIR": str(session_dir_p)}
    from arbor.execute.bench import correctness_seconds

    component.phase(_BENCH, int(config.get("bench_timeout", 600)))  # the heartbeat's: run_bench's bound
    bench_output = run_bench(config, str(iter_dir), extra_env=doc_env)
    print(f"[arbor] Bench result: {json.dumps(bench_output)[:300]}", file=sys.stderr, flush=True)
    component.phase(_CORRECTNESS, correctness_seconds(config))
    correctness = run_correctness(config, str(iter_dir), extra_env=doc_env)
    print(f"[arbor] Correctness: {correctness.get('passed', False)}", file=sys.stderr, flush=True)
    return bench_output, correctness


def _iter_admit(it: _Iter, edited: _Edited, trees_changed: list[str]) -> dict | None:
    """Steps 3a to 3c, what is settled about the commit before a server is started for it: the hard rules
    (``_iter_rules``); a read-only probe (``_iter_probe_readonly``), which goes to the judge with no server run; a
    change that claims the metric and serves nothing new (``_iter_unserved``); and a document, whose validators
    the harness runs (``_iter_document``) before the judge. The iteration's result where it ends in one of them.
    Else None, once the sub-floor ideas the turn says it served are marked."""
    from arbor.directions import subfloor

    campaign, workspace, iter_dir = it.campaign, it.workspace, it.iter_dir
    session_dir_p, iteration, iter_start_ts, scope = it.session_dir_p, it.iteration, it.iter_start_ts, it.scope
    context, agent_output = edited.prompted.context, edited.agent_output
    change, claim_class = edited.change, edited.claim_class
    # ── Step 3a: the weights' precision is the campaign's ───────────────────
    ended = _iter_rules(it, edited)
    if ended is not None:
        return ended

    # ── Step 3b: Read-only probe short-circuit ──────────────────────────────
    # A probe confined to eval/ and the ledger cannot change what the server does, so a server run would measure
    # nothing. This is the pack's own rule made mechanical: search in eval/, confirm on the server.
    #
    # Read off the registry rather than compared to a literal: WHICH intents may skip the server is a per-intent rule
    # (`server: skip_if_readonly`), so it belongs on the row with the rest of them. The two `claim_class == _PROBE`
    # tests above are budget bookkeeping, not a gate rule, and stay as they are.
    if resolve(claim_class).skips_server_when_readonly and _iter_probe_readonly(it):
        return _finalize_iteration(
            turn=context,
            proposed=_Proposed(change, claim_class),
            work=_Work(workspace, iter_dir, agent_output, iter_start_ts),
            measured=_Measured(
                bench_output={"status": _STATUS_SKIPPED, "reason": "read-only probe"},
                correctness={"passed": True, "response": "skipped — read-only probe"},
                scope=scope,
            ),
        )

    # ── Step 3b2: nothing served changed: no server, no bench ───────────────
    # A WIN or FIX whose commit leaves the served tree, the other editable trees and the live flags and env as the
    # kept tree has them would bench the kept tree again: a full bench for a number already known. It is booked REVERT
    # without one. A LEARN keeps its own rule above: its measurement may be the point.
    if resolve(claim_class).server == "always" and campaign.pack.workload.get("kind") != _DOCUMENT:
        ended = _iter_unserved(it, edited, trees_changed)
        if ended is not None:
            return ended

    # ── Step 3c: A document has no server: the harness runs the validators ──
    # A `document` workload (a plan, written before an optimization round)
    # produces text, not a serving tree. Its
    # bench scores the committed draft and its correctness script checks the
    # draft's hard requirements. Both are the pack's protected validators, run
    # here by the harness with no agent between the draft and the number --
    # the server and bench agents of steps 4 and 5 have nothing to do.
    if campaign.pack.workload.get("kind") == _DOCUMENT:
        bench_output, correctness = _iter_document(it)
        return _finalize_iteration(
            turn=context,
            proposed=_Proposed(change, claim_class),
            work=_Work(workspace, iter_dir, agent_output, iter_start_ts),
            measured=_Measured(bench_output=bench_output, correctness=correctness, scope=scope),
        )

    served = subfloor.mark_served(session_dir_p, agent_output, iteration)
    if served:
        print(f"[arbor] Sub-floor bundle served: {', '.join(served)}", file=sys.stderr, flush=True)
    return None
