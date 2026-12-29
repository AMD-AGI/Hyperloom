# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: the start's early stages: the hold of a session another run drives, the trees, the review and its answer.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

import os
import sys
import yaml
from arbor import component
from arbor.cli import review
from arbor.lifecycle import conflicts
from arbor.execute import flag_keeps
from arbor.pack import load_campaign
from arbor.pack.loader import config_problems

from arbor.master.layout import _DEADLINE_REASON, _DONE_REASON, _RUN_COMMAND
from arbor.master.clock import _bound
from arbor.master.session import Start, rolling_chain
from arbor.master.refusals import _pack_answers
from arbor.master.passes import _review_decided, _while_waiting
from arbor.master.ending import _early_end


def _start_hold(start: Start) -> int | None:
    """The session held for this driver and its guard started; then the records of what the campaign optimizes,
    where this start runs and how it was asked for."""
    args, held, launch = start.args, start.held, start.launch
    campaign, session_dir = start.campaign, start.session_dir
    from arbor import checkpoints
    from arbor import objective as _objective

    # One driver per session (arbor/checkpoints/): the session lock, exclusive, once the config is accepted (a refusal
    # touches nothing but its record) and before the session's own records are written. A second driver waits a minute
    # for one that is ending (a rolling chunk's predecessor, a host's restart), then exits 73, lease_held; checkpoint
    # create, restore and fork refuse while a driver holds it.
    holder = checkpoints.hold_session(session_dir, held)
    if holder is not None:
        print(
            f"[arbor] Another driver holds this session ({holder}): exit {component.EXIT_LEASE_HELD}. Start the "
            f"same command again once it has ended.",
            file=sys.stderr,
            flush=True,
        )
        return component.EXIT_LEASE_HELD
    # The end records of the run before (exit.json, refused.json, their aliases under a host): this start writes its
    # own, in both modes (arbor.host 2.3).
    if session_dir:
        component.clear_ends(session_dir)
    # A standalone run's guard: the heartbeat and its phase watchdog (arbor.host 2.4) and SIGTERM's handler (2.8), as a
    # host's run has them (Run.start, below).
    if session_dir and not component.is_component(campaign):
        held["standalone"] = component.Standalone(campaign.config, session_dir).start()
    # What this campaign optimizes, for a host to check before it trusts the run (arbor/objective.py).
    if session_dir:
        try:
            told = _objective.record(campaign, session_dir)
            if told["source"] != "pack":
                print(
                    f'[arbor] Objective: {told["metric"]} ({told["direction"]}), asked as "{told["asked"]}", '
                    f"in place of the pack's {told['pack_metric']}",
                    file=sys.stderr,
                    flush=True,
                )
        except OSError as exc:
            print(f"[arbor] could not write {_objective.FILE}: {exc}", file=sys.stderr, flush=True)
        # The host this start ran on, and how it was tuned: an A/B only attributes its delta to the
        # code under test if both readings were taken on a machine in the same state, and a de-tuned
        # one reads as a code regression (arbor/measure/host_platform.py). Recorded, and said; never refused.
        from arbor.measure import host_platform as _platform

        try:
            plat = _platform.record(
                session_dir,
                config=campaign.config,
                role=("worker" if hasattr(args, "order") else _RUN_COMMAND if hasattr(args, "split") else "master"),
            )
            print(f"[arbor] {_platform.summary(plat)}", file=sys.stderr, flush=True)
            if plat.get("gpu", {}).get("status") == "ok":
                print(f"[arbor] {_platform.gpu_summary(plat['gpu'])}", file=sys.stderr, flush=True)
            for complaint in plat.get("wanted") or []:
                print(
                    f"[arbor] WARNING: the host is not tuned as a benchmark wants: {complaint}",
                    file=sys.stderr,
                    flush=True,
                )
        except OSError as exc:
            print(f"[arbor] could not write {_platform.FILE}: {exc}", file=sys.stderr, flush=True)
        # How this start was asked for: its parameters, and which came from a payload (arbor/cli/payload.py).
        from arbor.cli import payload as _payload

        try:
            _payload.record(
                session_dir,
                args,
                "worker" if hasattr(args, "order") else _RUN_COMMAND if hasattr(args, "split") else "master",
                launch=launch,
            )
        except OSError as exc:
            print(f"[arbor] could not write {_payload.RECORD}: {exc}", file=sys.stderr, flush=True)
    return None


def _start_trees(start: Start) -> int | None:
    """The other editable trees tracked; then a rolling chain's lease, or the flag KEEPs put into the container."""
    campaign, session_dir = start.campaign, start.session_dir
    # The other editable trees (AITER) become git trees with a baseline, at every start, so each
    # iteration commits and reverts them with the workspace (arbor/execute/trees.py).
    if not component.server_on_host(campaign) and campaign.config.get("docker_container"):
        from arbor.execute import trees as _trees

        try:
            # A run stopped on a submodule's content keeps its record of the submodules: a fresh look would take
            # that content for the image's own (``clear_uncarried`` reads the record at this start).
            from arbor import outcome as _oc

            stopped_on = (component.aborted_cause(session_dir) or (None, None))[0] == _oc.CHANGE_UNCARRIED
            for tree, base in _trees.ensure(
                campaign.config["docker_container"], campaign.config, session_dir, hold_submodules=stopped_on
            ).items():
                print(f"[arbor] Tracking {tree} from {base[:12]}", file=sys.stderr, flush=True)
        except (RuntimeError, OSError) as exc:
            print(
                f"[arbor] WARNING: the editable trees are not tracked ({exc}): a change there is not "
                f"committed or reverted with the iteration",
                file=sys.stderr,
                flush=True,
            )

    # Rolling chunks (arbor/cluster/handoff.py): the
    # launcher opts in with ARBOR_ROLL=1. The lease is taken before anything
    # writes the session, so two drivers never share one.
    roll = None
    if os.environ.get("ARBOR_ROLL") == "1":
        roll, rc = rolling_chain(campaign, session_dir)
        if rc is not None:
            return rc
    elif campaign.config.get("docker_container"):
        # Not rolling, the flag KEEPs still go into a fresh container, and each KEEP's are
        # mirrored below, or the first iteration in a fresh container runs without them.
        flag_keeps.restore_workspace_config(campaign.config, session_dir)
    start.roll = roll
    return None


def _start_review(start: Start) -> int | None:
    """The review gate on a fresh session: its wait, and what a rejection, a stop or a time bound ends."""
    args, held, campaign, session_dir = start.args, start.held, start.campaign, start.session_dir
    config_path, arbor_root = start.config_path, start.arbor_root
    # The review gate (arbor/cli/review.py): a fresh session waits here for a human's approval,
    # before cmd_init pins the validators or seeds the workspace and before any agent, server
    # or bench runs. Approved, the campaign is loaded again, so the reviewed files are the
    # ones that run. In component mode the host's clock, heartbeat and SIGTERM cover the wait.
    state_path = session_dir / "session.json"
    # Skill conflicts are recorded first, so the review document names them and a reviewer can
    # decide them in the same pause (arbor/lifecycle/conflicts.py); they are settled after the review.
    conflicts.check(campaign, arbor_root, session_dir)
    gate_on, gate_why = review.decision(campaign.config, args.review_gate)
    if not state_path.exists() and not gate_on and review.status(session_dir) != review.APPROVED:
        review.record_bypass(session_dir, gate_why)  # why it did not wait, for session.json
        print(f"[arbor] Review gate: {'the host reviews' if gate_why == 'host' else 'skipped'} ({gate_why})")
    if not state_path.exists() and gate_on and review.status(session_dir) != review.APPROVED:
        if component.is_component(campaign):
            held["comp"] = component.Run(campaign.config, session_dir)
            held["comp"].start(campaign.config.get("time_budget_minutes"))
        doc = review.request(campaign, config_path, arbor_root, session_dir)
        print(f"[arbor] Review gate: nothing has run; review {doc}")
        comp = held.get("comp")
        # The inbox while it waits (arbor/records/inbox.py): a review message decides it, a stop or a deadline acts.
        outcome = review.wait(
            session_dir,
            conflicts.Waiting(
                deadline=(lambda: _bound(comp, session_dir)[0]) if comp else None,
                margin=component.DEADLINE_MARGIN_S,
                on_poll=_while_waiting(campaign, config_path, arbor_root, session_dir, comp),
            ),
        )
        if outcome != review.APPROVED:
            # A rejection is heard by the campaign as it started: nothing of it is loaded again.
            _review_decided(campaign, config_path, arbor_root, session_dir)
            # A wait a host's time bound ended: the deadline ends the campaign; this job's hand-off time hands the
            # wait over, and the host's next job goes on waiting.
            timed = component.HANDED_OFF if _bound(comp, session_dir)[1] == component.HANDOFF else _DEADLINE_REASON
            reason = {review.REJECTED: "review_rejected", "stop": _DONE_REASON}.get(outcome, timed)
            detail = review.outcome_detail(session_dir, outcome)
            print(f"[arbor] Review gate: {reason} ({detail}) — exiting before anything ran.")
            return _early_end(component.guard_of(held), session_dir, reason, detail)
        start.reviewed = True
    elif not state_path.exists():
        _review_decided(campaign, config_path, arbor_root, session_dir)  # decided before this start
    start.state_path = state_path
    return None


def _start_reviewed(start: Start) -> int | None:
    """After an approval in this start: the reviewed campaign loaded again, held to a start's checks and told."""
    if not start.reviewed:
        return None
    args, held, session_dir = start.args, start.held, start.session_dir
    config_path, arbor_root = start.config_path, start.arbor_root
    comp = held.get("comp")
    approved = review.load(session_dir) or {}
    print(
        f"[arbor] Review gate: approved by {approved.get('by')}"
        + (f" ({approved.get('note')})" if approved.get("note") else "")
        + f"; {len(approved.get('changed') or [])} file(s) changed since the request"
    )
    try:
        campaign = load_campaign(config_path, arbor_root)
    except (*component.UNLOADABLE, yaml.YAMLError) as exc:
        return component.refuse_unloadable(config_path, exc)
    refused = component.refusals(campaign.config, os.environ, session_dir)
    from arbor import plugins

    refused += [r for r in plugins.refusals(campaign.config) if r not in refused]  # a reviewed `plugins`
    # The approval is the reviewed campaign's to hear, once it is loaded and its plugins are checked: its
    # plugins, callbacks and trigger skills, not those of the files before the review. A plugin the
    # reviewer took out is told nothing, this event included (a campaign on a node showed it was told this one
    # when the event fired right after the wait). A campaign that did not load again journals the decision at
    # its next start ("decided before this start", below).
    _review_decided(campaign, config_path, arbor_root, session_dir)
    refused += [e for e in _pack_answers(campaign, args.allow_pack_results)[0] if e not in refused]
    if component.is_component(campaign):
        refused += [e for e in config_problems(campaign) if e not in refused]
    if refused:
        return component.refuse(refused, campaign.config, session_dir)
    if comp and component.is_component(campaign):
        comp.config = campaign.config  # a reviewed component block
    elif comp:
        comp.close()  # reviewed out of component mode
        held.pop("comp", None)
        held["standalone"] = component.Standalone(campaign.config, session_dir).start()  # in place of the host's
    start.campaign = campaign
    return None
