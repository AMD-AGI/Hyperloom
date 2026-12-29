# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The master's side of a session: the setup, what each pass must clear, a round's end, and the campaign's end.

A session is a master and its workers (``arbor/roles.py``). The master:

- **sets the campaign up** (``prepare``): the mode's refusals, the roll lease, the review gate, the skill
  conflicts, ``init``, the recorded baseline, the host's run and the root's accuracy;
- **clears each pass** (``before_pass``): STOP, an abort, the iteration and time limits, a pending round end, the
  target, a rolling chunk's switch, a host's dossier pass whose map is set, and the host's deadline; then, with the
  map's directions all closed and time for one more iteration, arms a revisit of a NOT MEASURED change
  (``arbor/directions/revisit.py``);
- **ends a round** (``round_end``): its same-node A/B, booked (``arbor/launcher/rounds.py``);
- **ends the campaign** (``finish``): the ``end`` event and, under a host, the exit record.

The map's and the update round's own passes are iterations like a worker's: ``arbor/driver.py`` runs each pass under
the role ``roles.role_of`` gives it. This code moved from ``driver.py`` as it was.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
import yaml
from arbor import checkpoints, component, version
from arbor.launcher import rounds
from arbor.lifecycle import conflicts
from arbor.cli.iterate import _find_arbor_root, cmd_init
from arbor.pack import load_campaign
from arbor.pack.loader import PACK_RESULTS_CONCERNS, PACK_RESULTS_DIR, PACK_RESULTS_FLAG
from arbor.policy.claude_loop import _Asks, _run_claude
from arbor.state import CampaignState

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import os as os
import shlex as shlex
import traceback as traceback
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from dataclasses import replace as replace
from arbor import directions as directions
from arbor.records import inbox as inbox
from arbor import lifecycle as lifecycle
from arbor import rawline as rawline
from arbor.records import retraction as retraction
from arbor.cli import review as review
from arbor.directions import revisit as revisit
from arbor import roles as roles
from arbor import triggers as triggers
from arbor.execute import flag_keeps as flag_keeps
from arbor.master.baseline import _HOST as _HOST
from arbor.pack.loader import config_problems as config_problems
from arbor.policy.claude_loop import KNOWLEDGE_SKILL as KNOWLEDGE_SKILL
from arbor.master.clock import rebase_scale as rebase_scale

# Every name of every part, given back by an import: `arbor.master.<name>` is the part's own object.
from arbor.master.layout import (
    _DEADLINE_ATTR as _DEADLINE_ATTR,
    _DEADLINE_REASON as _DEADLINE_REASON,
    _RUN_COMMAND as _RUN_COMMAND,
    _MAXIMIZE as _MAXIMIZE,
    _MINIMIZE as _MINIMIZE,
    _ABORTED_FILE as _ABORTED_FILE,
    _MINUTE_S as _MINUTE_S,
    _MINUTE_S_FLOAT as _MINUTE_S_FLOAT,
    _BASH as _BASH,
    _BENCH_FAILED as _BENCH_FAILED,
    _GROUP_WRITE as _GROUP_WRITE,
    _EVENT_KIND as _EVENT_KIND,
    _UTF8 as _UTF8,
    _STAMP as _STAMP,
    _HANDOFF_OUTCOME as _HANDOFF_OUTCOME,
    _EXIT_OUTCOME as _EXIT_OUTCOME,
    _STOP_OUTCOME as _STOP_OUTCOME,
    _PENDING_OUTCOME as _PENDING_OUTCOME,
    _STEP_EXIT as _STEP_EXIT,
    _STEP_RUN as _STEP_RUN,
    _DONE_REASON as _DONE_REASON,
    _DEAL_OPTION as _DEAL_OPTION,
    CLOCK_FILE as CLOCK_FILE,
    BUDGET_SAID as BUDGET_SAID,
)
from arbor.master.clock import (
    _spent as _spent,
    _now as _now,
    _record_spent as _record_spent,
    TARGET_GAIN as TARGET_GAIN,
    _target_gain as _target_gain,
    _resolve_target as _resolve_target,
    _target_reached as _target_reached,
    _aborted_detail as _aborted_detail,
    _aborted_exit as _aborted_exit,
    _best_text as _best_text,
    _bound as _bound,
)
from arbor.master.accuracy import (
    UNSERVED_LOG as UNSERVED_LOG,
    _PROCESS_STARTED as _PROCESS_STARTED,
    _keep_unserved_log as _keep_unserved_log,
    _root_unserved as _root_unserved,
    _not_the_kept_tree as _not_the_kept_tree,
    _say_kept_reference as _say_kept_reference,
    _root_server as _root_server,
    _root_accuracy as _root_accuracy,
)
from arbor.master.baseline import (
    _map_set_at_start as _map_set_at_start,
    _as_mounted as _as_mounted,
    _container_bench as _container_bench,
    _stop_bench_inside as _stop_bench_inside,
    _measures_bar as _measures_bar,
    _lane_waits as _lane_waits,
    _RootBench as _RootBench,
    _RootReadings as _RootReadings,
    _root_bench as _root_bench,
    _stop_root_server as _stop_root_server,
    _on_the_roots_scale as _on_the_roots_scale,
    _root_screen as _root_screen,
    _root_start as _root_start,
    _say_layout_off as _say_layout_off,
    _say_root_unserved as _say_root_unserved,
    _say_screen_missed as _say_screen_missed,
    _say_no_screen as _say_no_screen,
    _add_screen as _add_screen,
    _say_root_failed as _say_root_failed,
    _held_guards as _held_guards,
    _good_runs as _good_runs,
    _guard_reads as _guard_reads,
    _root_into_state as _root_into_state,
    _say_root as _say_root,
    _root_baseline as _root_baseline,
    _number as _number,
    _json_or as _json_or,
    _measurement_env as _measurement_env,
    _run_bench_group as _run_bench_group,
    _mean_of as _mean_of,
    _seed_baseline as _seed_baseline,
)
from arbor.master.clearing import (
    _print_makeup as _print_makeup,
    _group_umask as _group_umask,
    _book_unfinished as _book_unfinished,
    clear_stuck_server as clear_stuck_server,
    clear_stuck_forge as clear_stuck_forge,
    clear_uncarried as clear_uncarried,
    _forge_runs as _forge_runs,
    recover_tree as recover_tree,
    Unfinished as Unfinished,
    _change_in_log as _change_in_log,
    _tree_after_booking as _tree_after_booking,
    book_without_verdict as book_without_verdict,
    _agent_model_line as _agent_model_line,
)
from arbor.master.session import (
    Session as Session,
    sync_knowledge as sync_knowledge,
    start_kb as start_kb,
    _cluster as _cluster,
    rolling_chain as rolling_chain,
    Start as Start,
)
from arbor.master.refusals import (
    _interface_warning as _interface_warning,
    _pack_answers as _pack_answers,
    _add_new as _add_new,
    _add_each as _add_each,
    _prompt_refusals as _prompt_refusals,
    _power_guard_warnings as _power_guard_warnings,
    _NO_MAP_TO_STOP_AT as _NO_MAP_TO_STOP_AT,
    _add_said as _add_said,
    _container_workspace as _container_workspace,
    _history_refusal as _history_refusal,
    _mount_refusal as _mount_refusal,
    start_refusals as start_refusals,
)
from arbor.master.starting import (
    _start_hold as _start_hold,
    _start_trees as _start_trees,
    _start_review as _start_review,
    _start_reviewed as _start_reviewed,
)
from arbor.master.passes import (
    _next_kind as _next_kind,
    _round_end as _round_end,
    Step as Step,
    _reload_measurement as _reload_measurement,
    _signed as _signed,
    _stop_by as _stop_by,
    _pause_by as _pause_by,
    _move_deadline as _move_deadline,
    _book_verdict as _book_verdict,
    _review_by as _review_by,
    _conflict_by as _conflict_by,
    _review_decided as _review_decided,
    _while_waiting as _while_waiting,
    _clear_by as _clear_by,
    _read_inbox as _read_inbox,
    _stop_asked as _stop_asked,
    _budget_stop as _budget_stop,
    _arm_revisit as _arm_revisit,
    before_pass as before_pass,
    _last_that_fit as _last_that_fit,
    round_end as round_end,
)
from arbor.master.ending import (
    END_FIELDS as END_FIELDS,
    end_event as end_event,
    _guard as _guard,
    _ended as _ended,
    _early_end as _early_end,
    handed_off as handed_off,
    hand_over as hand_over,
    finish as finish,
)

# The module's logger, made here by its name: the same one each part that logs makes.
_logger = logging.getLogger("arbor.master")


def _merge_turn(prompt: str, label: str, arbor_root, session_dir) -> str:
    """The turn that merges two skills in conflict, before any iteration: its metrics name the session
    (arbor/records/turn_metrics.py) and no iteration."""
    from arbor.records import turn_metrics

    with turn_metrics.metered(session_dir):
        return asyncio.run(
            _run_claude(
                prompt,
                arbor_root,
                allowed_tools=["Bash", "Read", "Edit"],
                label=label,
                asks=_Asks(skills=[], plugins=[]),
            )
        )


def _start_campaign(start: Start) -> int | None:
    """The campaign loaded, its warnings said, its refusals answered; then what it is made of."""
    args = start.args
    config_path = str(Path(args.config).resolve())
    arbor_root = str(_find_arbor_root(Path(config_path)))
    try:
        campaign = load_campaign(config_path, arbor_root)
    except (*component.UNLOADABLE, yaml.YAMLError) as exc:
        return component.refuse_unloadable(config_path, exc)
    session_dir = campaign.session_root
    _group_umask(session_dir)
    if args.allow_pack_results and (campaign.pack.pack_dir / PACK_RESULTS_DIR).is_dir():
        print(
            f"[arbor] WARNING: {PACK_RESULTS_FLAG}: keeping {campaign.pack.pack_dir / PACK_RESULTS_DIR}/ "
            f"inside the pack. {PACK_RESULTS_CONCERNS[0].upper()}{PACK_RESULTS_CONCERNS[1:]}.",
            file=sys.stderr,
            flush=True,
        )

    refused, warnings = start_refusals(campaign, session_dir, args.allow_pack_results)
    # A kernel lane (arbor/stretch/) runs where the worker's passes run in the master's session. A master that
    # deals its map has workers with sessions of their own, where a stretch's items would run without their gates.
    from arbor import stretch as _stretch

    _stretch.dealing(bool(getattr(args, _DEAL_OPTION, False)))
    dealt = _stretch.refusal(campaign, deals=bool(getattr(args, _DEAL_OPTION, False)))
    if dealt and dealt not in refused:
        refused.append(dealt)
    # A policy other than the loop is experimental and the one process's only (arbor/policy/__init__.py).
    from arbor import policy as _policies

    wrong_policy = _policies.refusal(campaign.config, deals=bool(getattr(args, _DEAL_OPTION, False)))
    if wrong_policy and wrong_policy not in refused:
        refused.append(wrong_policy)
    # The kernel lane's verdict, at every start: on (and who asked), off because nobody asked, or a pack's default
    # that does not reach a run which did not ask for one and cannot carry it out. And the plans no lane starts.
    lane_says, lane_warns = _stretch.says(campaign, session_dir)
    print(f"[arbor] {lane_says}", file=sys.stderr, flush=True)
    if lane_warns and lane_warns not in warnings:
        warnings.append(lane_warns)
    for warning in warnings:
        print(f"[arbor] WARNING: {warning}", file=sys.stderr, flush=True)
    if refused:
        return component.refuse(refused, campaign.config, session_dir)
    launch = _print_makeup(campaign, arbor_root, getattr(args, "review_gate", None))
    start.config_path, start.arbor_root, start.campaign = config_path, arbor_root, campaign
    start.session_dir, start.launch = session_dir, launch
    return None


def _start_conflicts(start: Start) -> int | None:
    """Skill conflicts settled, by a person or an agent's merge; then the knowledge the campaign searches."""
    args, held, campaign, session_dir = start.args, start.held, start.campaign, start.session_dir
    config_path, arbor_root = start.config_path, start.arbor_root
    # Skill conflicts (arbor/lifecycle/conflicts.py): two loaded skills that write the same thing, or say
    # they overlap. Standalone, a person decides each (one side, or an agent's merge); auto-merge
    # lets an agent merge them without a pause; under a host, nothing waits for a person. Under a
    # host, the run starts before a merge's agent turn, as before the review gate's wait, so the
    # host's clock, heartbeat and SIGTERM cover it.
    if (
        component.is_component(campaign)
        and held.get("comp") is None
        and conflicts.check(campaign, arbor_root, session_dir)
    ):
        held["comp"] = component.Run(campaign.config, session_dir)
        held["comp"].start(campaign.config.get("time_budget_minutes"))
    waiting = held.get("comp")
    outcome, reasons = conflicts.gate(
        campaign,
        arbor_root,
        session_dir,
        conflicts.Gate(
            cli=args.skill_conflicts,
            hosted=component.is_component(campaign),
            run_agent=lambda prompt, label: _merge_turn(prompt, label, arbor_root, session_dir),
            waiting=conflicts.Waiting(
                deadline=(lambda: _bound(waiting, session_dir)[0]) if waiting else None,
                margin=component.DEADLINE_MARGIN_S,
                on_poll=_while_waiting(campaign, config_path, arbor_root, session_dir, waiting),
            ),
        ),
    )
    if outcome == "refuse":
        return component.refuse(reasons, campaign.config, session_dir)
    if outcome != "go":
        print(f"[arbor] Skill conflicts: {outcome} while a person was deciding — exiting before anything ran.")
        timed = component.HANDED_OFF if _bound(waiting, session_dir)[1] == component.HANDOFF else _DEADLINE_REASON
        reason = _DONE_REASON if outcome == _STOP_OUTCOME else timed
        return _early_end(component.guard_of(held), session_dir, reason, f"{outcome} while skill conflicts waited")

    sync_knowledge(campaign, arbor_root)
    start_kb(campaign)
    return None


def _start_state(start: Start) -> int | None:
    """The session's first state, or a session that changes hands; then this container's kept point."""
    held, campaign, config_path = start.held, start.campaign, start.config_path
    session_dir, state_path = start.session_dir, start.state_path
    # Auto-init if no session.json
    if not state_path.exists():
        print("[arbor] No session.json — initializing campaign.")
        init_ns = argparse.Namespace(config=config_path)
        cmd_init(init_ns)
    elif CampaignState.load(state_path).mode != campaign.mode:
        # A session from before modes, which recorded none, keeps the mode that resumes it from now on. One
        # whose recorded mode differs changes hands (component.may_change_hands; any other was refused above):
        # the campaign owned its KEEPs before and owns them after, and the session says who runs it now.
        state = CampaignState.load(state_path)
        if state.mode in component.MODES:
            held["changed_from"] = state.mode
            took = (
                f"a host ({component.block(campaign.config).get('host') or 'unnamed'}) takes it over; its "
                "time is the host's deadline from here"
                if component.is_component(campaign)
                else "a standalone run takes it over; its time budget counts from this start"
            )
            print(
                f"[arbor] This session changes hands: it was last run in {state.mode} mode, and {took}. The "
                "campaign owns its KEEPs before and after; the map, the kept tree and a pending round end "
                "carry over."
            )
        state.mode = campaign.mode
        state.save(state_path)
    # The kept point a REVERT or a NOT MEASURED iteration goes back to (arbor/execute/kept.py): this container's
    # record, or the tree as it stands at this start, after the seed commit and any restored KEEP.
    if campaign.config.get("docker_container") and campaign.config.get("workspace_root"):
        from arbor.execute import kept as _kept

        try:
            _kept.ensure(campaign.config["docker_container"], campaign.config, session_dir)
        except _kept.Foreign as exc:  # a new container whose tree is not the kept one: found once it was committed
            return component.refuse([str(exc)], campaign.config, session_dir)
        except Exception as exc:  # without it, a REVERT reverts its own commit, as before
            _logger.debug("no kept point was recorded at the start", exc_info=True)
            print(f"[arbor] WARNING: no kept point recorded ({exc})", file=sys.stderr, flush=True)
    return None


def _start_clock(start: Start) -> int | None:
    """The clock, the target and a seeded baseline; under a host, the run with its deadline."""
    args, held, campaign = start.args, start.held, start.campaign
    session_dir, state_path = start.session_dir, start.state_path
    # A run split into commands (arbor run --split processes, a worker's order) keeps its first start, so a time
    # budget bounds the whole run, not each command. A resumed standalone session keeps what it already spent
    # (<session>/clock.json, written at every iteration's start): the budget bounds the session, not each launch.
    started = getattr(args, "started", None)
    spent = 0.0 if started or component.is_component(campaign) else _spent(session_dir)
    start_time = started or (time.time() - spent)
    if spent:
        print(f"[arbor] Resumed: {spent / _MINUTE_S:.0f} min of the time budget already spent ({CLOCK_FILE})")
    _agent_model_line(campaign.config)
    metric_name = campaign.pack.objective.get("metric", "")
    config_target = _resolve_target(campaign.config.get("target"), metric_name)
    _seed_baseline(state_path, campaign, campaign.pack.objective.get("direction", _MAXIMIZE))
    direction = campaign.pack.objective.get("direction", _MAXIMIZE)
    time_budget = campaign.config.get("time_budget_minutes")
    unit = campaign.pack.objective.get("unit", "")

    # Component mode: the host's deadline is the clock (component.json keeps the first
    # launch's, so a resume does not restart it), and time_budget_minutes is not read.
    comp = held.get("comp")  # started already when the review gate waited
    if component.is_component(campaign):
        if comp is None:
            standalone = held.pop("standalone", None)
            if standalone is not None:
                standalone.close()  # reviewed into component mode: the host's run takes over
            comp = held["comp"] = component.Run(campaign.config, session_dir)
            comp.start(time_budget)  # the deadline, the heartbeat, the SIGTERM handler
        time_budget = None
    start.start_time, start.metric_name, start.config_target = start_time, metric_name, config_target
    start.direction, start.time_budget, start.unit, start.comp = direction, time_budget, unit, comp
    return None


def _start_clearings(start: Start) -> int | None:
    """What a stopped run left, cleared where its cause is gone."""
    campaign, session_dir, state_path = start.campaign, start.session_dir, start.state_path
    # A run resumed after it stopped because its model could not be reached (`unreachable`: exit 3 under a host; a
    # standalone run exits 0, its exit record saying resumable): that ABORTED.md goes aside and the not-measured streak
    # starts again, or the run would end at once, or after one more failure. In both modes since arbor.host 2.3.
    moved = component.clear_unreachable(session_dir)
    if moved:
        st = CampaignState.load(state_path)
        st.invalid_streak = 0
        st.save(state_path)
        print(
            f"[arbor] Resumed after the model could not be reached: ABORTED.md is now "
            f"{moved}, and the not-measured streak starts again"
        )
    # A run that a moved validator ended, started again with every pinned file as it was pinned (a person restored
    # it): the stop is over, as after `arbor repin`. One still moved keeps the stop, and the run ends again at once.
    from arbor.cli import repin as _repin

    restored = _repin.clear_restored(session_dir, campaign.config.get("docker_container", ""))
    if restored:
        print(f"[arbor] Every pinned validator matches again: ABORTED.md is now {restored}, and the run goes on")
    # A run that ended on a server of its own that did not stop, started again after a person cleared it.
    cleared = clear_stuck_server(campaign, session_dir)
    if cleared:
        print(
            f"[arbor] No server of Arbor's runs and the cards are free: ABORTED.md is now {cleared}, and the run "
            f"goes on"
        )
    # The same for a kernel lane's forge that did not stop.
    cleared = clear_stuck_forge(campaign, session_dir)
    if cleared:
        print(
            f"[arbor] No forge of this session runs and the cards are free: ABORTED.md is now {cleared}, and the "
            f"run goes on"
        )
    # And for a run that ended on content a turn left in a submodule of an editable tree.
    cleared = clear_uncarried(campaign, session_dir)
    if cleared:
        print(
            f"[arbor] No submodule holds other content than Arbor recorded: ABORTED.md is now {cleared}, and the "
            f"run goes on"
        )
    # A run that stopped because of its node (the kept tree did not serve there, or its cards were held), started
    # again on another one: the stop is that node's, and the run goes on here. On the same node it ends again.
    from arbor.execute import trees as _node_trees

    elsewhere = component.clear_other_node(
        session_dir, _node_trees.node_id(campaign.config.get("docker_container", ""))
    )
    if elsewhere:
        st = CampaignState.load(state_path)
        st.invalid_streak = 0
        st.save(state_path)
        print(
            f"[arbor] This is another node than the one the run stopped on: ABORTED.md is now {elsewhere}, and "
            f"the not-measured streak starts again"
        )
    return None


def _start_root(start: Start) -> int | None:
    """The root measured at the start, where no map pass will measure it."""
    held, campaign, comp = start.held, start.campaign, start.comp
    session_dir, state_path = start.session_dir, start.state_path
    if component.is_component(campaign):
        _root_baseline(campaign, state_path, comp, session_dir)
        _root_accuracy(campaign, state_path, comp, changed_from=held.get("changed_from"))
    elif _map_set_at_start(session_dir) or _measures_bar(campaign):
        # Standalone with a measured bar (arbor/measure/noise.py): its screens are the root's. Or with its map already set (a lane seeded by `arbor.stages seed`, or a map handed in): no map pass
        # will measure the root, so measure it here as a host's run does, or the first served iteration becomes the
        # bar with nothing to compare it to.
        _root_baseline(campaign, state_path, comp, session_dir)
    return None


def _start_lines(start: Start) -> int | None:
    """The campaign's own lines at the top of its log: what it is, its target, its round ends, how to stop it."""
    campaign, session_dir, state_path, comp = start.campaign, start.session_dir, start.state_path, start.comp
    metric_name, config_target = start.metric_name, start.config_target
    direction, time_budget, unit = start.direction, start.time_budget, start.unit
    print(f"[arbor] Campaign: {campaign.identity}")
    print(f"[arbor] Session dir: {session_dir}")
    print(f"[arbor] Metric: {campaign.pack.objective.get('metric')} ({direction}) {unit}")
    round_target = rounds.target(session_dir, metric_name)
    if comp and component.host_gates(campaign) and (round_target is not None or config_target is not None):
        print(
            f"[arbor] Target: {round_target if round_target is not None else config_target} {unit}, "
            f"not read in component mode: the host gates and merges"
        )
    elif round_target is not None:
        print(f"[arbor] Target: {round_target} {unit} (set by the last round-end A/B; the config's is {config_target})")
    elif config_target is not None:
        print(f"[arbor] Target: {config_target} {unit}")
    elif _target_gain(campaign.config.get("target")) is not None:
        gain = _target_gain(campaign.config.get("target"))
        gained = _resolve_target(
            campaign.config.get("target"), metric_name, CampaignState.load(state_path).baseline, direction
        )
        how = f"the baseline {'lowered' if direction == _MINIMIZE else 'raised'} by {gain:g} %"
        # The number first, where there is one: a reader of this line takes what follows "Target: " for it.
        print(
            f"[arbor] Target: {gained:.6g} {unit} ({how})"
            if gained is not None
            else f"[arbor] Target: {how}, a number once the baseline is measured"
        )
    if rounds.hook(campaign):
        print(
            "[arbor] Round ends: a reached target or an explored map runs a same-node A/B, "
            "then the next round (arbor/launcher/rounds.py)"
            + (
                f": Arbor's own. A closed map takes one more reading of the kept tree, about "
                f"{rounds.ab_minutes(campaign, 'map'):.0f} min; a reached target the full A/B, about "
                f'{rounds.ab_minutes(campaign, "target"):.0f} min ("round_ab": false in the config turns both '
                'off, "full" asks for the A/B at both)'
                if rounds.is_builtin(campaign)
                else ""
            )
        )
    if time_budget is not None:
        print(f"[arbor] Time budget: {time_budget} min")
    print(f"[arbor] Stop: touch {session_dir}/STOP")
    print(f"[arbor] Pause: python3 -m arbor pause --session {session_dir}")
    print()
    return None


def _start_session(start: Start) -> int | None:
    """Unfinished work booked and the tree recovered; then the ``Session``, and its first event."""
    args, held, campaign, roll, comp = start.args, start.held, start.campaign, start.roll, start.comp
    config_path, arbor_root = start.config_path, start.arbor_root
    session_dir, state_path, start_time = start.session_dir, start.state_path, start.start_time
    metric_name, config_target = start.metric_name, start.config_target
    direction, time_budget, unit = start.direction, start.time_budget, start.unit
    # The session lock is held since the start (above): an iteration the last driver left without its verdict is booked.
    _book_unfinished(campaign, session_dir, state_path)
    recover_tree(campaign, session_dir, state_path)
    paused = session_dir / checkpoints.PAUSED
    if paused.is_file() and state_path.exists():
        try:
            rec = json.loads(paused.read_text(encoding=_UTF8))
            print(
                f"[arbor] Resuming a session paused after iteration {rec.get('iteration')} "
                f"(checkpoint {rec.get('checkpoint') or 'not written'}; {paused})"
            )
        except (OSError, ValueError):  # a record that does not read says nothing; the session resumes
            pass

    exit_reason, exit_detail = _DONE_REASON, ""
    s = Session(
        args=args,
        held=held,
        config_path=config_path,
        arbor_root=arbor_root,
        campaign=campaign,
        session_dir=session_dir,
        state_path=state_path,
        roll=roll,
        comp=comp,
        start_time=start_time,
        metric_name=metric_name,
        config_target=config_target,
        direction=direction,
        time_budget=time_budget,
        unit=unit,
        exit_reason=exit_reason,
        exit_detail=exit_detail,
    )
    held["session"] = s  # a SIGTERM from here on fires `end` too (arbor/driver.py)
    # Which Arbor this start runs, and the contract it speaks; under a host, the one the host said it speaks, and the
    # warning when this Arbor does not serve it (``start_refusals`` printed it).
    from arbor import interface

    spoken = component.block(campaign.config).get("interface") if component.is_component(campaign) else None
    said = _interface_warning(campaign)
    s.changed_from = held.get("changed_from")
    s.fire(
        "session_start",
        mode=campaign.mode,
        arbor=version.provenance(),
        interface=interface.ID,
        **({"changed_from": s.changed_from} if s.changed_from else {}),
        **({"host_interface": str(spoken)} if spoken is not None else {}),
        **({"interface_warning": said} if said else {}),
    )
    start.session = s
    return None


#: The start's stages, in the order they run. A stage takes the ``Start`` and answers an exit code when the run
#: ends there (a refusal, the review, a conflict, a lease another driver holds; the code may be 0), else None.
START = (
    _start_campaign,
    _start_hold,
    _start_trees,
    _start_review,
    _start_reviewed,
    _start_conflicts,
    _start_state,
    _start_clock,
    _start_clearings,
    _start_root,
    _start_lines,
    _start_session,
)


def prepare(args: argparse.Namespace, held: dict) -> Session | int:
    """The setup before the loop; an exit code when the run ends before it (a refusal, the review, a conflict)."""
    start = Start(args, held)
    for stage in START:
        code = stage(start)
        if code is not None:
            return code
    return start.session


def session_of(config_path: str) -> Path:
    """The session a config runs in, without setting anything up."""
    config_path = str(Path(config_path).resolve())
    return load_campaign(config_path, str(_find_arbor_root(Path(config_path)))).session_root
