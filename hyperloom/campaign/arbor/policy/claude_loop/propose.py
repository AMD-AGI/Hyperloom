# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the iteration's first stages: its set-up, Step 1, the prompt and the proposing turn.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from arbor import chapters, checkpoints, component, frameworks, lifecycle
from arbor import outcome as oc
from arbor.lifecycle import owed as _owed
from arbor.records import turn_metrics as _turn_metrics
from arbor.pack import load_campaign, render_program
from arbor.state import CampaignState

from arbor.policy.claude_loop.values import (
    _AGENT,
    _AT_PROPOSE,
    _CHECKOUT,
    _CLEAN,
    _CLEAN_UNTRACKED,
    _DEFAULT_PORT,
    _GRACEFUL_STOP_S,
    _MINUTE_WHOLE_S,
    _NOT_KNOWN,
    _PROBE,
    _REPLACE,
    _RESET,
    _SESSION_FILE,
    _TOOL_BASH,
    _TOOL_EDIT,
    _TOOL_READ,
)
from arbor.policy.claude_loop.shapes import (
    _Asks,
    _Begun,
    _Edited,
    _Iter,
    _Owes,
    _Pass,
    _Prompted,
    _Said,
    _Turn,
)
from arbor.policy.claude_loop.prompts import _build_agent_prompt, _not_asked, _pick_lines, _work_named
from arbor.policy.claude_loop.replies import _extract_change, _extract_class
from arbor.policy.claude_loop.owed import _turn_owes
from arbor.policy.claude_loop.turn import (
    _agent_symptom,
    _new_turn_models,
    _report_agent_tmp_health,
    _run_claude,
    _turn_dirs,
    _waits_into,
)
from arbor.policy.claude_loop.bench import _bench_pattern, _set_aside_earlier_attempt
from arbor.policy.claude_loop.bounds import (
    TURNS_ENDED,
    _cut_by,
    _run_phase,
    _said_last,
    _turn_bound_says,
    _turn_goes_on,
    _turns_within,
)
from arbor.policy.claude_loop.server import HELD_GB, _stop_server
from arbor.policy.claude_loop.booking import _outcome, _settle
from arbor.policy.claude_loop.evidence import _fold_agent_commits, _turn_start, _update_graphs
from arbor.policy.claude_loop.forge import _forge_step

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


# ── Main iteration ──────────────────────────────────────────────────────────


def _iter_sweeps(config: dict, container: str, session_dir_p: Path) -> None:
    """What a turn's sweep stops and what it leaves, named for this iteration (arbor/execute/turns.py): the container
    whose own processes a turn's end stops; Arbor's own server and the pack's bench, which it leaves; and no detached
    bench yet. What the container held before any turn of the session ran in it is noted once
    (arbor/measure/company.py)."""
    # Standalone in a container: what a turn starts there is stopped when it ends (arbor/execute/turns.py).
    from arbor.execute import turns as _turns
    from arbor.execute.workspace import HOST as _HOST

    _turns.CONTAINER = container if container and container != _HOST and not component.server_on_host(config) else None
    # Arbor's own server, which the bench turn leaves running when it ends (turns.SPARES_SERVER).
    _turns.SERVER_GROUP_FILE = (
        component.server_paths(component.session_root(config))[0] if component.server_on_host(config) else None
    )
    _turns.SERVER_PATTERN = frameworks.get(config).server_pattern or None
    # The pack's bench inside the container, which the bench turn's sweep leaves to the harness (turns.BENCH_PATTERN).
    _turns.BENCH_PATTERN = _bench_pattern(config.get("bench_script")) if _turns.CONTAINER else None
    # What the container holds before any turn of this session ran in it, once: what appears after is the
    # campaign's own, which must not run beside a bench (arbor/measure/company.py).
    from arbor.measure import company as _company

    _company.note_base(session_dir_p, _turns.CONTAINER)
    _turns.BENCH_PID_FILE = None


def _iter_workspace_ready(config: dict, container: str, workspace: str) -> None:
    """The workspace made ready before the agent or the bench can see it: arbor/config.json seeded again where a
    revert took it, and each module link whose target this container lacks left to its JIT. A step that fails is
    said, and the iteration starts all the same."""
    # arbor/config.json can be deleted by a revert (see ensure_workspace_config).
    # Without it the server runs on defaults and the measurement is silently
    # non-comparable, so re-seed BEFORE the agent or the bench can observe it.
    if container and workspace:
        try:
            from arbor.execute.workspace import (
                ensure_git_excludes,
                ensure_workspace_config,
            )

            if ensure_git_excludes(container, workspace):
                print("[arbor] added __pycache__/*.pyc to .git/info/exclude", file=sys.stderr, flush=True)
            if ensure_workspace_config(
                container,
                workspace,
                component.seed_env(config),
                config.get("server_flags", ""),
            ):
                print(
                    "[arbor] arbor/config.json was missing — re-seeded from the campaign config",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as e:  # the iteration starts all the same, and the line says what was not verified
            _logger.debug("arbor/config.json was not verified before the iteration", exc_info=True)
            print(f"[arbor] could not verify arbor/config.json: {e}", file=sys.stderr, flush=True)
        # A module link whose target this container lacks is rebuilt by its JIT over the
        # link; git must never commit that binary (arbor/execute/outside.py).
        try:
            from arbor.execute import outside as _outside

            marked = _outside.prepare(container, workspace, config)
            if marked:
                print(
                    f"[arbor] outside the tree: {len(marked)} module link(s) left to their "
                    f"JIT to rebuild; git skips them",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as e:  # the iteration starts all the same, and the warning says what can follow
            _logger.debug("the module links were not prepared", exc_info=True)
            print(
                f"[arbor] WARNING: module links not prepared: {e} — a rebuilt module can enter the next commit",
                file=sys.stderr,
                flush=True,
            )


def _iter_set_up(config_path: str, arbor_root: str, session_dir: str, iteration: int) -> tuple[_Iter, _Pass]:
    """What ``run_iteration`` sets up once, before its first Step: the session's state and the campaign loaded, the
    turns' sweeps told what is the campaign's (``_iter_sweeps``), the iteration's directory made, with an earlier
    attempt's files set aside, its start read from both clocks, the workspace made ready
    (``_iter_workspace_ready``), its scope captured and said, and the cards the config leases read. The value the
    stages share (``_Iter``), and the pass as first made: its state is the one loaded here, of which Step 1 reads
    the tier before it loads the state again."""
    session_dir_p = Path(session_dir)
    state = CampaignState.load(session_dir_p / _SESSION_FILE)
    campaign = load_campaign(config_path, arbor_root)
    config = campaign.config
    container = config.get("docker_container", "")
    workspace = config.get("workspace_root", "")
    port = config.get("port", _DEFAULT_PORT)
    # The iteration at hand, for the functions that book it; made again where ``state`` is loaded again (Step 1).
    at = _Pass(state, config, container, session_dir_p, iteration)
    _iter_sweeps(config, container, session_dir_p)

    iter_dir = session_dir_p / f"iter_{iteration}"
    _set_aside_earlier_attempt(session_dir_p, iter_dir, iteration)  # its stop reaches the container by the above
    iter_dir.mkdir(parents=True, exist_ok=True)

    # Anchors the out-of-tree artifact scan: anything the agent writes into the
    # pack's eval/ or knowledge/ dirs from here on belongs to this iteration.
    iter_start_ts = time.time()
    iter_start_mono = time.monotonic()  # the row's wall time, by a clock that does not step (arbor/state.py)
    _iter_workspace_ready(config, container, workspace)

    # The image and operating point this iteration measures at, for its row and its
    # dead ends (arbor/measure/scope.py). Read once the workspace config is in place.
    from arbor.measure import scope as _scope

    scope = _scope.capture(config, iter_dir)
    print(f"[arbor] Scope: {_scope.describe(scope) or _NOT_KNOWN}", file=sys.stderr, flush=True)
    gpu_ids = component.gpu_list(config.get("gpu_ids"))
    return _Iter(
        config_path=config_path,
        arbor_root=arbor_root,
        session_dir=session_dir,
        iteration=iteration,
        session_dir_p=session_dir_p,
        campaign=campaign,
        config=config,
        container=container,
        workspace=workspace,
        port=port,
        iter_dir=iter_dir,
        iter_start_ts=iter_start_ts,
        iter_start_mono=iter_start_mono,
        scope=scope,
        gpu_ids=gpu_ids,
    ), at


def _iter_cleanup(it: _Iter) -> None:
    """Step 0, the zombie cleanup: on this host, the server this harness launched last iteration is stopped by its
    PID file; in a container, a server that still holds memory on the campaign's cards is stopped. A cleanup that
    fails is said, and the launch's own checks decide."""
    from arbor.execute.watch import gpu_vram_used

    config, container, gpu_ids = it.config, it.container, it.gpu_ids
    try:
        if component.server_on_host(config):
            # No VRAM reading and no stop for memory: the cards and what holds memory on
            # them are the host's. The server this harness launched last iteration, if
            # it still runs, is ours: stopped by its PID file.
            _stop_server(config, container, gpu_ids)
        elif gpu_ids:
            vram = gpu_vram_used(gpu_ids)
            if any(gb >= HELD_GB for gb in vram.values()):
                print(f"[arbor] VRAM held on our GPUs {vram} — stopping server", file=sys.stderr, flush=True)
                _stop_server(config, container, gpu_ids, graceful_wait=_GRACEFUL_STOP_S, vram_check_timeout=60)
            else:
                print(f"[arbor] GPUs clean {vram}", file=sys.stderr, flush=True)
    except Exception as e:  # a cleanup that fails is said; the launch's own checks decide
        _logger.debug("the cleanup before the iteration failed", exc_info=True)
        print(f"[arbor] pre-iteration cleanup: {e}", file=sys.stderr, flush=True)


def _iter_no_turn(it: _Iter) -> dict | None:
    """The three ends of an iteration that ``cmd_begin`` left no agent to run in, each the iteration's result with
    nothing booked: the map stopped the campaign, a round end is pending, or the host's share is worked out. None
    where the agent runs."""
    session_dir_p, config, iteration = it.session_dir_p, it.config, it.iteration
    # The map stopped the campaign in cmd_begin (arbor/directions/): no agent
    # runs, and the driver's STOP check ends the loop.
    if (session_dir_p / "STOP").exists():
        print(
            f"[arbor] STOP written before the agent ran -- not running iteration {iteration}",
            file=sys.stderr,
            flush=True,
        )
        return {
            "iteration": iteration,
            "decision": "STOPPED",
            "metric": None,
            "change": (session_dir_p / "STOP").read_text(errors=_REPLACE).strip()[:200],
        }
    # The map ended its round in cmd_begin (arbor/launcher/rounds.py): no agent runs, and the
    # driver runs the round-end A/B before the next iteration. Under a host that gates
    # and merges there are no round ends, so one left pending is not waited on.
    from arbor.launcher import rounds as _rounds

    if _rounds.pending(session_dir_p) and not component.host_gates(config):
        print(f"[arbor] a round end is pending -- not running iteration {iteration}", file=sys.stderr, flush=True)
        return {
            "iteration": iteration,
            "decision": "ROUND_END",
            "metric": None,
            "change": (_rounds.pending(session_dir_p) or {}).get("detail", ""),
        }
    from arbor import directions as _directions

    if _directions.hands_back(_directions.load(session_dir_p)[0]):
        print(
            f"[arbor] the host's share is worked out -- not running iteration {iteration}: the worker hands it back",
            file=sys.stderr,
            flush=True,
        )
        return {
            "iteration": iteration,
            "decision": "HANDED_BACK",
            "metric": None,
            "change": "every direction of the host's share is closed",
        }
    return None


def _iter_begin(it: _Iter, at: _Pass) -> _Begun | dict:
    """Step 1, the escalation and the program: ``cmd_begin`` run with what it prints swallowed, the state loaded
    again and the pass made again with it, this iteration's notes begun on that state, and the program rendered.
    ``at``: the pass as first made (``_iter_set_up``), whose state is read for the tier ``cmd_begin`` is told and
    for the escalation it applied. What Step 1 leaves (``_Begun``); where no agent runs (``_iter_no_turn``), the
    iteration's result: it ends there."""
    from arbor.cli.iterate import cmd_begin
    import argparse
    from arbor import directions as _directions

    config_path, arbor_root, session_dir, iteration = it.config_path, it.arbor_root, it.session_dir, it.iteration
    session_dir_p, campaign, container, scope = it.session_dir_p, it.campaign, it.container, it.scope
    iter_start_ts, iter_start_mono = it.iter_start_ts, it.iter_start_mono
    state = at.state
    import io as _io

    begin_ns = argparse.Namespace(
        config=config_path,
        session_dir=session_dir,
        iter=iteration,
        branch_id=None,
        tier=state.tier,
        hypothesis=None,
    )
    _saved_stdout = sys.stdout
    sys.stdout = _io.StringIO()
    try:
        cmd_begin(begin_ns)
    finally:
        sys.stdout = _saved_stdout

    pre_begin_state = state
    state = CampaignState.load(session_dir_p / _SESSION_FILE)
    at = replace(at, state=state)  # the pass holds the state this iteration writes to from here on
    state.iteration_started = iter_start_ts  # the row this iteration records carries its wall time
    state.iteration_started_mono = iter_start_mono
    state.iteration_notes = {"scope": scope}  # and only this iteration's notes
    from arbor.execute import trees as _node_trees

    state.node_at(_node_trees.node_id(container), iteration)  # what this node has shown about serving
    # What produced this iteration's verdict: the prompts' templates, the pack, the config and Arbor, as digests
    # (arbor/policy/prompts.py), so a verdict after a fork or a prompt change names the instructions it ran under.
    from arbor.policy import prompts as _prompts

    state.iteration_notes["provenance"] = _prompts.provenance(campaign, session_dir_p, arbor_root)
    # And the models its turns run on, filled in as they run (_run_claude_once): the row says what ran, pinned or not.
    state.iteration_notes["agent_models"] = _new_turn_models()
    # And what its turns wait for a model that is out of reach, added as they wait (``_run_claude``).
    _waits_into(state.iteration_notes)
    # And where what its turns spend is written (``metrics.jsonl``, arbor/records/turn_metrics.py).
    _turn_metrics.into(session_dir_p, iteration)
    ended = _iter_no_turn(it)
    if ended is not None:
        return ended
    map_doc = _directions.current(campaign, state)
    applied_escalation = state.tier if state.tier != pre_begin_state.tier else None
    program = render_program(campaign, state, arbor_root, escalation=applied_escalation, scope=scope)
    return _Begun(at, map_doc, program)


def _iter_revisit(it: _Iter, prompt: str, program: str) -> tuple[str, str] | dict:
    """A revisit's change put back into the trees (arbor/directions/revisit.py), where this iteration is one: the turn's prompt
    and the program, each with the revisit's brief in front (``(prompt, program)``), or as they were where the
    iteration is none. Where the change does not apply, the iteration's result: it is skipped, and nothing is
    booked."""
    config, container, workspace = it.config, it.container, it.workspace
    session_dir_p, iteration = it.session_dir_p, it.iteration
    if container and workspace:
        from arbor.directions import revisit as _revisit

        try:
            again = _revisit.apply(container, config, session_dir_p, iteration)
        except Exception as e:  # the entry is closed; the next pass arms another or ends the round
            _logger.debug("a revisit's change was not applied", exc_info=True)
            print(f"[arbor] revisit skipped: {e}", file=sys.stderr, flush=True)
            return {"iteration": iteration, "decision": "SKIPPED", "metric": None, "change": f"revisit: {e}"}
        if again:
            print(f"[arbor] revisit: {again.splitlines()[2][:200]}", file=sys.stderr, flush=True)
            prompt, program = f"{again}\n{prompt}", f"{again}\n{program}"
    return prompt, program


def _iter_prompt(it: _Iter, begun: _Begun) -> _Prompted | dict:
    """Step 2, before the turn: the chapter entered, where each repository stands read, the prompt built with the
    inbox's notes, each note delivered, a revisit's change put back (``_iter_revisit``), and the record of what the
    iteration's turns use begun. What the turn is prompted with and runs under (``_Prompted``). The iteration's
    result where it ends here: a node whose temporary directory cannot be written, and a revisit whose change does
    not apply."""
    config_path, arbor_root, iteration = it.config_path, it.arbor_root, it.iteration
    session_dir_p, campaign, config = it.session_dir_p, it.campaign, it.config
    container, workspace = it.container, it.workspace
    at, map_doc, program = begun.at, begun.map_doc, begun.program
    state = at.state
    # A node whose temporary directory cannot be written starts no agent. Three turns were once spent on one in
    # seventy seconds, each booked against the agent, and the run ended as the agent's, for good. It is the node's:
    # no turn is started, the iteration is booked so, and the run ends here to go on on another node.
    lost_tmp = _report_agent_tmp_health()
    if lost_tmp:
        reason = (
            f"this node's temporary directory cannot be written ({lost_tmp}): no agent can start here. The "
            f"same command goes on from the session on another node"
        )
        return _settle(
            _outcome(state, _AT_PROPOSE, oc.NODE_TMP, candidate=False),
            at,
            _Said(
                f"iteration {iteration} (the node's temporary directory is gone)",
                reason,
                claim_class=_PROBE,
                findings=[],
            ),
        )
    # The turn's chapter and its skills (arbor/lifecycle/__init__.py); entering a chapter is
    # journaled, the feed a host follows.
    chapter, turn_skills = lifecycle.turn_skills(campaign, state)
    if lifecycle.enter(session_dir_p, chapter, iteration, turn_skills):
        print(f"[arbor] Chapter {chapter}: the agent's skills {turn_skills or []}", file=sys.stderr, flush=True)
    _update_graphs(campaign, container, "before the agent's turn")
    # Where each repository stands now: a turn that commits by itself is folded back to here (step 3, and each
    # handler that discards the turn's change). It is read after everything of the harness that commits before the
    # turn: a commit the harness made between here and the fold would be folded into the iteration as the agent's.
    # Nothing between the two commits today (the inbox, the triggers and a revisit's patch do not).
    turn_start = _turn_start(container, workspace, config)
    print("[arbor] Running agent...", file=sys.stderr, flush=True)
    # The inbox's notes (arbor/records/inbox.py): in this prompt, then each answered applied.
    from arbor import triggers
    from arbor.records import inbox

    held_notes = inbox.notes(session_dir_p)
    # The proposing turn's context, made once: ``at`` holds the state loaded again after Step 1, and neither it nor
    # the state is bound again below.
    context = _Turn(campaign, at, arbor_root, map_doc)
    # The pick (arbor/records/decisions.py) is asked only of a turn that chooses its item among the map's open directions.
    named = _work_named(context, chapter)
    prompt = _build_agent_prompt(
        program, campaign, at, notes=inbox.note_block(held_notes), pick="" if named else _pick_lines()
    )
    not_asked = _not_asked(named, prompt)

    scene = lifecycle.Scene(campaign, session_dir_p, arbor_root, config_path)

    def _note_fire(event, at=None, budget_s=None, **kw):
        return triggers.fire(scene, event, iteration, budget_s=0, **kw)

    inbox.delivered(session_dir_p, held_notes, fire=_note_fire)
    # A revisit (arbor/directions/revisit.py): a NOT MEASURED change goes back into the trees, and the turn measures it as it is.
    revisited = _iter_revisit(it, prompt, program)
    if isinstance(revisited, dict):
        return revisited
    prompt, program = revisited
    plugins = lifecycle.plugin_paths(campaign, arbor_root, session_dir_p)
    # What the iteration's own turns use (arbor/records/usage.py): the skills, from their tool calls, and the knowledge
    # calls, from the search's log. On the row as ``used``, whatever its verdict.
    from arbor.records import usage as _usage

    uses = _usage.Turns(folders=_usage.folders_of(arbor_root, plugins))
    return _Prompted(
        context=context,
        chapter=chapter,
        turn_skills=turn_skills,
        turn_start=turn_start,
        prompt=prompt,
        program=program,
        not_asked=not_asked,
        scene=scene,
        plugins=plugins,
        uses=uses,
        note_fire=_note_fire,
    )


def _iter_note_used(at: _Pass, uses) -> None:
    """What the iteration's own turns used so far (arbor/records/usage.py ``note``), put on the iteration's row as ``used``,
    whatever its verdict. Asked again in the same iteration, the later answer stands."""
    from arbor.records import usage as _usage

    state, session_dir_p, iteration = at.state, at.session_dir_p, at.iteration
    used = _usage.note(uses.skills, session_dir_p, iteration)
    if used:
        state.iteration_notes[_usage.KEY] = used


def _iter_agent_turns(it: _Iter, prompted: _Prompted, chapter_owes: list[_Owes]):
    """The two ways the proposing phase runs a turn of the agent, as functions (``(_agent_turn, _chapter_turn)``):
    one agent turn in the agent phase, and a chapter's own turn, which is that turn with what it owes. Both run
    on what the turn was prompted with (``_Prompted``); what each of a chapter's own turns owes is added to
    ``chapter_owes``."""
    from arbor.records import inbox

    arbor_root, config, workspace = it.arbor_root, it.config, it.workspace
    session_dir_p, iteration = it.session_dir_p, it.iteration
    context, plugins, uses = prompted.context, prompted.plugins, prompted.uses
    not_asked, _note_fire = prompted.not_asked, prompted.note_fire
    state = context.at.state

    def _agent_turn(
        text: str, skills: list[str] | None, label: str, owes: _Owes | None = None, bound_s: float | None = None
    ) -> str:
        """One agent turn in the agent phase. ``bound_s``: the proposing turn's own bound (the config's
        ``agent_turn_minutes``), past which the harness ends the turn and the iteration goes on in the next
        (``_turns_within``); what a turn owes and uses is the iteration's, over all its turns, and the gate of a
        skill owed before the code is read starts afresh in each (``_Owes.next_turn``): a turn that goes on is cold."""
        uses.given(skills)

        def one(said: str):
            return _run_claude(
                said,
                arbor_root,
                allowed_tools=[_TOOL_BASH, _TOOL_READ, _TOOL_EDIT],
                label=label,
                asks=_Asks(
                    skills=skills,
                    plugins=plugins,
                    dirs=_turn_dirs(session_dir_p, workspace),
                    owed=owes,
                    uses=uses,
                    not_asked=not_asked if label == _AGENT else None,
                ),
            )

        if not bound_s:
            return _run_phase(one(text), _AGENT, config)
        since: list[dict] = []  # the notes that arrived after the iteration's first prompt, over all its turns

        def again(ended: int, seconds: float) -> str:
            try:
                fresh = inbox.notes(session_dir_p)
            except Exception as exc:  # a storage fault is not the agent's: the turn starts without
                _logger.debug("the inbox was not read as the next turn starts", exc_info=True)
                # The notes stay unanswered in the inbox, for the next prompt that can read them.
                print(
                    f"[arbor] {label}: the inbox could not be read as the iteration's next turn starts ({exc}): "
                    f"it starts without new notes, which stay unanswered for the next prompt",
                    file=sys.stderr,
                    flush=True,
                )
                fresh = []
            since.extend(fresh)
            state.iteration_notes[TURNS_ENDED] = ended
            if owes is not None:
                owes.next_turn()  # the next turn is cold: the ended turn's Skill call lets no read of it pass
            print(
                f"[arbor] {label}: the turn ran {seconds / _MINUTE_WHOLE_S:.0f} min, the config's agent_turn_minutes: the "
                f"harness ended it, and turn {ended + 1} of iteration {iteration} goes on from what it left"
                + (f", with {len(fresh)} new note(s) from the host" if fresh else ""),
                file=sys.stderr,
                flush=True,
            )
            head = _turn_goes_on(ended, seconds, _said_last(session_dir_p, iteration), inbox.note_block(since))
            inbox.delivered(session_dir_p, fresh, fire=_note_fire)
            return f"{head}\n{text}"

        return _run_phase(_turns_within(one, text, bound_s, again), _AGENT, config)

    def _chapter_turn(text: str, skills: list[str] | None, label: str) -> str:
        # A chapter's own turn owes the skills owed before the code is read (arbor/lifecycle/owed.py): the call that reads
        # it says so, so the turn's prompt (a skill's command line) stays as it is.
        mine = _turn_owes(context, skills, plugins, proposing=False)
        if mine is not None:
            chapter_owes.append(mine)
        return _agent_turn(text, skills, label, mine)

    return _agent_turn, _chapter_turn


def _iter_proposing_turn(prompted: _Prompted, forged: dict, agent_turn) -> tuple[_Owes | None, str]:
    """The proposing turn of the main agent, after the forge's step: what it owes (arbor/lifecycle/owed.py), said in its
    prompt beside what the forge left and the bound on one turn, and the turn itself (``agent_turn``). What the
    turn owes, None for nothing, and what it said (``(owes, agent_output)``)."""
    context, turn_skills, plugins, prompt = prompted.context, prompted.turn_skills, prompted.plugins, prompted.prompt
    config = context.at.config
    # A turn whose stage the forge did writes no kernel: it owes none of the lane's skills.
    owes = _turn_owes(context, turn_skills, plugins, forged=bool(forged.get("forged")))
    text = f"{prompt}\n\n{_owed.section(owes.entries)}" if owes else prompt
    if forged.get("block"):
        text = f"{text}\n\n{forged['block']}"
    # The config's bound on one turn (`agent_turn_minutes`): this turn's alone. The forge ran before it,
    # and the server's, the bench's and the critic's turns have their own caps and are never ended by it.
    # None on the other agent backend, whose turn cannot be ended: no bound, and no word of one in its prompt.
    turn_bound = component.agent_turn_seconds(config)
    if turn_bound:
        text = f"{text}\n\n{_turn_bound_says(turn_bound)}"
    return owes, agent_turn(text, turn_skills, _AGENT, owes, bound_s=turn_bound)


def _iter_turn(it: _Iter, prompted: _Prompted) -> _Edited | dict:
    """Step 2, the turn: a chapter's run skills each in a turn of its own, or else the forge's step and the
    proposing turn of the main agent (``_iter_proposing_turn``); then the change and the class the turn claims,
    read from what it said. What the turn left (``_Edited``). The iteration's result where it ends here: a forge
    that left nothing to judge, a turn that was cut, and an agent that did not run."""
    config, container, workspace = it.config, it.container, it.workspace
    session_dir_p, iteration = it.session_dir_p, it.iteration
    context, chapter, scene, program = prompted.context, prompted.chapter, prompted.scene, prompted.program
    uses, turn_start = prompted.uses, prompted.turn_start
    campaign, at, arbor_root, map_doc = context.campaign, context.at, context.arbor_root, context.map_doc
    state = at.state
    chapter_turn = False
    owes = None
    forged: dict = {}
    chapter_owes: list[_Owes] = []
    _agent_turn, _chapter_turn = _iter_agent_turns(it, prompted, chapter_owes)

    # The search's log says which chapter a call is made from, and budgets each chapter by itself
    # (arbor/knowledge/search.py). This is the iteration's; a run skill's own turn names its own (arbor/chapters.py).
    os.environ["ARBOR_KNOWLEDGE_CHAPTER"] = str(chapter or "")
    try:
        # A chapter whose pack lists run skills is theirs, each in a turn of its own
        # (arbor/chapters.py); any other turn is the main agent's.
        if chapters.turn_runs(campaign, chapter, arbor_root):
            chapter_turn = True
            # The row says it is a chapter's own iteration (the dossier, the map, a round's end): many times an
            # ordinary iteration's length, and no sample of one (component.estimate).
            state.iteration_notes["chapter"] = chapter
            agent_output = chapters.run_turns(scene, chapter, iteration, program, _chapter_turn)
        else:
            # The proposing turn's owed skills (arbor/lifecycle/owed.py): said in its prompt, checked from its tool calls, and
            # its end held while one is unused.
            # A kernel lane's forge (arbor/forge.py): at S2 and S3 the harness runs it before the turn, and the turn
            # is told what it left. One that left nothing to judge ends the iteration here, with no turn; one a
            # host's time bound cut is the phase's cut, booked as any turn's.
            forged = _forge_step(campaign, state, config, session_dir_p, iteration, map_doc) or {}
            if forged.get("bound"):
                raise component.PhaseTimeout(_AGENT, forged["seconds"], forged["why"], bound=forged["bound"])
            if forged.get("symptom"):
                _iter_note_used(at, uses)
                return _settle(
                    _outcome(state, _AT_PROPOSE, forged["symptom"], candidate=False),
                    at,
                    _Said(f"iteration {iteration} ({forged['why']})", forged["why"], claim_class=_PROBE, findings=[]),
                )
            owes, agent_output = _iter_proposing_turn(prompted, forged, _agent_turn)
        change = _extract_change(agent_output) or f"iteration {iteration}"
        claim_class = _extract_class(agent_output)
    except component.PhaseTimeout as e:
        # Component mode: the turn ran out of time mid-edit. What it left uncommitted is
        # no candidate, and the host reads arbor/config.json from the live workspace, so
        # it goes; the committed tree stays as it is. What the turn committed by itself is folded back first
        # (left staged, so the index goes too): it is the turn's change as much as what it left uncommitted.
        from arbor.execute.workspace import git as _git

        _fold_agent_commits(container, turn_start)
        for args in ((_RESET, "-q"), (_CHECKOUT, "--", "."), (_CLEAN, _CLEAN_UNTRACKED)):
            try:
                _git(container, workspace, *args)
            except RuntimeError:  # each of the three is tried whatever became of the one before
                pass
        cut = _cut_by(e.bound) if e.by_deadline else oc.AGENT_TURN_CAP
        _iter_note_used(at, uses)
        return _settle(
            _outcome(state, _AT_PROPOSE, cut, candidate=False),
            at,
            _Said(f"iteration {iteration} ({e})", str(e), claim_class=_PROBE),
        )
    except Exception as e:  # noqa: BLE001 - an agent that never ran is booked NOT MEASURED below
        _logger.debug("the agent's turn failed: %s", checkpoints.redact(traceback.format_exc()))
        # AN AGENT THAT NEVER RAN IS NOT EVIDENCE ABOUT THE CANDIDATE.

        # This used to fall through as claim_class B with an empty diff, so the iteration restarted the server, ran a
        # full bench against unchanged code, and recorded "REVERT: no changes" — indistinguishable in session.json from
        # "the agent wrote something that regressed". It then cooled down and did it again. When a node loses /tmp, the
        # agent dies in milliseconds with
        #     ENOENT: no such file or directory, mkdir '/tmp/claude-<pid>'
        # and the loop would book a REVERT on every iteration within minutes, burning exclusive GPU time and
        # manufacturing a long null_streak that reads exactly like diminishing returns.

        # This is the same category as a bench that never ran, which record_invalid() already handles correctly: the
        # tree is preserved, null_streak and the tier counters do NOT move, and only invalid_streak advances — so
        # MAX_CONSECUTIVE_INVALID stops the loop and writes ABORTED.md instead of consuming the allocation.
        reason = f"agent did not run: {e}"
        print(f"[arbor] Agent error: {e}", file=sys.stderr, flush=True)
        _fold_agent_commits(container, turn_start)  # a turn that died after a commit of its own
        _iter_note_used(at, uses)
        return _settle(
            _outcome(state, _AT_PROPOSE, _agent_symptom(), candidate=False),
            at,
            _Said(f"iteration {iteration} ({reason})", reason, claim_class=_PROBE, findings=[]),
        )
    return _Edited(prompted, chapter_turn, forged, owes, chapter_owes, agent_output, change, claim_class)
