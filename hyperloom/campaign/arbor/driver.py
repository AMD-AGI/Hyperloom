# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The loop. One command: python3 -m arbor run --config <path>

Initializes if needed, then loops: policy picks a candidate, harness gates it.
State persists across iterations via session.json. Stop conditions: target,
time budget, STOP file, max iterations. With a round-end A/B hook (arbor/launcher/rounds.py)
the target is not a stop: it ends the round, like an explored map does.

In component mode (arbor/component.py, docs/component-mode.md) a host owns the
clock: an iteration starts only if it fits before the host's deadline.

Every exit writes exit.json with its reason, code, outcome and resumable (arbor/interface.py),
under a host component_exit.json too, and then fires ``end``: once for every start
that fired ``session_start``, a rolling hand-off's and a host's SIGTERM's included.

A session is a master and its workers. Each
pass is one side's (arbor/roles.py):

- the master's (arbor/master/): the setup, the map's and the update round's
  passes, a round end, and the campaign's end;
- a worker's (arbor/launcher/worker.py): the passes in which the map is active. A worker's
  stretch starts with a work order and ends with a report, both in the session.

Three commands run them, over one loop (``_loop``):

- ``arbor run``: both sides, in this process; ``--split processes`` runs the two
  commands below in turn instead, each a process of its own; ``--split workers``
  runs the master, then several workers at once, each in a session and a slot of
  its own: under Arbor's launcher (arbor/launcher/round.py), or in this process
  with ``ARBOR_STANDALONE=1`` (arbor/launcher/dealer.py);
- ``arbor master --config``: the master's passes, until a work order is ready or
  the campaign ends;
- ``arbor worker --order``: one worker's stretch, until its report is written.

Each of the two says how it ended in role_exit.json, and in its exit record:
``ordered`` or ``reported``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

# Force line-buffered stdout so tee/pipes see each line immediately.
# Without this, block-buffered stdout drops lines when the process is piped.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from arbor import checkpoints, component, lifecycle, master, objective, roles, triggers
from arbor.cli import review
from arbor.directions import revisit
from arbor.launcher import worker
from arbor.lifecycle import conflicts
from arbor.records import decisions, retraction, row_metrics
from arbor.execute import flag_keeps, kept
from arbor.execute.workspace import recover_orphaned_commit
from arbor.master import (  # noqa: F401 - their old home, which callers and tests import from
    _aborted_detail, _aborted_exit, _best_text, _resolve_target, _root_accuracy, _round_end, _seed_baseline,
    _target_reached,
)
from arbor.pack import load_campaign  # noqa: F401 - callers and tests load campaigns through the driver
from arbor.pack.loader import PACK_RESULTS_CONCERNS, PACK_RESULTS_DIR, PACK_RESULTS_FLAG
from arbor.policy.claude_loop import KNOWLEDGE_SKILL, run_iteration
from arbor.state import CampaignState

log = logging.getLogger(__name__)

#: What a pass returns when the run ends with it.
_PASS_EXIT = "exit"
#: Two of the ways a run is split (SPLITS): one loop in this process, or the master and its workers.
_SPLIT_LOOP = "loop"
_SPLIT_WORKERS = "workers"
#: The two commands this parser serves, as their usage names them.
_RUN_PROG = "arbor run"
_WORKER_PROG = "arbor worker"
_CONFIG_FLAG = "--config"
_SPLIT_FLAG = "--split"
#: argparse's action for a flag.
_STORE_TRUE = "store_true"
#: A step's kinds, as master.Step carries them.
_STEP_HANDOVER = "handover"
_STEP_EXIT = "exit"
_STEP_RETURN = "return"
_UTF8 = "utf-8"
#: The exit's reason when the run was stopped by an ABORTED.md or a refusal.
_ABORTED_REASON = "aborted"
#: Seconds in a minute: the master says what is left of a job or a campaign in minutes.
_MINUTE_S = 60


def _iteration_runner(campaign, session_dir=None):
    """What runs a pass's iteration: the loop (``run_iteration``, this module's name for it, so what a test or a
    caller sets here is what runs), or the policy the config's ``policy_type`` names. A name Arbor does not have is
    refused: the loop run in its place would be a different campaign from the one the config asked for.

    The dossier's and the map's turns are the loop's whatever the policy: a policy takes a pass once it says the
    campaign is its to work (its ``ready``), which for a policy that reads what those turns write is after them."""
    import importlib

    from arbor import policy as policies

    config = getattr(campaign, "config", None) or {}
    name = policies.named(config)
    if name == policies.LOOP:
        return run_iteration
    wrong = policies.refusal(config)
    if wrong:                       # the start refuses it first (arbor/master/); this is for a caller that did not
        raise ValueError(wrong)
    policy = importlib.import_module(policies.POLICIES[name])
    return policy.run_iteration if policy.ready(config, session_dir) else run_iteration


def main(argv: list[str] | None = None, command=None) -> int:
    """The loop, and in component mode what ends it from outside.

    SIGTERM (arbor/component.py installs the handler, in both modes since arbor.host 2.8)
    unwinds the loop wherever it is: the iteration in flight is booked NOT MEASURED, the
    unmeasured streak held, our own server stopped, the exit record written, ``end`` fired
    (no time for a blocking skill), and the driver exits 0 within a host's grace (MB: 30 s,
    then SIGKILL). Any other exception still crashes the driver, which a host resumes, but
    a host's run stops our server first; a crash writes no record and fires no ``end``.

    ``command`` is the side to run (``_master``, ``_worker``); ``arbor run`` (``_main``) by default.

    Under WSL it first warns, in one line: its clock can step back, and git can then miss an edit
    (arbor/execute/preflight.py, ``warn_wsl``).
    """
    from arbor.execute.preflight import warn_wsl
    warn_wsl()
    held: dict = {}
    try:
        return (command or _main)(argv, held)
    except component.Terminated:
        guard = component.guard_of(held)          # a host's run, or a standalone one (arbor.host 2.8)
        if guard is None:
            raise
        rc = guard.terminated()
        if held.get("session") is not None and guard.record is not None:
            master.end_event(held["session"], guard.record, budget_s=0)
        return rc
    except BaseException:
        guard = component.guard_of(held)
        if guard is not None:
            guard.abort()
        raise
    finally:
        # The session lock (arbor/checkpoints/) and a standalone run's guard (its heartbeat and SIGTERM handler), let
        # go when the command ends: in its own process the exit would, and a caller that runs commands in its process
        # (the tests, a host's in-process run) starts the next.
        from arbor import checkpoints
        standalone = held.pop("standalone", None)
        if standalone is not None:
            standalone.close()
        checkpoints.release_session(held)


def main_master(argv: list[str] | None = None) -> int:
    """``python3 -m arbor master``: the master's passes, until a work order is ready or the campaign ends."""
    return main(argv, _master)


def main_worker(argv: list[str] | None = None) -> int:
    """``python3 -m arbor worker --order``: one worker's stretch, until its report is written."""
    return main(argv, _worker)


DESCRIPTIONS = {
    "arbor run": "Run an Arbor campaign — one command, walk away.",
    "arbor master": "Run the master's side of a campaign: set it up, write the map, end its rounds; stop once a work "
                    "order is ready for a worker (role_exit.json says ordered) or the campaign ends (ended).",
    "arbor worker": "Run one worker's stretch from a work order: iterate on the map until the master's turn or the "
                    "run's end, then write the worker report (role_exit.json says reported).",
}


SPLITS, SPLIT_ENV = (_SPLIT_LOOP, "processes", _SPLIT_WORKERS), "ARBOR_SPLIT"


def _add_side_flags(parser: argparse.ArgumentParser, prog: str) -> None:
    """The flags a command has of its own: what it runs (a config, a worker's order), how a run is split or
    when it began, and what a master is given by the launcher that deals its map."""
    if prog == _WORKER_PROG:
        parser.add_argument("--order", required=True, help="the work order (work_order.json) the master wrote")
        parser.add_argument(_CONFIG_FLAG, default=None,
                            help="the worker's own config (its session, workspace and node); the order's by default, "
                                 "in the master's session. A session of its own takes the order's directions as its "
                                 "map")
    else:
        parser.add_argument(_CONFIG_FLAG, required=True, help="Campaign config JSON")
    if prog == _RUN_PROG:
        parser.add_argument(_SPLIT_FLAG, choices=SPLITS, default=os.environ.get(SPLIT_ENV) or _SPLIT_LOOP,
                            help="loop: the master and its workers in this process (the default); processes: "
                                 "each side as its own command, python3 -m arbor master, then worker --order, in turn "
                                 f"(also {SPLIT_ENV}=processes, as a host that launches arbor run passes it); workers: "
                                 "the master deals its map to several workers at once, one per slot of the config's "
                                 "workers block, and integrates what they kept (under Arbor's launcher, as python3 -m "
                                 "arbor launch --split workers; in this process with ARBOR_STANDALONE=1)")
        parser.add_argument("--exit-at-handover", action=_STORE_TRUE,
                            help="exit at each hand-over, as arbor master and arbor worker would in turn: the master's "
                                 "passes, then one worker stretch, then at the next master's turn the worker's report "
                                 "(worker_report.json, role_exit.json `reported`) and exit 0. The same command "
                                 "continues: an order still waiting for its report is worked first, else the master's "
                                 "passes run again. For a host that deals each report (with the loop split only)")
    else:
        # The run's first start, so a time budget bounds the whole run, not each command: --split processes passes
        # it to the master; a worker takes its order's.
        parser.add_argument("--started", type=float, default=None, help=argparse.SUPPRESS)
    if prog == "arbor master":
        parser.add_argument("--deal", action=_STORE_TRUE,
                            help="the master deals its map to workers of their own (--split workers passes it): it "
                                 "starts the set map before handing over, and ends the campaign when the time left is "
                                 "the integration's reserve")
        parser.add_argument("--delivered", default=None, metavar="FILE",
                            help="the round a launcher dealt, given back: its deliveries file, inside the session "
                                 "(<session>/integrate/round-<n>/delivered.json, arbor.deliveries/3). The master "
                                 "takes the round in before any pass: each worker's report folded into its map, what "
                                 "the workers kept integrated, the round's report written. The same file again is "
                                 "always right; another file for a round already given is refused")


def _add_shared_flags(parser: argparse.ArgumentParser, prog: str) -> None:
    """The flags every command takes, after its own: the iterations, the objective, a pack's results, the
    review gate (not a worker's) and the skill conflicts' policy."""
    parser.add_argument("--max-iters", type=int, default=0,
                        help="0 = run until target or STOP file")
    parser.add_argument("--cooldown", type=int, default=30,
                        help="Seconds between iterations")
    parser.add_argument("--opt-objective", default=None, metavar="TEXT",
                        help="optimize this metric in place of the pack's: a name (\"P50 interactivity\", \"total "
                             "throughput\") or a bench key with its direction (\"tpot_p50:min\"). Also "
                             f"{objective.ENV}, or \"{objective.CONFIG_KEY}\" in the config; arbor/objective.py")
    parser.add_argument(PACK_RESULTS_FLAG, action=_STORE_TRUE,
                        help=f"accept a {PACK_RESULTS_DIR}/ directory inside the pack (refused by "
                             f"default: {PACK_RESULTS_CONCERNS})")
    if prog != _WORKER_PROG:       # a worker runs a campaign its master has had reviewed
        gate = parser.add_mutually_exclusive_group()
        gate.add_argument("--review-gate", dest="review_gate", action=_STORE_TRUE, default=None,
                          help="a fresh session waits for a human's approval before it runs "
                               "anything (the default; arbor/cli/review.py)")
        gate.add_argument("--no-review-gate", dest="review_gate", action="store_false",
                          help=f"start without the review (also {review.ENV}=0, or "
                               f"\"review_gate\": false in the config)")
    parser.add_argument("--skill-conflicts", choices=conflicts.POLICIES, default=None,
                        help="two loaded skills that write the same thing: pause for a person to decide (the "
                             "default), or merge them with an agent, without a pause (also "
                             f"{conflicts.ENV}, or \"skill_conflicts\" in the config; arbor/lifecycle/conflicts.py)")


def parser(prog: str = _RUN_PROG) -> argparse.ArgumentParser:
    """The command's parser, built without parsing: :func:`_parse` parses with it, and the payload's argv and schema
    are made from it (arbor/cli/payload.py)."""
    parser = argparse.ArgumentParser(prog=prog, description=DESCRIPTIONS[prog])
    _add_side_flags(parser, prog)
    _add_shared_flags(parser, prog)
    return parser


def _parse(argv: list[str] | None, prog: str = _RUN_PROG) -> argparse.Namespace:
    p = parser(prog)
    if prog == _RUN_PROG and (os.environ.get(SPLIT_ENV) or "loop") not in SPLITS:
        p.error(f"{SPLIT_ENV} is {os.environ[SPLIT_ENV]!r}, not one of {', '.join(SPLITS)}")
    args = p.parse_args(argv)
    # Every load of the campaign in this run, and the agents' arbor commands, read it from the environment.
    if args.opt_objective:
        import arbor
        arbor.set_by_this_run(objective.ENV, args.opt_objective)
    return args


BOTH = (lifecycle.MASTER, lifecycle.WORKER)


def _loop(s: master.Session, stretch: worker.Stretch, sides: tuple[str, ...] = BOTH) -> master.Step:
    """Run passes while each is one of ``sides``'s (``roles.role_of``), and say why it stopped: ``exit`` (the run
    ends), ``return`` (``rc`` at once: a rolling chunk's handoff), or ``handover`` (the next pass is the other side's;
    its ``state`` the session's)."""
    while True:
        step = master.before_pass(s)
        if step.kind == "round_end":
            if lifecycle.MASTER not in sides:
                return master.Step(_STEP_HANDOVER, step.iteration, step.state)
            stretch.end(*stretch.handover(step.state))   # a round's end is the master's
            step = master.round_end(s, step.iteration)
            _checkpoint(s)
        if step.kind == _STEP_EXIT:
            if s.exit_reason == "paused":
                _pause(s)
            return step
        if step.kind == _STEP_RETURN:
            stretch.end("handoff", "the rolling chunk hands the session to the next")
            return step
        if step.kind == "again":
            continue
        side = roles.role_of(s.campaign, step.state, s.session_dir)
        if side not in sides or (side == lifecycle.WORKER and stretch.spend(step.state)):
            return master.Step(_STEP_HANDOVER, step.iteration, step.state)
        stretch.switch(side, step.state)
        ran = _run_pass(s, step.iteration, step.state)
        _checkpoint(s)
        if ran == _PASS_EXIT:
            return master.Step(_STEP_EXIT)


def _checkpoint(s: master.Session) -> None:
    """The session's checkpoint at this pass boundary (arbor/checkpoints/); never fails the run."""
    from arbor import checkpoints

    try:
        iteration = CampaignState.load(s.state_path).iteration
    except (OSError, ValueError) as exc:
        print(f"[arbor] checkpoint not written: session.json unreadable ({exc})", file=sys.stderr, flush=True)
        return
    checkpoints.write_safely(s.campaign.config, s.session_dir, iteration, s.campaign, s.arbor_root)


def _pause(s: master.Session) -> None:
    """``arbor pause`` at this boundary: the server stopped, the tree checked committed, the checkpoint pause-NNNN
    written, ``paused.json`` recorded (arbor/checkpoints/)."""
    from arbor import checkpoints
    from arbor.policy import claude_loop

    try:
        iteration = CampaignState.load(s.state_path).iteration
    except (OSError, ValueError):
        iteration = 0
    done = checkpoints.pause_now(
        checkpoints.Of(s.campaign.config, s.session_dir, s.campaign, s.arbor_root), iteration,
        stop=None if s.comp else (lambda cfg: claude_loop._stop_server(cfg, cfg.get("docker_container", ""),
                                                                       cfg.get("gpu_ids"))))
    s.exit_detail = (f"after iteration {iteration}, checkpoint {done.get('checkpoint') or 'not written'}"
                     + (f" ({done['checkpoint_error']})" if done.get("checkpoint_error") else "")
                     + ("" if done.get("tree_clean") is not False else "; the tree had uncommitted changes")
                     + (f"; {s.exit_detail}" if s.exit_detail else ""))
    print(f"[arbor] Paused {s.exit_detail}. Continue: python3 -m arbor run --config {s.config_path}")


#: Set to 1, ``arbor run`` runs a campaign in this process, as it did before the launcher became its way to run one
#: (arbor/launcher/prepare.py holds the name, and the rule).
STANDALONE_ENV = "ARBOR_STANDALONE"


def launches(args) -> bool:
    """Whether this ``arbor run`` is the launcher's to run (arbor/launcher): a campaign's own config (no ``mode:
    component``), in the default split or with ``--split workers`` (since arbor.host 2.79), without
    ``ARBOR_STANDALONE=1``. A host's config, ``--split processes`` and ``--exit-at-handover`` keep this process's
    path, and so does a job script's own rolling (``ARBOR_ROLL=1``), which a host's run refuses; a config that does
    not read does too, and that path says why. The config's and the environment's part is
    ``prepare.runs_under_launcher``, which ``arbor check`` asks too."""
    from arbor.launcher import prepare
    if args.split not in prepare.LAUNCHED_SPLITS or getattr(args, "exit_at_handover", False):
        return False
    return prepare.runs_under_launcher(args.config)


def _launcher_args(argv: list[str] | None) -> list[str]:
    """This command's arguments as the launcher takes them: all of them but ``--split loop``, which is this
    command's own and the default. ``--split workers`` is the launcher's too, and goes on as it is (a split from
    ``ARBOR_SPLIT`` the launcher reads itself)."""
    args = list(argv if argv is not None else sys.argv[2:])
    out, at = [], 0
    while at < len(args):
        if args[at] == _SPLIT_FLAG and at + 1 < len(args) and args[at + 1] == _SPLIT_LOOP:
            at += 2
            continue
        if args[at] != "--split=loop":
            out.append(args[at])
        at += 1
    return out


def _main(argv: list[str] | None, held: dict) -> int:
    """``arbor run``: a campaign's own config goes to the launcher (``launches``); else the master and its workers,
    in this process (or, with ``--split processes``, as commands)."""
    args = _parse(argv)
    if args.exit_at_handover and args.split != _SPLIT_LOOP:
        print(f"[arbor] Run: --exit-at-handover runs the master and a worker in this process, the loop split; "
              f"--split {args.split} hands over between commands already", file=sys.stderr)
        return 2
    if launches(args):
        from arbor import launcher
        from arbor import policy as policies
        try:
            wrong = policies.refusal(json.loads(Path(args.config).read_text(encoding=_UTF8)), launched=True)
        except (OSError, ValueError):
            wrong = None            # a config that does not read is the launcher's to refuse
        if wrong:
            print(f"[arbor] run: refusing to start: {wrong}", file=sys.stderr, flush=True)
            return 2
        how = ("as `python3 -m arbor launch --split workers` does: the master deals its map, the launcher starts "
               "a worker in each slot of the config's `workers` block and gives each round back to the master, "
               "which integrates it; each a command of its own" if args.split == _SPLIT_WORKERS else
               "as `python3 -m arbor launch` does: the master, then each worker, each a command of its own")
        print(f"[arbor] run: this campaign runs under Arbor's launcher, {how}, with the campaign owning its KEEPs. "
              "What it runs is in the session's `launcher/` folder: the config Arbor runs, the launcher's record "
              f"and a log for each command. {STANDALONE_ENV}=1 runs the campaign in this one process as before, "
              "for this release", file=sys.stderr, flush=True)
        rc = launcher.main(_launcher_args(argv))
        if rc == component.EXIT_UNREACHABLE:
            # This command's codes stay what they were. A run whose model could not be reached has exited 0 under
            # `arbor run`, its exit record saying `unreachable` and resumable; a host's run exits 3 for it, and so
            # does `arbor launch`, which started it again first.
            print(f"[arbor] run: the model could not be reached (the exit record says `unreachable`, resumable); "
                  f"the same command continues the session. `arbor run` exits 0 for it, as before; `python3 -m arbor "
                  f"launch` exits {rc}", file=sys.stderr, flush=True)
            return 0
        return rc
    if args.split == "processes":
        return _split(argv, args)
    if args.split == _SPLIT_WORKERS:                 # in this process: ARBOR_STANDALONE=1, or the older rolling
        from arbor.launcher import dealer
        return dealer.run(argv, args)
    s = master.prepare(args, held)
    if not isinstance(s, master.Session):
        return s
    stretch = worker.Stretch(s)
    if getattr(args, "exit_at_handover", False):
        return _until_handover(s, stretch)
    step = _loop(s, stretch)
    if step.kind == _STEP_RETURN:
        return master.handed_off(s, step.rc)
    stretch.end(s.exit_reason, s.exit_detail)
    return master.finish(s)


def _master_ended(s: master.Session) -> roles.RoleExit:
    """The master's end for ``role_exit.json``, with the session's reason and detail as they stand."""
    return roles.RoleExit(lifecycle.MASTER, roles.ENDED, reason=s.exit_reason, detail=s.exit_detail)


def _until_handover(s: master.Session, stretch: worker.Stretch) -> int:
    """``arbor run --exit-at-handover``: what ``arbor master`` then ``arbor worker`` would run, in this process, until
    the worker's stretch hands over; then its report, ``role_exit.json`` ``reported``, exit 0, for a host that deals
    each report (its map dealer) before it runs the same command again.

    The same command continues where it stopped: a work order still waiting for its report is worked first (a run
    stopped mid-stretch); otherwise the master's passes run (the map, a round's end) until the next worker's turn,
    whose order is written, and that stretch runs. A run that ends instead (the campaign's end, a STOP, the deadline,
    a pause) ends as ``arbor run`` ends, a stretch in progress reported first: ``role_exit.json`` is the master's
    ``ended``, as the last command of ``--split processes`` writes it.

    Under a host's plan (``component.plan``), the share is the stretch's map: once every direction of it is closed,
    the stretch hands it back (``reported``) instead of closing the lane, and the next run of the command takes the
    plan's directions the session does not hold yet as its next share (``component.deal_plan``). With nothing new
    dealt, the master's turn closes the lane and the run ends ``done``, as without the flag."""
    dealt = component.deal_plan(s.campaign.config, s.session_dir, CampaignState.load(s.state_path).iteration + 1)
    if dealt:
        print(f"[arbor] Run: {dealt}")
    order = roles.open_order(s.session_dir)
    if order is None:
        step = _loop(s, stretch, (lifecycle.MASTER,))
        if step.kind == _STEP_RETURN:
            return master.handed_off(s, step.rc)
        if step.kind != _STEP_HANDOVER:
            roles.write_exit(s.session_dir, _master_ended(s))
            return master.finish(s)
        stretch.start(step.state)
    else:
        stretch.resume(order)
    from arbor import directions
    with directions.lane_hands_back():
        step = _loop(s, stretch, (lifecycle.WORKER,))
    if step.kind == _STEP_RETURN:
        return master.handed_off(s, step.rc)
    if step.kind != _STEP_HANDOVER:
        stretch.end(s.exit_reason, s.exit_detail)      # the last stretch's report, then the campaign's end
        roles.write_exit(s.session_dir, _master_ended(s))
        return master.finish(s)
    stretch.end(*stretch.handover(step.state))
    return master.hand_over(s, roles.REPORTED, s.session_dir / roles.REPORT_FILE)


def _master(argv: list[str] | None, held: dict) -> int:
    """``arbor master``: the master's passes, until the next is a worker's (its work order written, ``ordered``) or
    the campaign ends (``ended``). An order still waiting for its worker's report is the worker's turn: nothing runs."""
    args = _parse(argv, "arbor master")
    if args.delivered:
        # Refused before the session is touched, so a refusal is a start's: refused.json, exit 2.
        from arbor.launcher import intake
        try:
            raw = json.loads(Path(args.config).read_text(encoding=_UTF8))
            session_dir = master.session_of(args.config)
        except (OSError, ValueError):
            raw = session_dir = None            # the start's own checks say what is wrong with the config
        why = intake.refusals(session_dir, args.delivered) if session_dir else []
        if why:
            return component.refuse(why, raw, session_dir)
    s = master.prepare(args, held)
    if not isinstance(s, master.Session):
        return s
    if args.delivered:
        ended = _take_in(s, args.delivered)
        if ended is not None:
            return ended
    waiting = roles.open_order(s.session_dir)
    if waiting is not None:
        print(f"[arbor] Master: the work order from iteration {waiting['start_iteration']} waits for its worker")
        return master.hand_over(s, roles.ORDERED, s.session_dir / roles.ORDER_FILE)
    stretch = worker.Stretch(s)
    step = _loop(s, stretch, (lifecycle.MASTER,))
    while args.deal and step.kind == _STEP_HANDOVER:
        nxt = _dealt(s, stretch, step)
        if nxt is None:
            break
        step = nxt
    if step.kind == _STEP_RETURN:
        return master.handed_off(s, step.rc)
    if step.kind == _STEP_HANDOVER:
        dealt = None
        if args.deal:
            # A dealt round is kept under a number the session counts, not under the map's round: a map round
            # that is dealt a second time (a direction was left open) is a new round, with a base of its own.
            from arbor.launcher import intake
            dealt = intake.next_round(s.session_dir)
        stretch.start(step.state, dealt)
        return master.hand_over(s, roles.ORDERED, s.session_dir / roles.ORDER_FILE)
    roles.write_exit(s.session_dir, _master_ended(s))
    return master.finish(s)


def _take_in(s: master.Session, path) -> int | None:
    """``arbor master --delivered FILE``: the round a launcher dealt, taken into the session before any pass
    (arbor/launcher/intake.py ``take``). None when it is taken in and the master goes on to its passes. Else the command's
    exit code: the integration does not fit before a job's hand-off time, so the round stays pending and the run
    ends ``handed_off``, the exit record naming the round and its deliveries for the next start; or the integration
    could not put the master's tree back, and the run is ``aborted``; or this is the third round in a row whose
    workers left no report, and the run is ``aborted`` with the cause ``workers_unreported``. At the campaign's own
    deadline the integration is begun with the time that is left."""
    from arbor import slots
    from arbor.launcher import intake

    raw = s.campaign.config
    try:
        kept = slots.reserve(raw, s.campaign)
    except Exception:  # without a price the integration is begun, and its own A/Bs mind the time
        log.debug("the integration's reserve was not priced", exc_info=True)
        kept = {}
    # A round waits only for a next job: at the campaign's own deadline nothing comes after it.
    hands_off = bool(s.comp) and component.bound_of(s.session_dir)[1] == component.HANDOFF
    got = intake.take(s.config_path, s.session_dir, path, intake.Bounds(
        left=s.time_left(), ab_s=kept.get("ab_s"), rounds=(slots.block(raw) or {}).get("ab_rounds"),
        reserve_s=kept.get("reserve_s"), may_wait=hands_off))
    if got.get("restore_failed"):
        s.exit_reason = _ABORTED_REASON
        s.exit_detail = f"round {got['round']}: the integration could not put the master's tree back"
    elif got.get("pending"):
        s.exit_reason, s.exit_detail = "handed_off", got["pending"]
    elif got.get("unreported"):
        # A run that cannot get a report from its workers ends for a person, as one that cannot measure does.
        from arbor.policy import claude_loop
        said = got["unreported"]
        claude_loop._write_aborted(s.session_dir, said["why"], cause=intake.WORKERS_UNREPORTED, by=said["by"])
        s.exit_reason, s.exit_detail = _ABORTED_REASON, said["why"]
    else:
        return None
    print(f"[arbor] Master: {s.exit_detail}", file=sys.stderr)
    roles.write_exit(s.session_dir, _master_ended(s))
    return master.finish(s)


def _dealt(s: master.Session, stretch: worker.Stretch, step: master.Step) -> master.Step | None:
    """``arbor master --deal`` at a hand-over: a round that starts only if the round's floor is left (the
    integration's reserve, and one worker iteration once this run's workers have measured theirs:
    ``slots.round_floor``); the set map started here, since no pass runs in this session while its workers work.
    None when the map is active and the order can go; an ``exit`` when the campaign ends, or when only this job's
    hand-off time is under the floor and the campaign goes on in the next job (``handed_off``, ``_hands_over``);
    or the master's next step when the map's start left the map the master's (a fresh start)."""
    from arbor import directions, slots

    kept = slots.round_floor(s.campaign.config, s.campaign, s.session_dir)
    left = s.time_left()
    if left is not None and left < kept["floor_s"]:
        under = slots.floor_says(kept) if left >= kept["reserve_s"] else slots.floor_says(
            {**kept, "iteration_from": slots.DEFAULT})        # under the reserve itself: the reserve says it all
        own = s.campaign_left()
        if own is None or own >= kept["floor_s"]:
            return _hands_over(s, left, own, under + slots.reserve_says(kept))
        s.exit_reason = "done"
        s.exit_detail = f"{left / _MINUTE_S:.0f} min left, under {under}: no round" + slots.reserve_says(kept)
        print(f"[arbor] Master: {s.exit_detail}")
        return master.Step(_STEP_EXIT)
    doc = directions.current(s.campaign, step.state)
    if not doc or not (doc.get("pending") or doc.get("phase") == "active"):
        s.exit_reason, s.exit_detail = _ABORTED_REASON, "--deal: a master deals its map, and this campaign has none"
        print(f"[arbor] Master: {s.exit_detail}", file=sys.stderr)
        return master.Step(_STEP_EXIT)
    started = directions.activate(s.campaign, step.state)
    step.state.save(s.state_path)
    if started:
        s.map_set()
        return None
    if (directions.current(s.campaign, step.state) or {}).get("pending"):
        s.exit_reason, s.exit_detail = _ABORTED_REASON, "--deal: the set map could not be started"
        return master.Step(_STEP_EXIT)
    return _loop(s, stretch, (lifecycle.MASTER,))


def _hands_over(s: master.Session, left: float, own: float | None, under: str) -> master.Step:
    """A dealing master with less than a round's floor left of THIS JOB, and a floor or more of the campaign: the
    campaign is not over, so the master ends ``handed_off`` and the next job's launch goes on from its checkpoint.
    It writes that checkpoint here, of its tree as it stands: after an integration's KEEP the tree is ahead of the
    last pass's checkpoint, and a restore from that one would lose what was kept. ``left``, ``own``: the seconds
    left of the job and of the campaign (None: the campaign has no end of its own); ``under``: the floor in
    words."""
    _checkpoint(s)
    s.exit_reason = component.HANDED_OFF
    campaign = "which has no end of its own" if own is None else f"which has {own / _MINUTE_S:.0f} min left"
    s.exit_detail = (f"{left / _MINUTE_S:.0f} min of this job left, under {under}: no round in this job. "
                     f"The campaign, {campaign}, goes on in the next job")
    print(f"[arbor] Master: {s.exit_detail}")
    return master.Step(_STEP_EXIT)


def _apart_refusal(args: argparse.Namespace, order: dict, session_dir, own: bool) -> int | None:
    """Why a worker whose session is not its order's cannot start, said, with the command's exit code; None when it
    can. ``own``: the worker was given a config of its own."""
    if not own:
        print(f"[arbor] Worker: the order's session is {order['session']}, and its config runs in {session_dir}; "
              f"a worker runs in its master's session, or in its own with --config", file=sys.stderr)
        return 2
    if not order["map"].get("directions"):
        print("[arbor] Worker: a worker of its own session works the order's directions, and this order lists none "
              "(map.directions, roles interface 2)", file=sys.stderr)
        return 2
    raw = json.loads(Path(args.config).read_text(encoding=_UTF8))
    if component.block(raw).get("plan") is not None:
        return component.refuse(["a worker's map is its work order's: its config gives no component.plan"],
                                raw, session_dir)
    return None


def _own_order(s: master.Session, order: dict) -> dict:
    """The order a worker of its own session works: the one it started with, on a resume; else the master's,
    renumbered from this session's next iteration and written here, with the session's map seeded from it and the
    master's dossier taken where the session has none."""
    local = roles.load(s.session_dir, roles.ORDER_FILE)
    if not local or local.get("id") != order["id"]:          # a resume keeps the order it started with
        local = roles.localize(order, s.session_dir, CampaignState.load(s.state_path))
        roles.write_order(s.session_dir, local)
        from arbor import chapters
        for said in (roles.seed_map(s.session_dir, local),
                     roles.take_dossier(local, chapters.places(s.campaign, s.session_dir, s.arbor_root)["dossier"])):
            if said:
                print(f"[arbor] Worker: {said}")
    return local


def _worker(argv: list[str] | None, held: dict) -> int:
    """``arbor worker --order``: one worker's stretch, from the order, until the next pass is the master's or the run
    ends; then its report (``reported``). The master reviewed the campaign, so a worker never waits for the review.

    In the master's session by default. With ``--config`` naming a session of its own, the worker's session takes the
    order's directions as its map, the master's dossier when it has none, and the order, renumbered from its own next
    iteration (``roles.localize``); its report stays there, for the caller."""
    args = _parse(argv, _WORKER_PROG)
    try:
        order = roles.read_order(args.order)
        own = args.config is not None
        args.config, args.review_gate = args.config or order["campaign"]["config"], False
        session_dir = master.session_of(args.config)
    except (OSError, ValueError) as exc:
        print(f"[arbor] Worker: no work order to run: {exc}", file=sys.stderr)
        return 2
    apart = os.path.realpath(session_dir) != os.path.realpath(order["session"])
    refused = _apart_refusal(args, order, session_dir, own) if apart else None
    if refused is not None:
        return refused
    if args.started is None:
        args.started = worker.epoch((order.get("limits") or {}).get("started"))
    s = master.prepare(args, held)
    if not isinstance(s, master.Session):
        return s
    if apart:
        order = _own_order(s, order)
    if roles.reported(s.session_dir, order):
        print(f"[arbor] Worker: the order from iteration {order['start_iteration']} is reported already")
        return master.hand_over(s, roles.REPORTED, s.session_dir / roles.REPORT_FILE)
    stretch = worker.Stretch(s, spends=apart)
    stretch.resume(order)
    step = _loop(s, stretch, (lifecycle.WORKER,))
    if step.kind == _STEP_RETURN:
        return master.handed_off(s, step.rc)
    ended, detail = stretch.handover(step.state) if step.kind == _STEP_HANDOVER else (s.exit_reason, s.exit_detail)
    stretch.end(ended, detail)
    return master.hand_over(s, roles.REPORTED, s.session_dir / roles.REPORT_FILE,
                            reason=None if step.kind == _STEP_HANDOVER else s.exit_reason, detail=detail)


def _without(argv: list[str], flag: str, value: bool = True) -> list[str]:
    """``argv`` less ``flag`` (``--flag X`` or ``--flag=X`` when it takes a ``value``)."""
    out, skip = [], False
    for arg in argv:
        if skip:
            skip = False
        elif arg == flag:
            skip = value
        elif not arg.startswith(flag + "="):
            out.append(arg)
    return out


_stopping: list[int] = []      # the signals --split processes has forwarded: no command starts after one


def _call(argv: list[str]) -> int:
    """Run one side's command and wait for it. SIGTERM goes on to it, so a host that stops ``arbor run`` stops the
    side that holds the cards, which exits as it would have (component mode: within the host's grace)."""
    import signal
    import subprocess

    child = subprocess.Popen(argv)

    def forward(signum, _frame) -> None:
        _stopping.append(signum)
        child.send_signal(signum)

    previous = signal.signal(signal.SIGTERM, forward)
    try:
        return child.wait()
    finally:
        signal.signal(signal.SIGTERM, previous)


def _split(argv: list[str] | None, args: argparse.Namespace) -> int:
    """``arbor run --split processes``: ``arbor master``, then ``arbor worker --order``, in turn, each a process of its
    own (``_call``), until the master ends the campaign or a SIGTERM stops the run; its exit code. Each says how it
    ended in ``role_exit.json``.

    A worker that exits other than 0 ends the run with its code (a pause: 76), and so does one whose exit record says
    the run can be resumed: a model that could not be reached, which a standalone run exits 0 for. Starting the master
    then would set its ABORTED.md aside and go on, as a restart does, while the model is still away."""
    try:
        session_dir = master.session_of(args.config)
    except Exception as exc:  # the master refuses it, saying why
        log.debug("the session's directory was not read from the config", exc_info=True)
        print(f"[arbor] Run: {exc}", file=sys.stderr)
        session_dir = None
    rest = _without(list(argv or []), _SPLIT_FLAG)
    for_worker = _without(_without(_without(rest, _CONFIG_FLAG), "--review-gate", False), "--no-review-gate", False)
    rest += ["--started", repr(time.time())]
    if session_dir:        # this run's own invocation record, which each command it starts names (``by``)
        from arbor.cli import payload
        payload.started_by(session_dir, args, "run")
    while True:
        if session_dir:      # a command that ends before it says how leaves no answer from an earlier one
            (session_dir / roles.EXIT_FILE).unlink(missing_ok=True)
        rc = _call([sys.executable, "-m", "arbor", "master", *rest])
        done = (roles.load(session_dir, roles.EXIT_FILE) or {}) if session_dir else {}
        if rc != 0 or _stopping or done.get("outcome") != roles.ORDERED:
            return rc
        print(f"[arbor] Run: the master ordered a worker ({done['path']})")
        (session_dir / roles.EXIT_FILE).unlink(missing_ok=True)
        rc = _call([sys.executable, "-m", "arbor", "worker", "--order", str(done["path"]), *for_worker])
        if rc != 0 or _stopping or (component.read_exit(session_dir) or {}).get("resumable"):
            return rc


# Passes running that may fail the same way before the run ends: a failure that repeats unchanged is the harness's or
# the session's, which another attempt does not mend.
SAME_FAILURE_LIMIT = 5


def _keep_traceback(session_dir: Path) -> None:
    """When the unmeasured streak has just ended the run on Arbor's own code raising, ABORTED.md keeps the traceback:
    the row's reason has the error's one line, and a person needs where it was raised. Called while handling it."""
    import traceback

    aborted = session_dir / "ABORTED.md"
    try:
        text = aborted.read_text(encoding=_UTF8, errors="replace")
    except OSError:
        return
    if "Traceback (most recent call last)" not in text:
        trace = checkpoints.redact(traceback.format_exc())
        aborted.write_text(f"{text.rstrip()}\n\nThe last traceback:\n\n```\n{trace}```\n")


def _words(error: BaseException) -> str:
    """An error's kind and words, as a line or a record may hold them: redacted (arbor/checkpoints/)."""
    return checkpoints.redact(f"{type(error).__name__}: {error}")


def _same_failure(s: master.Session, iteration: int, error: Exception) -> None:
    """Count a failed pass; the first of its kind prints its traceback, and the SAME_FAILURE_LIMIT-th in a row
    writes ABORTED.md, which ends the run (`aborted`, or `unreachable` when the model could not be reached)."""
    import traceback

    from arbor import outcome
    from arbor.policy import claude_loop

    # The error may be the agent's client's, which is given the gateway's key: what is said, printed and written of
    # it goes through the engine's own redaction first, and is cut to length after.
    text = _words(error)[:500]
    f = s.failures
    f["count"] = f["count"] + 1 if f["last"] == text else 1
    f["last"] = text
    trace = checkpoints.redact(traceback.format_exc())
    if f["count"] == 1:
        print(trace, end="", file=sys.stderr, flush=True)
    if f["count"] < SAME_FAILURE_LIMIT:
        print(f"[arbor] this failure {f['count']} time(s) running; the run ends at {SAME_FAILURE_LIMIT}")
        return
    claude_loop._write_aborted(s.session_dir, (
        f"Iteration {iteration} failed the same way {f['count']} times running, so another attempt would too: "
        f"{text}\n\nThe last traceback:\n\n```\n{trace}```"), outcome.HARNESS_ERROR, outcome.HARNESS)
    print(f"[arbor] the same failure {f['count']} times running: ABORTED.md written")


def _say_pass(s: master.Session, iteration: int, state: CampaignState) -> None:
    """A pass's first lines, and what the agents' shells inherit for its iteration."""
    campaign, session_dir = s.campaign, s.session_dir
    print(f"[arbor] === Iteration {iteration} ===")
    print(f"[arbor] tier={state.tier} best={state.best_metric} "
          f"null_streak={state.null_streak}")
    # The agents' shells inherit these: arbor.knowledge logs and budgets each call per iteration (arbor/knowledge/),
    # and arbor.dossier.check holds a dossier to its knowledge citations when the pack loads knowledge:search.
    # ARBOR_SESSION_DIR tells the trace hooks (evals/arbor_trace.py) where to write. Without it they followed the
    # pointer `init` writes, which a resume on another node does not have, and filed a whole resumed run under
    # ~/.arbor/trajectories/.
    plan = lifecycle.declared(campaign)
    # The chapter and the turn a knowledge call is made from (arbor/knowledge/search.py) are the loop's to say, for
    # this iteration: what the last one left is cleared here, so a turn that starts before the loop has said them
    # (a trigger skill's at the iteration's start) is in no chapter, and does not spend the last chapter's budget.
    os.environ.update({"ARBOR_KNOWLEDGE_CHAPTER": "", "ARBOR_KNOWLEDGE_TURN": ""})
    os.environ.update(ARBOR_SESSION_DIR=str(session_dir),
                      ARBOR_KNOWLEDGE_SESSION=str(session_dir), ARBOR_KNOWLEDGE_ITERATION=str(iteration),
                      ARBOR_KNOWLEDGE_CONFIG=str(s.config_path),
                      ARBOR_KNOWLEDGE_LOADED="1" if plan is not None and KNOWLEDGE_SKILL in plan.load
                      else "0")


def _tree_before_pass(s: master.Session, iteration: int, state: CampaignState) -> None:
    """Before the agent's turn: a commit a kill left orphaned is recovered, a retraction the last run cut is
    finished, and the tree is the kept one."""
    campaign, session_dir = s.campaign, s.session_dir
    # S5: recover any commit left orphaned by a prior kill between commit and state.save
    container = campaign.config.get("docker_container", "")
    workspace = campaign.config.get("workspace_root", "")
    if container and workspace:
        recover_orphaned_commit(container, workspace, state.iteration)
        # The tree now is the kept one (arbor/execute/kept.py): what the harness committed since the last pass (an
        # integration of the workers' KEEPs) is kept too, and an iteration the session never kept goes. A retraction
        # the last run cut before booking it is finished first (arbor/records/retraction.py ``repair``).
        try:
            retraction.repair(retraction.Run(state, campaign, container=container, workspace=workspace,
                                             session_dir=session_dir),
                              save=lambda: state.save(s.state_path))
            moved = kept.refresh(container, campaign.config, session_dir, iteration)
            if moved:
                print(f"[arbor] kept tree: {moved['line']}")
        except Exception as exc:   # the restore then goes to the older point, as it is recorded
            log.debug("the kept tree was not refreshed before a pass", exc_info=True)
            print(f"[arbor] WARNING: the kept tree was not refreshed: {exc}")


def _between(guard) -> None:
    """The iteration in flight is over: said on the guard where the run holds one, else on the heartbeat."""
    if guard is not None:
        guard.end()
    else:
        component.phase("between")


def _say_verdict(s: master.Session, guard, result: dict) -> None:
    """An iteration returned: the streak of failed passes ends, the iteration in flight is over, and its verdict
    is said."""
    s.failures.update(last="", count=0)
    _between(guard)
    print(f"[arbor] {result.get('decision')}: {result.get('change')} "
          f"→ {result.get('metric')}")


def _after_verdict(s: master.Session, iteration: int, result: dict) -> None:
    """What follows an iteration's verdict: the tree as the verdict leaves it, a revisit closed, and the
    verdict's events."""
    campaign, session_dir = s.campaign, s.session_dir
    container = campaign.config.get("docker_container", "")
    workspace = campaign.config.get("workspace_root", "")
    decided = str(result.get("decision") or "").lower()
    # The tree after the verdict (arbor/execute/kept.py): a KEEP or PROBE is the new kept point; a REVERT or a
    # NOT MEASURED iteration goes back to the last one, an INVALID's change noted first for the revisit phase.
    if container and workspace:
        try:
            done = kept.after_pass(container, campaign.config, session_dir, iteration, result)
            if done:
                print(f"[arbor] {done}")
        except Exception as exc:   # bookkeeping must not cost the verdict
            log.debug("the kept tree was not restored or recorded after a pass", exc_info=True)
            print(f"[arbor] WARNING: the kept tree was not restored or recorded: {exc}")
    # A revisit's verdict on the change it measured again (arbor/directions/revisit.py).
    try:
        closed = revisit.close(session_dir, iteration, result)
        if closed:
            print(f"[arbor] revisit: iteration {iteration} {closed['decision']}")
    except Exception as exc:   # the next pass closes it from the session's record
        log.debug("a revisit was not closed after its pass", exc_info=True)
        print(f"[arbor] WARNING: the revisit was not closed: {exc}")
    if decided in triggers.FIRED:
        s.fire(decided, iteration, change=result.get("change"), metric=result.get("metric"))
    if decided == "invalid" and str(result.get("reason") or "").startswith("agent did not run"):
        s.fire("agent_failed", iteration, reason=result.get("reason"))


def _failed_pass(s: master.Session, iteration: int, e: Exception, t_iter: float) -> bool:
    """A pass whose iteration raised: said, booked, and counted. Whether the run ends here (ABORTED.md is
    written). Called while the error is handled."""
    campaign, session_dir = s.campaign, s.session_dir
    print(f"[arbor] Iteration failed: {checkpoints.redact(str(e))}")
    # Arbor's own code raised before the verdict: the iteration is booked NOT MEASURED now, its change noted for
    # the revisit and the kept tree put back, and the next pass runs under the next number. Run again under the
    # same number, the change this attempt committed was never booked. One that raised after its row is booked
    # as it is.
    from arbor import outcome
    try:
        failed = master.book_without_verdict(campaign, session_dir, s.state_path, master.Unfinished(
            iteration, outcome.HARNESS_ERROR,
            f"Arbor's own code raised before iteration {iteration}'s verdict: {_words(e)}"[:600],
            started_at=t_iter, candidate_only=False))
        if failed is not None:
            print(f"[arbor] Iteration {iteration} is booked NOT MEASURED: its number is not run again")
            s.fire("invalid", iteration, change=failed.get("change"), metric=None)
            _keep_traceback(session_dir)
    except Exception as exc:   # noqa: BLE001 - the booking failed too: the repeat counter below still ends it
        # Raised while the iteration's own error is handled, so its chain holds that error: redacted as it is.
        log.debug("%s", checkpoints.redact(traceback.format_exc()))
        print(f"[arbor] WARNING: iteration {iteration} could not be booked after it failed: "
              f"{checkpoints.redact(str(exc))}")
    _same_failure(s, iteration, e)
    if (session_dir / "ABORTED.md").exists():
        print("[arbor] ABORTED.md — exiting.")
        s.exit_reason, s.exit_detail = _aborted_exit(session_dir)
        decisions.book_saved(session_dir)
        row_metrics.emit_rows(session_dir)
        return True
    return False


def _close_pass(s: master.Session, iteration: int, t_iter: float, guard) -> None:
    """After a pass: the choices and the metrics of its rows written once, the roll's or the flag KEEPs'
    bookkeeping, and the cumulative line."""
    campaign, session_dir, roll = s.campaign, s.session_dir, s.roll
    _between(guard)
    state = CampaignState.load(s.state_path)
    # The pass's rows are saved and final: the kept point and the revisit have had them. The choices its turns
    # declared are written beside what came of them (arbor/records/decisions.py), and what was booked is written to the
    # session's metrics (arbor/records/row_metrics.py), each once.
    decisions.book_saved(session_dir)
    row_metrics.emit_rows(session_dir)
    if roll:
        roll.after_iteration(iteration, t_iter, state)
    elif campaign.config.get("docker_container"):
        last = state.lessons[-1] if state.lessons else {}
        if last.get("iteration") == iteration and last.get("decision") == "KEEP":
            flag_keeps.mirror_workspace_config(campaign.config, session_dir, os.environ.get(
                "SLURM_JOB_ID") or "local")
    keeps = sum(1 for l in state.lessons if l.get("decision") == "KEEP")
    reverts = sum(1 for l in state.lessons if l.get("decision") == "REVERT")
    invalid = sum(1 for l in state.lessons if l.get("decision") == "INVALID")
    # INVALID is reported separately and on purpose. Folding not-measured
    # iterations into the REVERT count is what made a harness problem look
    # like a run of scientific failures.
    extra = f", {invalid} NOT MEASURED" if invalid else ""
    print(f"[arbor] Cumulative: {keeps} KEEPs, {reverts} REVERTs{extra}, "
          f"{_best_text(state, s.unit)}")


def _run_pass(s: master.Session, iteration: int, state: CampaignState) -> str:
    """One pass, the master's or a worker's: an iteration (arbor/policy/claude_loop/) and its bookkeeping.

    "next" after its cooldown; "again" when the map stopped the campaign or ended its round before the agent ran;
    "exit" on an interrupt or an abort."""
    _say_pass(s, iteration, state)
    _tree_before_pass(s, iteration, state)
    t_iter = time.time()
    # The iteration in flight, for a SIGTERM to book, and on the heartbeat: in both modes (arbor.host 2.8).
    guard = component.guard_of(s.held or {})
    if guard is not None:
        guard.begin(iteration, t_iter)
    else:
        component.phase("iteration", iteration=iteration)
    s.fire("iteration_start", iteration)
    try:
        # The iteration runs in this frame, where it always ran: it reads what an agent's client and the tools
        # give, and a call further down takes a value one level less deep.
        runner = _iteration_runner(s.campaign, s.session_dir)
        result = runner(s.config_path, s.arbor_root, str(s.session_dir), iteration)
        _say_verdict(s, guard, result)
        _after_verdict(s, iteration, result)
        if result.get("decision") in ("STOPPED", "ROUND_END", "SKIPPED", "HANDED_BACK"):
            # The map stopped the campaign, or ended its round, before the agent
            # ran (arbor/directions/), or a revisit's change no longer applied
            # (arbor/directions/revisit.py), or a host's share is worked out (--exit-at-handover): no iteration to time; the
            # loop's STOP check exits, its round-end check runs the A/B, the next revisit arms, or the worker hands
            # its share back.
            return "again"
    except KeyboardInterrupt:
        print("\n[arbor] Interrupted — exiting.")
        return _PASS_EXIT
    except Exception as e:  # noqa: BLE001 - the iteration is booked NOT MEASURED below, and the next pass goes on
        # The iteration ran the agent's client, which is given the gateway's key: its traceback is recorded only
        # through the engine's own redaction (which a linter does not read as recorded: the mark stays).
        log.debug("%s", checkpoints.redact(traceback.format_exc()))
        if _failed_pass(s, iteration, e, t_iter):
            return _PASS_EXIT
    _close_pass(s, iteration, t_iter, guard)
    print(f"[arbor] Cooling down {s.args.cooldown}s...")
    time.sleep(s.args.cooldown)
    return "next"


if __name__ == "__main__":
    sys.exit(main())
