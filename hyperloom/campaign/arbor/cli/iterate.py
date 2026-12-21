# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""CLI entry point for the iteration loop.

Three subcommands that bracket the policy's creative work:

    python3 -m arbor iterate init   --config <path>
    python3 -m arbor iterate begin  --config <path> --session-dir <path> ...
    python3 -m arbor iterate gate   --config <path> --session-dir <path> ...

The harness owns the mechanics. The policy owns what to try.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import sys
import threading
import traceback
from pathlib import Path

log = logging.getLogger(__name__)

#: The file of a session's folder that holds its state.
_SESSION_FILE = "session.json"
#: The decision that takes a change back.
_REVERT = "REVERT"
#: The command that gates an iteration, and the flags more than one command takes.
_GATE = "gate"
_ITER_FLAG = "--iter"
_CHANGE_FLAG = "--change"
_CONFIG_FLAG = "--config"
_SESSION_DIR_FLAG = "--session-dir"


def _find_arbor_root(start: Path) -> Path:
    """Walk up from a path to find the directory containing packs/.

    ARBOR_ROOT, when set to a directory with packs/, wins: a config generated
    outside the checkout (a parallel lane's, in the run's store) has no packs/
    above it.
    """
    env = os.environ.get("ARBOR_ROOT")
    if env and (Path(env) / "packs").is_dir():
        return Path(env)
    p = start if start.is_dir() else start.parent
    for _ in range(10):
        if (p / "packs").is_dir():
            return p
        if p.parent == p:
            break
        p = p.parent
    return start.parent


def _load(config_path: str):
    from arbor.pack import load_campaign

    config_path = Path(config_path).resolve()
    arbor_root = _find_arbor_root(config_path)
    campaign = load_campaign(str(config_path), str(arbor_root))
    return campaign, arbor_root


def _require_state(session_dir: Path):
    """Load state, raising if session.json doesn't exist (missing = misconfigured path)."""
    from arbor.state import CampaignState

    p = session_dir / _SESSION_FILE
    if not p.exists():
        raise RuntimeError(
            f"session.json not found at {p} — run 'arbor iterate init' first, "
            "or check that --session-dir points to the right campaign directory."
        )
    return CampaignState.load(p)


#: How long a mark of the session tracer may hold the iteration, in seconds.
MARK_SECONDS = 10
#: The session tracer, loaded once a process from each checkout it is asked of.
_TRACERS: dict = {}


class _MarkRecord:
    """The debug record of a mark that failed: the error's type and the frames it passed through, never its words.

    A mark is given what a turn wrote (a hypothesis, a change's description) before the tracer redacts it, and an
    error raised on it can quote it. A record with the traceback ends in the error with its words; this one does
    not, as the tracer's own recorder does not (evals/arbor_trace.py). It is for this one catch: the harness's
    other recorded catches are of files and commands, and keep the error's words, which a person debugging needs.
    Held as ``_mark_logger``, and its one method named as a logger's: lint reads that call as a record."""

    def exception(self, what: str) -> None:
        """Record the error being handled, at DEBUG as the harness's other recorded catches are."""
        kind, _error, tb = sys.exc_info()
        log.debug("%s: %s\n%s", what, getattr(kind, "__name__", kind), "".join(traceback.format_tb(tb)))


_mark_logger = _MarkRecord()


def _tracer(arbor_root: Path):
    """The session tracer (``evals/arbor_trace.py``, a script outside the package), loaded once by its path. Its
    own lines (``[arbor-trace] mark ... recorded``) are said to nobody, as when the harness ran it as a process
    and dropped what it printed."""
    path = str(arbor_root / "evals" / "arbor_trace.py")
    if path not in _TRACERS:
        spec = importlib.util.spec_from_file_location("arbor_trace_in_process", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.print = lambda *said, **how: None
        _TRACERS[path] = module
    return _TRACERS[path]


def _trace_mark(arbor_root: Path, args: list[str]) -> None:
    """Record a mark with the session tracer. Best-effort — never fails the iteration, and never holds it longer
    than ``MARK_SECONDS``.

    The tracer is called in this process, on a thread of its own. Run as a process, it was lost whenever a
    Python interpreter took longer to start than the mark was given (15 s and more on a node whose Python is on
    shared storage, against ten), and only a debug record said so. A mark that has not ended in time is left to
    end by itself (the tracer waits for the trace file's lock); its row carries the time the mark was made, not
    the time it was written."""

    def mark() -> None:
        try:
            tracer = _tracer(arbor_root)
            tracer.handle_mark(tracer.build_parser().parse_args(["mark", *args]))
        except (Exception, SystemExit):  # a mark is an aid: the iteration runs without it (the parser exits)
            _mark_logger.exception("the session tracer's mark was not recorded")

    thread = threading.Thread(target=mark, name="arbor-trace-mark", daemon=True)
    thread.start()
    thread.join(MARK_SECONDS)
    if thread.is_alive():
        log.debug("the session tracer's mark had not ended after %s s: the iteration goes on", MARK_SECONDS)


def _seed_workspace(campaign, container: str, workspace: str) -> None:
    """Seed ``arbor/config.json`` inside the workspace and commit it (the KernelForge pattern): config-tier changes
    (env vars, flags) are then git-tracked alongside source patches, and ``has_changes()`` starts clean."""
    from arbor import component
    from arbor.execute.workspace import commit, has_changes, write_workspace_config

    write_workspace_config(
        container,
        workspace,
        component.seed_env(campaign.config),  # no GPU masks in component mode
        campaign.config.get("server_flags", ""),
    )
    if has_changes(container, workspace):
        try:
            commit(container, workspace, "chore: seed arbor/config.json baseline")
        except RuntimeError as e:
            if "nothing to commit" in str(e) or "no changes added" in str(e):
                print("[arbor] No real changes to commit (submodule noise) — continuing", file=sys.stderr)
            else:
                raise
    print(f"[arbor] Seeded workspace config: {workspace}/arbor/config.json", file=sys.stderr)


def _pin_validators(campaign, state, session_dir: Path, container: str) -> None:
    """Record the digests of the pack's protected files in ``state``, and keep their content under the session: what
    ``arbor repin`` diffs a moved one against (arbor/cli/repin.py)."""
    from arbor.measure.integrity import snapshot_digests
    from arbor.pack.loader import protected_paths

    # A pack that extends another is pinned in both directories: its own files and its base's.
    paths = protected_paths(campaign.pack, campaign.config.get("bench_script", ""))
    state.validator_digests = snapshot_digests(container, paths)
    try:
        from arbor.cli import repin

        repin.keep(session_dir, container, state.validator_digests)
    except Exception as exc:  # the pins are the digests; the copies only serve a later diff
        log.debug("the pinned validators' content was not kept", exc_info=True)
        print(
            f"[arbor] the pinned validators' content was not kept ({exc}): a repin shows digests, no diff",
            file=sys.stderr,
        )


def cmd_init(args: argparse.Namespace) -> int:
    from arbor.state import CampaignState

    campaign, arbor_root = _load(args.config)
    session_dir = campaign.session_root
    session_dir.mkdir(parents=True, exist_ok=True)

    state = CampaignState.from_campaign(campaign)
    from arbor.cli import review

    state.review = review.summary(session_dir)  # the approval, when the review gate ran

    container = campaign.config.get("docker_container", "")
    workspace = campaign.config.get("workspace_root", "")

    # Recover any orphaned iter-N commit ONLY on a genuinely fresh campaign
    # (no existing session.json). On an existing campaign, recover_orphaned_commit
    # with recorded_iteration=0 would revert ALL iter-N commits, destroying KEEPs.
    is_fresh = not (session_dir / _SESSION_FILE).exists()
    if container and workspace and is_fresh:
        from arbor.execute.workspace import recover_orphaned_commit

        recover_orphaned_commit(container, workspace, recorded_iteration=0)

    if container and workspace:
        _seed_workspace(campaign, container, workspace)

    protected = campaign.pack.validator.get("protected", [])
    if container and protected:
        _pin_validators(campaign, state, session_dir, container)

    state.save(session_dir / _SESSION_FILE)

    _trace_mark(
        arbor_root,
        [
            "session-start",
            _SESSION_DIR_FLAG,
            str(session_dir),
            _CONFIG_FLAG,
            str(args.config),
        ],
    )

    print(f"[arbor] Campaign initialized: {campaign.identity}", file=sys.stderr)
    print(f"[arbor] Session dir: {session_dir}", file=sys.stderr)
    print(f"[arbor] Metric: {state.metric_name} ({state.metric_direction}) {state.metric_unit}", file=sys.stderr)
    print(f"[arbor] Pack: {campaign.pack.name}", file=sys.stderr)
    return 0


def _map_ends_begin(moved, state, session_dir: Path) -> bool:
    """What the map's move means for ``begin``: True when the command ends here (the campaign stops, the worker
    hands its share back, or the round ends), after the state is saved and the reason is said."""
    if moved == "stop":
        state.save(session_dir / _SESSION_FILE)
        why = (session_dir / "STOP").read_text(errors="replace").strip() if (session_dir / "STOP").exists() else ""
        print(f"[arbor] Map: the campaign stops ({why or 'MAP_STOP.md'})", file=sys.stderr)
        return True
    if moved == "hand_back":
        # The host's share is worked out (arbor run --exit-at-handover): the worker hands it back before an agent runs.
        state.save(session_dir / _SESSION_FILE)
        print("[arbor] Map: every direction of the host's share is closed; the worker hands it back", file=sys.stderr)
        return True
    if moved == "round_end":
        # The map closed its round (arbor/launcher/rounds.py): the driver runs the A/B first.
        state.save(session_dir / _SESSION_FILE)
        print("[arbor] Map: the round ends; its A/B runs before the next iteration", file=sys.stderr)
        return True
    if moved == "revisit":
        # Every direction is closed, and this iteration measures a NOT MEASURED change once more (arbor/directions/revisit.py).
        print("[arbor] Map: every direction closed; this iteration is a revisit", file=sys.stderr)
    return False


def _escalate(args: argparse.Namespace, campaign, state, session_dir: Path, arbor_root: Path):
    """Start the map round's tier, then apply an escalation the state calls for, saved and marked; the escalation,
    or what ``check_escalation`` gave when there is none."""
    from arbor import directions

    levels = campaign.space.get("levels", [])
    # A map round starts where its top-ranked direction works (arbor/directions/), not at config by default.
    key_before = state.map_tier_key
    started = directions.start_tier(campaign, state, levels or None)
    if started:
        print(f"[arbor] Map: the round starts at tier {state.tier}, its top-ranked open direction's", file=sys.stderr)
    if started or state.map_tier_key != key_before:
        state.save(session_dir / _SESSION_FILE)
    escalation = state.check_escalation(levels)
    if escalation:
        state.apply_escalation(escalation)
        state.save(session_dir / _SESSION_FILE)  # save before anything that can raise
        _trace_mark(
            arbor_root,
            [
                "escalation",
                _ITER_FLAG,
                str(args.iter or state.iteration),
                "--null-streak",
                str(state.null_streak),
            ],
        )
        print(f"[arbor] Escalation: {state.tier} (forced)", file=sys.stderr)
    return escalation


def _mark_branch(args: argparse.Namespace, arbor_root: Path) -> None:
    """The session tracer's mark of an iteration's start, with what the command was told of it."""
    mark_args = ["branch"]
    if args.iter is not None:
        mark_args += [_ITER_FLAG, str(args.iter)]
    if args.branch_id:
        mark_args += ["--branch-id", args.branch_id]
    if args.tier:
        mark_args += ["--tier", args.tier]
    if args.hypothesis:
        mark_args += ["--hypothesis", args.hypothesis]
    _trace_mark(arbor_root, mark_args)


def cmd_begin(args: argparse.Namespace) -> int:
    from arbor.pack import render_program

    campaign, arbor_root = _load(args.config)
    session_dir = Path(args.session_dir).resolve()
    state = _require_state(session_dir)

    # The map first (arbor/directions/): a new map round resets the streaks
    # escalation reads, and a map that stops the campaign stops it here.
    from arbor import directions

    if _map_ends_begin(directions.advance(campaign, state, session_dir), state, session_dir):
        return 0

    escalation = _escalate(args, campaign, state, session_dir, arbor_root)

    program = render_program(campaign, state, str(arbor_root), escalation=escalation)

    _mark_branch(args, arbor_root)

    if not escalation:
        state.save(session_dir / _SESSION_FILE)

    print(program)
    print(
        f"[arbor] iter={state.iteration} tier={state.tier} best={state.best_metric} null_streak={state.null_streak}",
        file=sys.stderr,
    )
    return 0


def _cause(state, seen):
    """The row about to be recorded says its cause and whose fault it is: ``seen`` is the observation, or the outcome
    the gate already has for it (arbor/outcome.py). The outcome."""
    from arbor import outcome as oc

    out = oc.classify(seen) if isinstance(seen, oc.Obs) else seen
    state.iteration_notes["cause"], state.iteration_notes["by"] = out.cause, out.by
    return out


def _answer_revert(state, reason: str, said: str) -> None:
    """A REVERT that the gate never judged: its answer for the caller, and the line a person reads."""
    out = {"decision": _REVERT, "metric_value": 0.0, "delta_pct": 0.0, "reason": reason, "best": state.best_metric}
    print(json.dumps(out))
    print(f"[arbor] REVERT: {said}", file=sys.stderr)


def _no_change(args: argparse.Namespace, state, session_dir: Path, arbor_root: Path, tier: str) -> bool:
    """With nothing uncommitted in the workspace: True when the agent committed nothing for this iteration either,
    which is recorded, marked and answered as a REVERT with no candidate; False when the agent's own commit is
    there and the gate goes on to it."""
    from arbor import outcome as oc
    from arbor.execute.workspace import git as _git
    from arbor.state import Recorded

    try:
        last_msg = _git(args.container, args.workspace, "log", "-1", "--format=%s")
    except RuntimeError:
        last_msg = ""
    # If the agent committed for this iteration, the harness skips its own commit
    # and proceeds to gating. Otherwise, record a no-change REVERT.
    if last_msg.startswith(f"iter-{args.iter}:"):
        # Agent already committed — skip our commit, go straight to gate
        print(f"[arbor] Agent committed: {last_msg[:60]}", file=sys.stderr)
        return False
    metric_for_revert = state.best_metric if state.best_metric is not None else 0.0
    _cause(state, oc.Obs("propose", oc.NO_CHANGE, candidate=False))
    state.record_revert(
        Recorded(
            iteration=args.iter,
            metric=metric_for_revert,
            change=args.change,
            tier=tier,
            reason="no changes in workspace — agent made no diff",
            no_candidate=True,
        )
    )
    state.save(session_dir / _SESSION_FILE)
    _trace_mark(
        arbor_root,
        [
            _GATE,
            _ITER_FLAG,
            str(args.iter),
            "--decision",
            _REVERT,
            "--metric-value",
            str(metric_for_revert),
            "--delta-pct",
            "0",
            "--correctness",
            "pass",
            _CHANGE_FLAG,
            args.change,
        ],
    )
    _answer_revert(state, "no changes", "no changes in workspace")
    return True


def _out_of_scope(args: argparse.Namespace, state, session_dir: Path, tier: str) -> bool:
    """Scope enforcement on the committed change: True when a changed file escapes the workspace, which is recorded,
    reverted at once and answered as a REVERT."""
    from arbor import outcome as oc
    from arbor.execute.workspace import changed_files, revert
    from arbor.state import Recorded

    # git diff --name-only returns workspace-relative paths, so a valid change is one
    # that does NOT start with ".." (which would traverse above workspace_root).
    changed = changed_files(args.container, args.workspace)
    escaped = [f for f in changed if f.startswith(("..", "/"))]
    if not escaped:
        print(f"[arbor] Scope ok — {len(changed)} file(s): {changed[:3]}", file=sys.stderr)
        return False
    metric_for_revert = state.best_metric if state.best_metric is not None else 0.0
    reason = f"scope violation — edits outside workspace: {', '.join(escaped)}"
    _cause(state, oc.Obs("admit", oc.RULE))
    state.record_revert(
        Recorded(
            iteration=args.iter,
            metric=metric_for_revert,
            change=args.change,
            tier=tier,
            reason=reason,
        )
    )
    state.save(session_dir / _SESSION_FILE)
    revert(args.container, args.workspace)
    _answer_revert(state, reason, reason)
    return True


def _gate_or_revert(args: argparse.Namespace, campaign, state, session_dir: Path):
    """The full gate's result. A gate that raises before it decides leaves a clean workspace: the change is
    reverted, and the gate's own failure is the one raised."""
    from arbor.execute.workspace import revert
    from arbor.measure.runner import run_full_gate

    # Claude-reported metric: Claude ran the bench itself, saw output, debugged failures.
    # If Claude reported a metric in its DONE line, use it directly — skip the harness bench.
    # The harness still runs correctness independently (cheap, tamper-evident).
    reported_metric = getattr(args, "reported_metric", None)
    if reported_metric is not None:
        print(f"[arbor] Using Claude-reported metric: {reported_metric}", file=sys.stderr)

    try:
        return run_full_gate(
            campaign,
            state,
            str(session_dir),
            args.iter,
            reported_metric=reported_metric,
        )
    except Exception as gate_exc:
        # Gate raised before deciding — always revert so the workspace is clean.
        print(f"[arbor] Gate error: {gate_exc} — reverting workspace", file=sys.stderr)
        try:
            revert(args.container, args.workspace)
        except Exception as revert_exc:  # the gate's own failure is the one raised below
            log.debug("the revert after a gate error failed", exc_info=True)
            print(f"[arbor] Revert also failed: {revert_exc}", file=sys.stderr)
        raise gate_exc  # always re-raise the original gate failure


def _book_keep(args: argparse.Namespace, state, result, iter_dir: Path, tier: str) -> None:
    """A KEEP: its patch archived, then recorded. Archiving the diff is bookkeeping, as in the loop: a failure is
    said, and never overturns the gate's verdict."""
    from arbor.execute.workspace import save_patch
    from arbor.state import Recorded

    try:
        save_patch(args.container, args.workspace, str(iter_dir / "patch.diff"))
    except Exception as patch_exc:  # archiving the patch never overturns the verdict
        log.debug("the kept change's patch was not archived", exc_info=True)
        print(
            f"[arbor] WARNING: save_patch failed: {patch_exc} — keeping KEEP; patch archival does not affect "
            f"the verdict",
            file=sys.stderr,
        )
    state.record_keep(
        Recorded(
            iteration=args.iter,
            metric=result.metric_value,
            change=args.change,
            tier=tier,
        )
    )


def _book_invalid(args: argparse.Namespace, state, result, out, tier: str) -> None:
    """An INVALID. Not measured: the harness failed, so there is no evidence about the change. The tree is
    preserved and every counter left alone. A moved validator, which a person resolves, does not count toward the
    streak: ``out`` is the row's outcome, which says so."""
    from arbor import outcome as oc
    from arbor.state import Recorded

    streak = state.invalid_streak
    state.record_invalid(
        Recorded(
            iteration=args.iter,
            change=args.change,
            tier=tier,
            reason=result.reason,
        )
    )
    if out.streak == oc.HOLD:
        state.invalid_streak = streak


def _book_revert(args: argparse.Namespace, state, result, iter_dir: Path, tier: str) -> None:
    """A REVERT: recorded, and where the gate says so the tree is reverted, its patch archived first."""
    from arbor.execute.workspace import revert, save_patch
    from arbor.state import Recorded

    state.record_revert(
        Recorded(
            iteration=args.iter,
            metric=result.metric_value,
            change=args.change,
            tier=tier,
            reason=result.reason,
        )
    )
    if result.revert_tree:
        # Archive the diff BEFORE reverting. The revert itself is safe — `git revert` keeps the original commit in
        # history — but that history lives only in the container, and a container lives only on one node whose
        # docker store is not persistent. A REVERT can reject a primary WIN for a mechanical fault (a contaminated
        # secondary bar, a crashing correctness script), and its patch must outlive the node.
        # Best-effort on purpose: a REVERT must still revert even if the archive fails, so this never raises into
        # the control flow.
        try:
            save_patch(args.container, args.workspace, str(iter_dir / "rejected.patch"))
        except Exception as rej_exc:  # the revert goes on without the archive  # pragma: no cover
            log.debug("the rejected change's patch was not archived", exc_info=True)
            print(f"[arbor] could not archive rejected patch: {rej_exc}", file=sys.stderr)
        revert(args.container, args.workspace)


def _mark_verdict(arbor_root: Path, args: argparse.Namespace, result) -> None:
    """The session tracer's mark of the gate's verdict."""
    mark_args = [
        _GATE,
        _ITER_FLAG,
        str(args.iter),
        "--decision",
        result.decision,
        "--metric-value",
        str(result.metric_value),
        "--delta-pct",
        str(result.delta_pct),
        "--correctness",
        "pass" if result.correctness_passed else "fail",
        _CHANGE_FLAG,
        args.change,
    ]
    _trace_mark(arbor_root, mark_args)


def cmd_gate(args: argparse.Namespace) -> int:
    from arbor import outcome as oc
    from arbor.execute.workspace import commit, has_changes

    campaign, arbor_root = _load(args.config)
    session_dir = Path(args.session_dir).resolve()
    state = _require_state(session_dir)

    iter_dir = session_dir / f"iter_{args.iter}"
    tier = state.tier

    # No uncommitted changes — agent may have already committed (prompt says to commit)
    # or may have made no change at all. Check the last commit message to distinguish.
    if not has_changes(args.container, args.workspace) and _no_change(args, state, session_dir, arbor_root, tier):
        return 0

    sha = commit(args.container, args.workspace, f"iter-{args.iter}: {args.change}")
    print(f"[arbor] Committed: {sha[:12]}", file=sys.stderr)

    # Scope enforcement — revert immediately if any changed file escapes the workspace.
    if _out_of_scope(args, state, session_dir, tier):
        return 0

    result = _gate_or_revert(args, campaign, state, session_dir)

    # The row's cause and whose fault, as the loop books them (arbor/outcome.py): the classifier's reading of what the
    # gate saw, or of its judgement. This command decides nothing of its own.
    out = _cause(state, result.outcome or oc.Obs("judge", oc.JUDGED, judgement=result.verdict))
    if result.decision == "KEEP":
        _book_keep(args, state, result, iter_dir, tier)
    if result.decision == "INVALID":
        _book_invalid(args, state, result, out, tier)
    elif result.decision != "KEEP":
        _book_revert(args, state, result, iter_dir, tier)

    state.save(session_dir / _SESSION_FILE)

    _mark_verdict(arbor_root, args, result)

    out = {
        "decision": result.decision,
        "metric_value": result.metric_value,
        "delta_pct": round(result.delta_pct, 2),
        "reason": result.reason,
        "best": state.best_metric,
    }
    print(json.dumps(out))
    print(f"[arbor] {result.decision}: {result.reason}", file=sys.stderr)
    return 0


CONFIG_HELP = "the campaign config"
SESSION_HELP = "the campaign's session directory"
ITER_HELP = "the iteration's number; begin takes the session's next when it is left out"


def parser() -> argparse.ArgumentParser:
    """The command's parser, built without parsing (arbor/cli/payload.py makes its argv and schema)."""
    parser = argparse.ArgumentParser(
        prog="arbor iterate",
        description="Iteration loop — the harness mechanics.",
    )
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("init", help="Initialize a new campaign")
    p.add_argument(_CONFIG_FLAG, required=True, help=CONFIG_HELP)

    p = sub.add_parser("begin", help="Start an iteration — render program, check escalation")
    p.add_argument(_CONFIG_FLAG, required=True, help=CONFIG_HELP)
    p.add_argument(_SESSION_DIR_FLAG, required=True, help=SESSION_HELP)
    p.add_argument(_ITER_FLAG, type=int, default=None, help=ITER_HELP)
    p.add_argument("--branch-id", default=None, help="the branch's id, for the session tracer's mark")
    p.add_argument("--tier", default=None, help="the escalation tier, for the session tracer's mark")
    p.add_argument("--hypothesis", default=None, help="the iteration's hypothesis, for the session tracer's mark")

    p = sub.add_parser(_GATE, help="Gate the agent's work — commit, measure, keep/revert")
    p.add_argument(_CONFIG_FLAG, required=True, help=CONFIG_HELP)
    p.add_argument(_SESSION_DIR_FLAG, required=True, help=SESSION_HELP)
    p.add_argument("--container", required=True, help="the container the served tree runs in")
    p.add_argument("--workspace", required=True, help="the served tree (a git repository), as the container sees it")
    p.add_argument(_ITER_FLAG, type=int, required=True, help=ITER_HELP)
    p.add_argument(_CHANGE_FLAG, required=True, help="what the iteration changed, in one line: its commit's subject")
    p.add_argument(
        "--reported-metric",
        type=float,
        default=None,
        help="Metric value reported by the agent (skips reading bench_output.json)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    args = ap.parse_args(argv)

    if args.cmd == "init":
        return cmd_init(args)
    if args.cmd == "begin":
        return cmd_begin(args)
    if args.cmd == _GATE:
        return cmd_gate(args)

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
