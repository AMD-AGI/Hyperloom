# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: what a start clears and books of an unfinished pass: a stuck server, a stuck forge, an uncarried change, the tree, a pass without a verdict.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from arbor import component, lifecycle
from arbor.records import retraction
from arbor.state import CampaignState

from arbor.master.layout import _ABORTED_FILE, _BASH, _EVENT_KIND, _GROUP_WRITE, _STAMP, _UTF8

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.master")


def _print_makeup(campaign, arbor_root, review_gate) -> dict | None:
    """What the campaign is made of, at the top of the start's log (arbor/lifecycle/makeup.py): the same block ``arbor check``
    gives, as lines for a person; and the start's ``launch`` block, for its invocation record. It never stops a
    start: None when it could not be read."""
    from arbor.lifecycle import makeup
    from arbor.version import provenance

    try:
        block = makeup.of(campaign, arbor_root, review_gate)
        for line in makeup.table(block, provenance()).splitlines():
            print(f"[arbor] {line}", file=sys.stderr, flush=True)
        return makeup.launch(campaign, arbor_root, review_gate, block)
    except Exception as exc:  # the make-up is said for the reader: a start goes on without it
        _logger.debug("the campaign's make-up was not read for its lines", exc_info=True)
        print(f"[arbor] could not read the campaign's make-up: {exc}", file=sys.stderr, flush=True)
        return None


def _group_umask(session_dir) -> bool:
    """Under a group's shared storage, write what the group can read and write: the umask loses its group-write bit
    when the session directory is setgid and group-writable (a host's shared layout: directories 2775, files 664).

    A host may resume a run under another account of the same group. That account appends to the session's logs
    (``ledger.jsonl``, ``lifecycle.jsonl``, the trace) and replaces its files, and a file written 644 refuses it.
    Every child (the agents, the server, the bench) inherits the umask. True when it was changed."""
    import stat

    try:
        mode = os.stat(session_dir).st_mode
    except OSError:
        return False
    if not (mode & stat.S_ISGID and mode & stat.S_IWGRP):
        return False
    old = os.umask(0)
    os.umask(old & ~_GROUP_WRITE)
    if old & _GROUP_WRITE:
        print(
            f"[arbor] The session directory is a group's (setgid, group-writable): umask {old:03o} -> "
            f"{old & ~_GROUP_WRITE:03o}, so another account of the group can continue the run"
        )
    return bool(old & _GROUP_WRITE)


def _book_unfinished(campaign, session_dir: Path, state_path: Path) -> int | None:
    """A run stopped between an iteration's start and its verdict without a SIGTERM (a kill, a crash, a lost node)
    left no row for it: the next start books it NOT MEASURED, with the intent and change it declared at its commit
    (``component.CLAIM_FILE``, as a host's SIGTERM books it), so it is neither lost nor its number reused. Its commit
    is noted for the revisit and the kept tree put back at once, as after every NOT MEASURED iteration: the start
    leaves nothing of it for a pass to find.

    Only an iteration that committed its change: a pass that stopped before (its agent still working, a STOP found
    at its start) leaves no change to measure, and runs again under the same number. The iteration booked, or None."""
    import calendar

    from arbor import outcome

    started = lifecycle.last(session_dir, _EVENT_KIND, "iteration_start") or {}
    n = started.get("iteration")
    if not isinstance(n, int) or isinstance(n, bool) or not state_path.exists():
        return None
    # The phase watchdog's note, when it was what ended the run (component.stuck): which phase ran past its deadline.
    try:
        stuck = json.loads((Path(session_dir) / f"iter_{n}" / component.STUCK_FILE).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        stuck = {}
    why = stuck.get("why") if isinstance(stuck, dict) else None
    reason = (
        f"the run was stuck before iteration {n}'s verdict ({why}); the phase watchdog ended it, and the session "
        f"was started again"
        if why
        else f"the run stopped before iteration {n}'s verdict (no SIGTERM: a kill, a crash or a lost node), and "
        f"the session was started again"
    )
    try:
        at = calendar.timegm(time.strptime(started.get("at", ""), "%Y-%m-%dT%H:%M:%SZ"))
    except (TypeError, ValueError):
        at = 0.0
    # A death no handler saw, found at this start (arbor/outcome.py): nothing about the change, and it counts.
    result = book_without_verdict(
        campaign, session_dir, state_path, Unfinished(n, outcome.INTERRUPTED, reason, started_at=at)
    )
    if result is None:
        return None
    print(
        f"[arbor] Iteration {n} never got its verdict: booked NOT MEASURED ({str(result['change'])[:120]})"
        + (f": stuck, {why}" if why else "")
    )
    return n


def clear_stuck_server(campaign, session_dir: Path) -> str | None:
    """A run that ended because a server of Arbor's did not stop, started again once a person has cleared it: no
    server of Arbor's runs and the cards are free, so that ABORTED.md is set aside and the run goes on; its new name.
    None, and nothing moved, for any other stop, or while a server still runs or the cards are held: the run then
    ends again at once, saying so."""
    from arbor.policy import claude_loop

    aborted = Path(session_dir) / _ABORTED_FILE
    try:
        text = aborted.read_text(encoding=_UTF8, errors="replace")
    except OSError:
        return None
    if claude_loop.STUCK_MARK not in text:
        return None
    cfg = campaign.config
    container = cfg.get("docker_container", "")
    try:
        if claude_loop._own_server_runs(cfg, container) or claude_loop._lease_held(cfg, container, cfg.get("gpu_ids")):
            return None
    except Exception:  # what cannot be read is not known to be clear
        _logger.debug("whether a stuck server is gone was not read", exc_info=True)
        return None
    moved = Path(session_dir) / f"ABORTED-server-{time.strftime(_STAMP, time.gmtime())}.md"
    aborted.rename(moved)
    return moved.name


def clear_stuck_forge(campaign, session_dir: Path) -> str | None:
    """A run that ended because a kernel lane's forge did not stop (``forge_stuck``), started again once a person has
    cleared it: no forge of this session runs and the cards are free, so that ABORTED.md is set aside and the run goes
    on; its new name. None, and nothing moved, for any other stop, or while a forge still runs or the cards are held:
    the run then ends again at once, saying so."""
    from arbor import outcome
    from arbor.policy import claude_loop

    aborted = Path(session_dir) / _ABORTED_FILE
    if not aborted.exists() or (component.aborted_cause(session_dir) or (None, None))[0] != outcome.FORGE_STUCK:
        return None
    cfg = campaign.config
    container = cfg.get("docker_container", "")
    try:
        if _forge_runs(cfg, session_dir) or claude_loop._lease_held(cfg, container, cfg.get("gpu_ids")):
            return None
    except Exception:  # what cannot be read is not known to be clear
        _logger.debug("whether a stuck forge is gone was not read", exc_info=True)
        return None
    moved = Path(session_dir) / f"ABORTED-forge-{time.strftime(_STAMP, time.gmtime())}.md"
    aborted.rename(moved)
    return moved.name


def clear_uncarried(campaign, session_dir: Path) -> str | None:
    """A run that ended because a turn left content in a submodule of an editable tree (``change_uncarried``), started
    again once no submodule holds other content than Arbor recorded: a person put the submodule back as it was.
    That ABORTED.md is set aside and the run goes on; its new name. None, and nothing
    moved, for any other stop, while such content is still there, or when the trees cannot be looked at: the run then
    ends again at once, saying so."""
    from arbor import outcome
    from arbor.execute import trees as _trees

    aborted = Path(session_dir) / _ABORTED_FILE
    if not aborted.exists() or (component.aborted_cause(session_dir) or (None, None))[0] != outcome.CHANGE_UNCARRIED:
        return None
    cfg = campaign.config
    container = cfg.get("docker_container", "")
    if not container or component.server_on_host(campaign):
        return None
    try:
        moves = _trees.submodule_look(container, cfg, session_dir)
    except Exception:  # what cannot be read is not known to be clear
        _logger.debug("the submodules were not read for an uncarried stop", exc_info=True)
        return None
    held = [move for move in moves if move["change"] in ("edited", "new")]
    if held:
        for move in held:
            print(f"[arbor] {_trees.submodule_said(move)}", file=sys.stderr, flush=True)
        return None
    moved = Path(session_dir) / f"ABORTED-submodule-{time.strftime(_STAMP, time.gmtime())}.md"
    aborted.rename(moved)
    return moved.name


def _forge_runs(cfg: dict, session_dir) -> bool:
    """Whether a forge of this session still runs where the campaign's work runs: a pid a forge wrote
    (``<session>/forge/<rewrite>/forge.pid``) that is alive there and whose command names the session's forge
    directory. A pid file another node wrote names no process here, or by accident another's: the command is what
    says it is the forge. On another node the stop is then cleared by the cards alone."""
    from arbor import forge

    container = cfg.get("docker_container") or forge.ws.HOST
    mark = shlex.quote(forge.seen(cfg, session_dir, forge.where(session_dir)))
    for pid in sorted(forge.where(session_dir).glob("*/forge.pid")):
        file = shlex.quote(forge.seen(cfg, session_dir, pid))
        check = f'p=$(cat {file}) && kill -0 "$p" 2>/dev/null && tr "\\0" " " < "/proc/$p/cmdline" | grep -qF -- {mark}'
        if forge.quiet(container, [_BASH, "-c", check]) == 0:
            return True
    return False


def recover_tree(campaign, session_dir: Path, state_path: Path) -> None:
    """The tree as a pass's start leaves it, at the session's start too: an iteration whose row was booked and whose
    tree was never put back (a SIGTERM, a death between the two) is finished here, its NOT MEASURED change noted for
    the revisit first (arbor/execute/kept.py ``refresh``). So a start that runs no pass (its deadline passed, a STOP)
    still leaves the kept tree, and nothing waits for a pass that may never come."""
    from arbor.execute import kept as _kept
    from arbor.execute.workspace import recover_orphaned_commit

    cfg = campaign.config
    container, workspace = cfg.get("docker_container", ""), cfg.get("workspace_root", "")
    if not container or not workspace or not state_path.exists():
        return
    state = CampaignState.load(state_path)
    try:
        recover_orphaned_commit(container, workspace, state.iteration)
        # A retraction the last run began and did not book is finished first: read before it, its revert reads as a
        # tree to adopt (arbor/records/retraction.py ``repair``).
        retraction.repair(
            retraction.Run(state, campaign, container=container, workspace=workspace, session_dir=session_dir),
            save=lambda: state.save(state_path),
        )
        moved = _kept.refresh(container, cfg, session_dir, state.iteration + 1)
        if moved:
            print(f"[arbor] kept tree: {moved['line']}")
    except Exception as exc:  # the next pass's start tries again
        _logger.debug("the kept tree was not recovered at the start", exc_info=True)
        print(f"[arbor] WARNING: the kept tree was not recovered at the start: {exc}")


@dataclass(frozen=True)
class Unfinished:
    """An iteration that ended with no verdict, for ``book_without_verdict``: its number ``n``, what ended it (the
    outcome's ``symptom``) and the row's ``reason``; when it started, for the row's wall time.

    ``candidate_only``: an iteration that committed nothing books nothing, and runs again under its number (a death
    before the commit). Without it, it is booked as an iteration with no candidate, so that Arbor's own code raising
    again and again ends the run by the unmeasured streak."""

    n: int
    symptom: str
    reason: str
    started_at: float = 0.0
    candidate_only: bool = True


def _change_in_log(cfg: dict, n: int) -> str:
    """The change iteration ``n`` committed, by the workspace's log: for one killed between the commit and its
    claim. "" where there is no container's workspace, no such commit, or the log cannot be read."""
    if not (cfg.get("docker_container") and cfg.get("workspace_root")):
        return ""
    # Killed between the commit and its claim: the workspace's log names the change.
    try:
        from arbor.execute.workspace import git

        log = git(cfg["docker_container"], cfg["workspace_root"], "log", "-30", "--format=%s")
    except Exception:  # a workspace that cannot be read books nothing
        _logger.debug("the workspace's log was not read for an unfinished iteration", exc_info=True)
        log = ""
    return next((line.split(":", 1)[1].strip() for line in log.splitlines() if line.startswith(f"iter-{n}:")), "")


def _tree_after_booking(cfg: dict, session_dir: Path, n: int, result: dict) -> None:
    """The tree, as after a pass: the change noted for the revisit while its commit is still the head, then the kept
    tree put back."""
    from arbor.execute import kept as _kept

    if cfg.get("docker_container") and cfg.get("workspace_root"):
        try:
            done = _kept.after_pass(cfg["docker_container"], cfg, session_dir, n, result)
            if done:
                print(f"[arbor] {done}")
        except Exception as exc:  # the next pass's start finishes it
            _logger.debug("the kept tree was not restored after an iteration booked without a verdict", exc_info=True)
            print(f"[arbor] WARNING: the kept tree was not restored after iteration {n}: {exc}")


def book_without_verdict(campaign, session_dir: Path, state_path: Path, it: Unfinished) -> dict | None:
    """Book the iteration ``it``, which ended with no verdict: the process died (``interrupted``, found at the next
    start) or Arbor's own code raised (``harness_error``, booked by the driver at once). NOT MEASURED, with the
    change and intent it declared at its commit; its commit noted for the revisit and the kept tree put back, as
    after any NOT MEASURED iteration, so its number is never used again and nothing of it stays in the tree.

    The iteration's result, as a pass's; None when it is booked already, or has nothing to book
    (``Unfinished.candidate_only``)."""
    from arbor.policy import claude_loop

    n = it.n
    state = CampaignState.load(state_path)
    if n <= state.iteration or any(r.get("iteration") == n for r in state.lessons):
        return None
    claim = {}
    try:
        claim = json.loads((Path(session_dir) / f"iter_{n}" / component.CLAIM_FILE).read_text(encoding=_UTF8))
    except (OSError, ValueError):  # no claim was written: the change is looked for in the log below
        pass
    change = str(claim.get("change") or "") if isinstance(claim, dict) else ""
    change = change or _change_in_log(campaign.config, n)
    if not change and it.candidate_only:
        return None
    state.iteration_started = it.started_at
    state.iteration_notes = {}
    intent = str((claim or {}).get("claim_class") or "B") if isinstance(claim, dict) else "B"
    out = claude_loop._outcome(state, "measure" if change else "propose", it.symptom, candidate=bool(change))
    at = claude_loop._Pass(state, campaign.config, campaign.config.get("docker_container", ""), Path(session_dir), n)
    result = claude_loop._settle(
        out,
        at,
        claude_loop._Said(
            change[:200] or f"iteration {n} (no change was committed)", it.reason, intent if change else "PROBE"
        ),
    )
    _tree_after_booking(campaign.config, session_dir, n, result)
    return result


def _agent_model_line(config: dict) -> str | None:
    """The agents' model at start: the config's ``agent_model`` pins it for every turn (through ``ARBOR_AGENT_MODEL``,
    which the turns read), else that variable, else the CLI's default. Said once, and recorded on every lesson row
    (arbor/policy/prompts.py); before, which model ran was only in the transcripts."""
    from arbor.policy import prompts

    pinned = str(config.get("agent_model") or "").strip()
    if pinned:
        os.environ[prompts.MODEL_ENV] = pinned
        print(f"[arbor] Agent model: {pinned} (the config's agent_model, for every turn)")
    elif os.environ.get(prompts.MODEL_ENV, "").strip():
        pinned = os.environ[prompts.MODEL_ENV].strip()
        print(f"[arbor] Agent model: {pinned} ({prompts.MODEL_ENV}, for every turn)")
    else:
        print(
            "[arbor] Agent model: not pinned (the CLI's default); each lesson row records the models its turns ran on"
        )
    return pinned or None
