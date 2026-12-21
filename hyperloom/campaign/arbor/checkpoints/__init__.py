# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints: a session's state at every pass boundary, immutable and verified; ``restore`` lays one into a workspace
on any node; ``pause`` stops a campaign at the next boundary; ``fork`` starts an isolated session from one.

- **When:** the driver writes one after every pass and after a round end (``write_safely``), unless the config says
  ``"checkpoints": false``; ``checkpoint create`` writes one on demand, and a pause writes ``pause-NNNN``. Writing never
  stops a run: a failure is printed, as for ``landed.patch``.
- **Where:** ``<session>/checkpoints/``:
  - ``objects/<sha256>``: each file's bytes, zlib-compressed, named by the sha256 of its bytes. An object cannot change
    unseen: ``verify`` recomputes every digest. A file that did not change costs nothing.
  - ``NNNN.json`` (``arbor.checkpoint/2``): the checkpoint after iteration NNNN, written atomically, with ``id``, the
    digest of its own content. A later write at the same iteration (a round end, a pause) replaces it.
  - ``names/<name>.json``: a named checkpoint, a frozen copy of its manifest, never replaced (``create --name``,
    ``pause-NNNN``, a fork's ``fork``).
  - ``LATEST``; ``restores.jsonl``, each restore.
- **What a checkpoint holds:**
  - ``state``: the session's files rewritten in place (``STATE_FILES``); ``logs``: each append-only log's byte length;
    ``packages``: the landed packages as the last KEEP captured them;
  - ``tree``: the served tree against the root (``tree.patch``, with the change a NOT MEASURED iteration carries;
    ``scratch.patch``; the live ``arbor/config.json``; ``outside.json``) and ``root_tree``, the root commit's tree hash;
  - ``history``: the root commit's raw object and a bundle of ``root..HEAD``, so ``restore`` rebuilds the exact
    ``HEAD``, commit for commit, in another container made from the same image;
  - ``prompts``: the campaign config (secrets redacted), ``pack.yaml``, the agent's and critic's templates in use
    (``arbor/policy/prompts.py``), and their digests;
  - ``dossier``: the dossier's files, which live in the Arbor checkout and are campaign state all the same;
  - ``fingerprint`` (model, framework, image, point, pack, objective, root tree, agent model, and the host:
    its CPU tuning, kernel and ``amdgpu`` driver, so a checkpoint resumed or forked elsewhere can be told from
    where its numbers were taken), ``bars``, and ``parent`` (a fork's lineage, from ``fork.json``).
- **Never a secret:** the captured config is redacted by key and by value shape (``redact``); a tree whose patches or
  live config hold a credential-shaped value is not captured (``tree_error`` says where), so it cannot be restored.
- **Compatibility:** a session's format is its latest checkpoint's ``session_format``, or 0 without one.
  ``version.CONTINUES["session"]`` is the range this Arbor continues; ``refusals`` refuses a session outside it at
  start, and ``restore`` and ``fork`` a checkpoint outside it.
- **The session lock** (``session.lock``): a driver holds it exclusive for its life, so one driver runs a session; a
  second waits a minute (``HOLD_WAIT_S``), then exits 73. ``create``, ``restore`` and ``fork`` take it exclusive too,
  so they refuse while a driver runs on that session.

    python3 -m arbor restore --config C [--checkpoint REF] [--force]
    python3 -m arbor pause (--config C | --session D) [--reason TEXT]
    python3 -m arbor checkpoint list|show|verify|create|fork ...     (REF: an iteration, a name, or latest)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import hashlib as hashlib
import logging as logging
import os as os
import re as re
import shutil as shutil
import socket as socket
import tempfile as tempfile
import time as time
import zlib as zlib
from dataclasses import dataclass as dataclass

# Every name of every part, given back by an import: `arbor.checkpoints.<name>` is the part's own object.
from arbor.checkpoints.layout import (
    log as log,
    _SESSION_FILE as _SESSION_FILE,
    _SCRATCH_PATCH as _SCRATCH_PATCH,
    _COMPONENT_FILE as _COMPONENT_FILE,
    _POLICY_EXACT as _POLICY_EXACT,
    _UTF8 as _UTF8,
    _SHA256_PREFIX as _SHA256_PREFIX,
    _LATEST as _LATEST,
    _REPLACE as _REPLACE,
    _REV_PARSE as _REV_PARSE,
    _GIT as _GIT,
    _HEAD as _HEAD,
    _PACK_FILE as _PACK_FILE,
    _PACK_ATTR as _PACK_ATTR,
    _ISO_UTC as _ISO_UTC,
    _RESET as _RESET,
    _HARD as _HARD,
    _DOSSIER_KEEP as _DOSSIER_KEEP,
    _TREE_PATCH as _TREE_PATCH,
    _FORK as _FORK,
    SCHEMA as SCHEMA,
    FORK_SCHEMA as FORK_SCHEMA,
    DIR as DIR,
    OBJECTS as OBJECTS,
    LATEST as LATEST,
    RESTORES as RESTORES,
    NAMES as NAMES,
    LOCK as LOCK,
    PAUSE as PAUSE,
    PAUSED as PAUSED,
    FORK as FORK,
    EXIT_PAUSED as EXIT_PAUSED,
    STATE_FILES as STATE_FILES,
    LOGS as LOGS,
    TRANSIENT as TRANSIENT,
    FORK_LEAVES_STATE as FORK_LEAVES_STATE,
    FORGE_DIR as FORGE_DIR,
    FORGE_WORKSPACE as FORGE_WORKSPACE,
    FORGE_CARRIED as FORGE_CARRIED,
    FORGE_CARRIED_SCHEMA as FORGE_CARRIED_SCHEMA,
    RESETTABLE as RESETTABLE,
    POLICIES as POLICIES,
    BAR_FIELDS as BAR_FIELDS,
    NAME as NAME,
    Refused as Refused,
)
from arbor.checkpoints.redaction import (
    SECRET_KEY as SECRET_KEY,
    SECRET_VALUE as SECRET_VALUE,
    NOT_SECRETS as NOT_SECRETS,
    REDACTED as REDACTED,
    _not_secret_spans as _not_secret_spans,
    _inside as _inside,
    redact as redact,
    secret_spans as secret_spans,
    secrets_in as secrets_in,
)
from arbor.checkpoints.store import (
    _put as _put,
    _get as _get,
    _write_json as _write_json,
    digest_of as digest_of,
    _objects_of as _objects_of,
    numbers as numbers,
    names as names,
    load as load,
    label as label,
    session_format as session_format,
    refusals as refusals,
    verify as verify,
)
from arbor.checkpoints.lock import (
    _flock as _flock,
    _open_lock as _open_lock,
    HOLD_WAIT_S as HOLD_WAIT_S,
    HOLD_POLL_S as HOLD_POLL_S,
    _holder as _holder,
    hold_session as hold_session,
    release_session as release_session,
    driver_holding as driver_holding,
    exclusive as exclusive,
)
from arbor.checkpoints.writing import (
    _git_dir as _git_dir,
    _history as _history,
    _scratch as _scratch,
    _unchanged as _unchanged,
    _refuse_secrets as _refuse_secrets,
    _tree as _tree,
    _prompts as _prompts,
    _dossier as _dossier,
    _fingerprint as _fingerprint,
    _platform_fingerprint as _platform_fingerprint,
    _agent_model as _agent_model,
    _bars as _bars,
    Of as Of,
    _session_into as _session_into,
    _tree_into as _tree_into,
    _provenance_into as _provenance_into,
    _named as _named,
    write as write,
    write_safely as write_safely,
)
from arbor.checkpoints.restoring import (
    _restore_history as _restore_history,
    DOSSIER_STATES as DOSSIER_STATES,
    DOSSIER_CHOICES as DOSSIER_CHOICES,
    _restore_dossier as _restore_dossier,
    _Into as _Into,
    _restorable as _restorable,
    _to_root as _to_root,
    _laid as _laid,
    _verified as _verified,
    _packages_into as _packages_into,
    _links_into as _links_into,
    _dossier_into as _dossier_into,
    restore_into as restore_into,
    _record as _record,
)
from arbor.checkpoints.pausing import (
    request_pause as request_pause,
    pause_requested as pause_requested,
    pause_now as pause_now,
)
from arbor.checkpoints.forking import (
    _state_copied as _state_copied,
    _logs_copied as _logs_copied,
    _the_runs as _the_runs,
    _evidence_copied as _evidence_copied,
    _copy_session as _copy_session,
    _RUN_RECORDS as _RUN_RECORDS,
    FORK_KEEPS_OF_HOST as FORK_KEEPS_OF_HOST,
    _whose_keeps as _whose_keeps,
    _own_first_start as _own_first_start,
    _mark_carried_forges as _mark_carried_forges,
    _apply_policy as _apply_policy,
    _note as _note,
    Asked as Asked,
    AS_IT_IS as AS_IT_IS,
    _Fork as _Fork,
    _fork_from as _fork_from,
    _own_dossier as _own_dossier,
    _profile_into as _profile_into,
    _dossier_from as _dossier_from,
    _objects_from as _objects_from,
    _lineage as _lineage,
    _fork_words as _fork_words,
    fork as fork,
    fork_says as fork_says,
)


_OPT_CONFIG = "--config"
_STORE_TRUE = "store_true"
_HELP_CONFIG = "the campaign's config"
_ACTION_LIST = "list"
_ACTION_VERIFY = "verify"
_ACTION_CREATE = "create"
#: This command's name in a session's record of who steered it.
_COMMAND = "checkpoint"


# ── commands ──────────────────────────────────────────────────────────────────────────────────────────────────────────


def _session_arg(args) -> Path:
    if getattr(args, "session", None):
        return Path(args.session)
    from arbor import master

    return Path(master.session_of(args.config))


def _ref(value):
    return None if value in (None, _LATEST) else (int(value) if str(value).isdigit() else value)


def restore_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arbor restore", description="Lay a checkpoint of the config's session into its workspace, on any node."
    )
    p.add_argument(_OPT_CONFIG, required=True, help="the campaign's config: its session, container and workspace")
    p.add_argument("--checkpoint", default=None, help="the checkpoint: an iteration, a name, or latest (the default)")
    p.add_argument(
        "--force",
        action=_STORE_TRUE,
        help="restore onto another image's tree, reset a workspace that is not at its root first, and "
        "put the checkpoint's dossier in place of a different one",
    )
    p.add_argument(
        "--dossier",
        choices=DOSSIER_CHOICES,
        default=_DOSSIER_KEEP,
        help="when the checkout's dossier differs from the checkpoint's: keep it (the default), or take "
        "the checkpoint's, the checkout's own moved aside and never deleted. `checkpoint` writes "
        "into the Arbor checkout: for the campaign that is being continued, on a checkout it does "
        "not share with another",
    )
    p.add_argument("--json", action=_STORE_TRUE, help="what was done, as JSON")
    return p


def _steered(session, args, command: str) -> None:
    """The command's own invocation record (arbor/cli/payload.py ``steered``): who steered the session, and how."""
    from arbor.cli import payload

    payload.steered(session, args, command)


def main_restore(argv: list[str] | None = None) -> int:
    """``python3 -m arbor restore``."""
    args = restore_parser().parse_args(argv)
    from arbor import master
    from arbor.pack import load_campaign

    try:
        root = str(master._find_arbor_root(Path(args.config).resolve()))
        campaign = load_campaign(str(Path(args.config).resolve()), root)
        session = campaign.session_root
        with exclusive(session, "restore"):
            done = restore_into(
                Of(campaign.config, session, campaign, root), _ref(args.checkpoint), args.force, dossier=args.dossier
            )
    except Refused as exc:
        print(f"[arbor] restore refused: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"[arbor] restore failed: {exc}", file=sys.stderr)
        return 1
    # Recorded once the checkpoint is laid, also when the tree then differs from it (exit 1): the workspace changed.
    _steered(session, args, "restore")
    if args.json:
        print(json.dumps(done, indent=1, sort_keys=True))
    else:
        print(
            f"[arbor] checkpoint {done['checkpoint']:04d} (iteration {done['iteration']}): {done['action']}; "
            f"HEAD {str(done['head_before'])[:12]} -> {str(done['head_after'])[:12]}"
            + ("; exact" if done.get("exact") else "")
            + ("" if done.get("verified", True) else "; WARNING: the restored tree differs from the checkpoint's")
            + (f"; {done['dossier']}" if done.get("dossier") else "")
        )
    return 0 if done.get("verified", True) else 1


def pause_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arbor pause",
        description="Pause a campaign at its next pass boundary: its "
        "server stopped, a checkpoint named pause-NNNN, exit 76. `arbor run` continues it.",
    )
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument(_OPT_CONFIG, help=_HELP_CONFIG)
    where.add_argument("--session", help="the campaign's session directory")
    p.add_argument("--reason", default="", help="why, for the record")
    p.add_argument("--cancel", action=_STORE_TRUE, help="take back a pause not yet acted on")
    return p


def main_pause(argv: list[str] | None = None) -> int:
    """``python3 -m arbor pause``."""
    args = pause_parser().parse_args(argv)
    try:
        session = _session_arg(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"[arbor] pause: {exc}", file=sys.stderr)
        return 2
    if not session.is_dir():
        print(f"[arbor] pause: no session at {session}", file=sys.stderr)
        return 2
    if args.cancel:
        existed = (session / PAUSE).exists()
        with contextlib.suppress(OSError):
            (session / PAUSE).unlink()
        if existed:  # a cancel of no pause did nothing: the records are what was done
            _steered(session, args, "pause")
        print(f"[arbor] pause {'taken back' if existed else 'was not asked'}: {session}")
        return 0
    request_pause(session, args.reason)
    _steered(session, args, "pause")
    print(f"[arbor] pause asked: {session / PAUSE}. The driver pauses after the iteration in flight.")
    return 0


ACTIONS = {
    "list": "every checkpoint, its names and the session's lineage",
    "show": "one checkpoint's manifest",
    "verify": "check a checkpoint's objects, digests and format, and that it holds no credential",
    "create": "write a checkpoint now, optionally named (no driver may be running on the session)",
    "fork": "a new session from a checkpoint, in its own workspace",
}


def _action_args(s: argparse.ArgumentParser, name: str) -> None:
    """``name``'s arguments on ``s``: the subcommand's, and the payload's parser's (arbor/cli/payload.py)."""
    if name in (_ACTION_LIST, "show", _ACTION_VERIFY):
        where = s.add_mutually_exclusive_group(required=True)
        where.add_argument(_OPT_CONFIG, help=_HELP_CONFIG)
        where.add_argument("--session", help="the session directory")
        if name != _ACTION_LIST:
            s.add_argument("checkpoint", nargs="?", default=None, help="an iteration, a name, or latest")
        if name == _ACTION_VERIFY:
            s.add_argument("--all", action=_STORE_TRUE, help="every checkpoint and name")
        return
    if name == _ACTION_CREATE:
        s.add_argument(_OPT_CONFIG, required=True, help=_HELP_CONFIG)
        s.add_argument("--name", default=None, help="a name that pins it (letters, digits, . _ -)")
        s.add_argument("--reason", default="", help="why, for the record")
        return
    s.add_argument("--from", dest="source", required=True, help="the parent: its session directory, or its config")
    s.add_argument("--checkpoint", default=None, help="the parent's checkpoint: an iteration, a name, or latest")
    s.add_argument(
        _OPT_CONFIG, required=True, help="the fork's config: its own session_root, container, workspace and dossier"
    )
    s.add_argument("--branch", default=None, help="the branch's id (default: the session directory's name)")
    s.add_argument(
        "--fork-policy",
        choices=POLICIES,
        default=_POLICY_EXACT,
        help="exact (the default): bars, counters and map kept; exploratory: also --directions, --reset",
    )
    s.add_argument("--directions", default=None, help="exploratory: a map (directions.json) in place of the parent's")
    s.add_argument(
        "--reset",
        action="append",
        default=[],
        metavar="COUNTER",
        help=f"exploratory: set a scheduling counter to 0 ({', '.join(RESETTABLE)}, or all); repeatable",
    )
    s.add_argument(
        "--prompt-profile",
        default=None,
        help="a directory with claude_loop_prompt.md and/or critic_prompt.md, copied into the fork",
    )
    s.add_argument(
        "--no-restore",
        action=_STORE_TRUE,
        help="do not restore the tree into the fork's workspace now (`arbor restore` later)",
    )
    s.add_argument(
        "--force",
        action=_STORE_TRUE,
        help="share the parent's workspace or dossier, or restore onto another image's tree",
    )


def parser() -> argparse.ArgumentParser:
    """``arbor checkpoint``: list, show, verify, create, fork."""
    p = argparse.ArgumentParser(
        prog="arbor checkpoint",
        description="A session's checkpoints: list, show, verify, create one now, or fork a new session from one.",
    )
    sub = p.add_subparsers(dest="action", required=True)
    for name, text in ACTIONS.items():
        _action_args(sub.add_parser(name, help=text, description=text), name)
    return p


def action_parser(action: str) -> argparse.ArgumentParser:
    """One action's parser on its own, for a payload (arbor/cli/payload.py)."""
    if action not in ACTIONS:
        raise ValueError(f"checkpoint: `action` must be one of {', '.join(ACTIONS)}, not {action!r}")
    p = argparse.ArgumentParser(prog=f"arbor checkpoint {action}", description=ACTIONS[action])
    _action_args(p, action)
    return p


def _list(session: Path) -> list[str]:
    lines = []
    lineage = None
    with contextlib.suppress(OSError, ValueError):
        lineage = json.loads((session / FORK).read_text(encoding=_UTF8))
    if lineage:
        par = lineage.get("parent") or {}
        lines.append(
            f"fork {lineage.get('branch_id')} of {par.get('session')} at checkpoint "
            f"{int(par.get('checkpoint') or 0):04d} ({lineage.get('policy')})"
        )
    by_number, named = {}, names(session)
    for nm, rec in named.items():
        by_number.setdefault(int(rec.get("checkpoint", 0)), []).append(nm)
    for n in numbers(session):
        _, doc = load(session, n) or (n, {})
        # A name is on this line only when it names this checkpoint: one written again since has another id, and the
        # name is listed below as frozen.
        here = sorted(nm for nm in by_number.get(n, []) if named[nm].get("id") == doc.get("id"))
        tree = doc.get("tree") or {}
        lines.append(
            f"{n:04d}  format {doc.get('session_format')}  {doc.get('at', '')}  "
            f"head {str(tree.get('head', ''))[:12] or '-'}  {str(doc.get('id', ''))[:19]}"
            + (f"  names: {', '.join(here)}" if here else "")
        )
    for nm, rec in sorted(names(session).items()):
        if int(rec.get("checkpoint", 0)) not in numbers(session) or (load(session, rec.get("checkpoint")) or (0, {}))[
            1
        ].get("id") != rec.get("id"):
            lines.append(
                f"  {nm}: iteration {int(rec.get('checkpoint', 0)):04d}, {str(rec.get('id', ''))[:19]} (frozen)"
            )
    return lines


def _fork_asked(args) -> int:
    """``checkpoint fork``: the fork made as the command's words ask, and what it did, printed."""
    src = Path(args.source)
    if src.is_file():
        from arbor import master

        src = Path(master.session_of(str(src)))
    asked = Asked(
        args.branch,
        args.fork_policy,
        args.directions,
        args.reset,
        args.prompt_profile,
        restore=not args.no_restore,
        force=args.force,
    )
    done = fork(src, _ref(args.checkpoint), args.config, asked)
    _steered(done["session"], args, _COMMAND)  # in the fork: where it came from, and who made it
    print(json.dumps(done, indent=1, sort_keys=True))
    print(
        f"[arbor] fork {done['branch_id']}: session {done['session']}, next iteration "
        f"{done['next_iteration']}"
        + (f"; restore refused: {done['restore_refused']}" if done.get("restore_refused") else ""),
        file=sys.stderr,
    )
    for line in fork_says(done):
        print(f"[arbor] fork: {line}", file=sys.stderr)
    return 0


def _create_asked(args) -> int:
    """``checkpoint create``: a checkpoint of the session as it stands, under the name the command gives."""
    from arbor import master
    from arbor.pack import load_campaign
    from arbor.state import CampaignState

    root = str(master._find_arbor_root(Path(args.config).resolve()))
    campaign = load_campaign(str(Path(args.config).resolve()), root)
    session = Path(campaign.session_root)
    with exclusive(session, "checkpoint create"):
        iteration = CampaignState.load(session / _SESSION_FILE).iteration
        path = write(
            Of(campaign.config, session, campaign, root),
            iteration,
            name=args.name,
            reason=args.reason or _ACTION_CREATE,
        )
    doc = json.loads(path.read_text(encoding=_UTF8))
    _steered(session, args, _COMMAND)
    print(
        f"[arbor] checkpoint {iteration:04d} {doc['id'][:19]}"
        + (f" named {args.name}" if args.name else "")
        + (f"; the tree is not captured: {doc['tree_error']}" if doc.get("tree_error") else "")
    )
    return 0


def _show_asked(session: Path, args) -> int:
    """``checkpoint show``: one checkpoint's manifest; 1 when the session has none of that name."""
    found = load(session, _ref(args.checkpoint))
    if not found:
        print(f"no checkpoint {label(args.checkpoint)}", file=sys.stderr)
        return 1
    print(json.dumps(found[1], indent=1, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    """``python3 -m arbor checkpoint ...`` (and ``python3 -m arbor.checkpoints``)."""
    args = parser().parse_args(argv)
    try:
        if args.action == _FORK:
            return _fork_asked(args)
        if args.action == _ACTION_CREATE:
            return _create_asked(args)
        session = _session_arg(args)
        if args.action == _ACTION_LIST:
            print("\n".join(_list(session)) or "no checkpoints")
            return 0
        if args.action == "show":
            return _show_asked(session, args)
        if args.action == _ACTION_VERIFY:
            refs = [*numbers(session), *names(session)] if args.all else [_ref(args.checkpoint)]
            bad = 0
            for ref in refs:
                n, doc, problems = verify(session, ref)
                print(
                    f"{label(ref)}: "
                    + ("ok " + str(doc.get("id", ""))[:19] if not problems else "FAILED: " + "; ".join(problems))
                )
                bad += bool(problems)
            return 1 if bad else 0
    except Refused as exc:
        print(f"[arbor] checkpoint {args.action} refused: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"[arbor] checkpoint {args.action} failed: {exc}", file=sys.stderr)
        return 1
    return 2
