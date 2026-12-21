# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom inspect``: find the session directory and start the Inspector on it, with ``--narrate`` on the LLM the
run itself asks, taken from the environment as a run takes it."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from hyperloom.inspector.server import ServeOptions, serve
from hyperloom.inspector.watcher import WatchOptions
from hyperloom.session.layout import SessionLayout
from hyperloom.session.environment import EnvironmentIncomplete, load_operator_env, single_call

COMMAND = "inspect"
_SEARCH_DEPTH = 3
#: The argparse action of a switch, an option that takes no value and is on when given.
SWITCH = "store_true"


def _manifest(path: Path) -> Path:
    """What a ``hyperloom run`` session directory holds from its first act on."""
    return SessionLayout(path).manifest


def resolve_session_dir(path: Path) -> Path:
    """Return *path* if it is a session, else the one up to three levels below it whose manifest was written last.

    This lets ``--session-dir`` take the workspace or ``<workspace>/<model>`` as well as a session. Raises
    ``FileNotFoundError`` when there is none.
    """
    path = path.expanduser().absolute()
    if not path.is_dir():
        raise FileNotFoundError(f"not a directory: {path}")
    if _manifest(path).is_file():
        return path
    found: list[Path] = []
    level = [path]
    for _ in range(_SEARCH_DEPTH):
        level = [c for p in level for c in _subdirs(p)]
        found.extend(c for c in level if _manifest(c).is_file())
    if not found:
        raise FileNotFoundError(f"no session ({_manifest(path).name}) at or up to {_SEARCH_DEPTH} levels below {path}")
    return max(found, key=lambda p: (_manifest(p).stat().st_mtime, p.name))


def _subdirs(path: Path) -> list[Path]:
    try:
        return [c for c in path.iterdir() if c.is_dir() and not c.name.startswith(".")]
    except OSError:
        return []


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """The ``inspect`` command and its options."""

    insp = commands.add_parser(COMMAND, help="Serve a read-only web view of a live or finished session.")
    insp.add_argument(
        "--session-dir",
        type=Path,
        required=True,
        help="Session directory, or a directory above sessions (the workspace, or <workspace>/<model>): the session "
        "below it whose manifest was written last is used.",
    )
    insp.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address. Default: 127.0.0.1; reach it from a laptop with kubectl port-forward. The Inspector has "
        "no authentication. The wildcard address 0.0.0.0 serves requests whose Host names localhost, as a "
        "port-forward's does, and so serves the session's prompts, logs and artifacts to any client on the network "
        "that sends that Host. Another address serves them to anyone who can reach it. A warning says so.",
    )
    insp.add_argument("--port", type=int, default=8765, help="Port. Default: 8765.")
    insp.add_argument(
        "--replay",
        action=SWITCH,
        help="Replay the session on a virtual clock from its start. A replay shows no claims, and the report only "
        "once the clock passes its close.",
    )
    insp.add_argument("--speed", type=float, default=1.0, help="Replay speed factor. Default: 1.0.")
    insp.add_argument(
        "--narrate",
        action=SWITCH,
        help="Turn the narrator on: it asks the LLM a run in this environment would use (the environment filled from the "
        "checkout's .env and the kernel-agent env file, as a run fills it) to summarize the session at the clock, "
        "explain a test, branch, commit, decision or judge call, and answer questions; the page asks for a summary "
        "on refresh and, once the viewer ticks auto, when its panel opens and on a phase change. The session data it "
        "sends is masked; the viewer's question and focus are sent as typed. Off by default: without it the "
        "Inspector reads no LLM setting and calls no LLM.",
    )
    insp.add_argument("--verbose", "-v", action="count", default=0, help="Verbose logging (-v INFO, -vv DEBUG)")


def main(args: argparse.Namespace) -> int:
    """Serve the Inspector until interrupted: 2 when there is no session, 1 when ``--narrate`` finds the environment
    incomplete or it cannot listen. The environment is filled before any thread starts: filling it changes the process
    environment and redirects stdout while it runs."""
    logging.basicConfig(
        level=logging.WARNING - 10 * min(args.verbose, 2), format="%(asctime)s %(name)s [%(levelname)s] %(message)s"
    )
    try:
        session_dir = resolve_session_dir(Path(args.session_dir))
    except FileNotFoundError as exc:
        print(f"{COMMAND}: {exc}", file=sys.stderr)
        return 2
    narration = None
    if args.narrate:
        try:
            load_operator_env()
            narration = single_call(os.environ)
        except (EnvironmentIncomplete, ValueError) as exc:
            print(f"{COMMAND}: cannot narrate, {exc}", file=sys.stderr)
            return 1
    watch = WatchOptions(replay=args.replay, speed=args.speed)
    try:
        serve(session_dir, ServeOptions(args.host, args.port, watch, narration))
    except OSError as exc:
        print(f"{COMMAND}: cannot serve on {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = ["COMMAND", "add_parser", "main", "resolve_session_dir"]
