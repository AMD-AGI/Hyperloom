# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom inspect``: resolve the session directory and start the Inspector."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from hyperloom.inference_optimizer.session import paths

_SEARCH_DEPTH = 3
#: The argparse action of a switch, an option that takes no value and is on when given.
SWITCH = "store_true"


def _session_marks(path: Path) -> list[Path]:
    """What a session directory holds once it has started: a session file, the database every account opens, or the
    mark that the database is kept outside it."""
    return [
        *(path / name for name in paths.SESSION_FILES),
        paths.shared_db_path_for(path),
        paths.ledger_mark_path(path),
    ]


def _is_session(path: Path) -> bool:
    return any(mark.is_file() for mark in _session_marks(path))


def _started_at(path: Path) -> float:
    """When the session at *path* last wrote one of its session files; 0 when it has none."""
    times = [(path / name).stat().st_mtime for name in paths.SESSION_FILES if (path / name).is_file()]
    return max(times, default=0.0)


def resolve_session_dir(path: Path) -> Path:
    """Return *path* if it is a session, else the newest session up to three levels below it.

    This lets ``--session-dir`` take ``$USER_DATA_PATH/<model>`` (or the workspace root) as well as a session.
    Raises ``FileNotFoundError`` when there is none.
    """
    path = path.expanduser().absolute()
    if not path.is_dir():
        raise FileNotFoundError(f"not a directory: {path}")
    if _is_session(path):
        return path
    found: list[Path] = []
    level = [path]
    for _ in range(_SEARCH_DEPTH):
        level = [c for p in level for c in _subdirs(p)]
        found.extend(c for c in level if _is_session(c))
    if not found:
        marks = ", ".join(mark.relative_to(path).as_posix() for mark in _session_marks(path))
        raise FileNotFoundError(f"no session ({marks}) under {path}")
    return max(found, key=lambda p: (_started_at(p), p.name))


def _subdirs(path: Path) -> list[Path]:
    try:
        return [c for c in path.iterdir() if c.is_dir() and not c.name.startswith(".")]
    except OSError:
        return []


def add_inspect_arguments(insp: argparse.ArgumentParser) -> None:
    """The options of ``hyperloom inspect``."""
    insp.add_argument(
        "--session-dir",
        type=Path,
        required=True,
        help="Session directory, or a directory above sessions (e.g. $USER_DATA_PATH/<model>): the newest "
        "session below it is used.",
    )
    insp.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address. Default: 127.0.0.1; reach it from a laptop with kubectl port-forward. The Inspector has "
        "no authentication. A wildcard address (0.0.0.0, ::) serves requests whose Host names localhost, as a "
        "port-forward's does, and so serves the session's prompts, logs and artifacts to any client on the network "
        "that sends that Host. Another address serves them to anyone who can reach it. A warning says so.",
    )
    insp.add_argument("--port", type=int, default=8765, help="Port. Default: 8765.")
    insp.add_argument(
        "--replay",
        action=SWITCH,
        help="Replay the session on a virtual clock from its first record, with a scrubber in the page.",
    )
    insp.add_argument("--speed", type=float, default=1.0, help="Replay speed factor. Default: 1.0.")
    insp.add_argument(
        "--history-dir",
        type=Path,
        default=None,
        help="Where resource samples (memory, GPU) are kept so a restarted Inspector can backfill its chart; "
        "never inside the session. Default: $XDG_STATE_HOME/hyperloom-inspector or "
        "~/.local/state/hyperloom-inspector.",
    )
    insp.add_argument("--no-history", action=SWITCH, help="Keep resource samples in memory only.")
    insp.add_argument(
        "--token-dir",
        type=Path,
        default=None,
        help="Where the token timeline (every LLM call's tokens and cost over time, with running totals) is kept as "
        "<session>-<hash>.tokens.json, rewritten as the run goes; never inside the session. Default: --history-dir, "
        "else the same default.",
    )
    insp.add_argument("--no-token-file", action=SWITCH, help="Track tokens in memory only (no file).")
    insp.add_argument("--verbose", "-v", action="count", default=0, help="Verbose logging (-v INFO, -vv DEBUG)")
    _add_narrator_arguments(insp)


def _add_narrator_arguments(insp: argparse.ArgumentParser) -> None:
    insp.add_argument(
        "--narrate",
        action=SWITCH,
        help="Turn the narrator on: it calls the LLM from the environment to summarize the session and answer "
        "questions, and narrates on its own every 120 s while the page is open. Off by default, whatever "
        "credentials are set.",
    )
    insp.add_argument(
        "--llm-env-file",
        type=Path,
        default=None,
        help="With --narrate: a dotenv file to take the narrator's LLM settings from (ANTHROPIC_*, OPENAI_*, "
        "CLAUDE_MODEL, CLAUDE_CODE_OAUTH_TOKEN, HYPERLOOM_INSPECTOR_LLM_*) when the environment lacks them; nothing "
        "else is read from it. Without --narrate it is not read. Default: the environment only.",
    )
    insp.add_argument("--no-llm", action=SWITCH, help="Never call an LLM; contradicts --narrate.")


def run_inspect(args: argparse.Namespace) -> int:
    """Entry point for the ``inspect`` subcommand."""
    from hyperloom.inspector.history import default_history_dir
    from hyperloom.inspector.server import ServeOptions, serve
    from hyperloom.inspector.watcher import WatchOptions

    logging.basicConfig(
        level=logging.WARNING - 10 * min(args.verbose, 2), format="%(asctime)s %(name)s [%(levelname)s] %(message)s"
    )
    if args.narrate and args.no_llm:
        print("inspect: --narrate and --no-llm contradict each other: pass one", file=sys.stderr)
        return 2
    try:
        session_dir = resolve_session_dir(Path(args.session_dir))
    except FileNotFoundError as exc:
        print(f"inspect: {exc}", file=sys.stderr)
        return 2
    if args.llm_env_file is not None and args.narrate:
        from hyperloom.inspector.narrator import load_llm_env

        try:
            names = load_llm_env(args.llm_env_file)
        except OSError as exc:
            print(f"inspect: cannot read --llm-env-file: {exc.strerror or exc}", file=sys.stderr)
            return 2
        shown = ", ".join(names) or "none"
        print(f"Narrator: LLM settings taken from {args.llm_env_file}: {shown}", flush=True)
    try:
        history_dir = None if args.no_history else (args.history_dir or default_history_dir())
        token_dir = None if args.no_token_file else (args.token_dir or args.history_dir or default_history_dir())
        options = ServeOptions(
            host=args.host,
            port=args.port,
            history_dir=history_dir,
            token_dir=token_dir,
            narrate=args.narrate,
            watch=WatchOptions(replay=args.replay, speed=args.speed),
        )
        serve(session_dir, options)
    except OSError as exc:
        print(f"inspect: cannot serve on {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1
    return 0
