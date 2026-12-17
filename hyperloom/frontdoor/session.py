# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session directory and its manifest.

A session is one campaign's directory, where Hyperloom 1.x put it: ``<workspace>/<model>/<UTC>-<8 characters>/``,
or the directory ``--session-dir`` names. The front door writes ``manifest.json`` there at the start; the engine's
own session is the folder ``engine/`` inside it, and the engine's output goes to ``optimizer_runs/``.

A resume (``--resume-from``) reads the campaign from the manifest and starts the engine again on the same
``engine/``, which carries the campaign on.
"""

from __future__ import annotations

import json
import os
import re
import socket
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from hyperloom import __version__
from hyperloom.frontdoor import Refused
from hyperloom.frontdoor.flags import Campaign, Settings, differences
from hyperloom.frontdoor.launch import Launch

MANIFEST = "manifest.json"
MANIFEST_SCHEMA = "hyperloom.manifest/2"
BASE_LAUNCH = "base_launch.json"
BENCHMARK = "benchmark.yaml"
ENGINE_CONFIG = "engine_config.json"
ENGINE_DIR = "engine"
#: What the front door adds to the server's environment for the engine's bench, which reads its operating point
#: there. They are the harness's, not the launch's: a delivered launch does not carry them.
BENCH_ENV: tuple[str, ...] = ("ISL", "OSL", "NUM_GPUS")
DOSSIER_DIR = "dossier"
RUNS_DIR = "optimizer_runs"
ENV_WORKSPACE = "USER_DATA_PATH"
#: Made with the session, for the files a finished campaign leaves there.
_SKELETON = ("reports", "patches", RUNS_DIR)
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def workspace_root(environ: Mapping[str, str] | None = None) -> Path:
    """Where sessions go: ``$USER_DATA_PATH``, else ``~/hyperloom-workspace``."""
    environ = os.environ if environ is None else environ
    given = environ.get(ENV_WORKSPACE, "").strip()
    return Path(given).expanduser() if given else Path.home() / "hyperloom-workspace"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def model_basename(model: str) -> str:
    """``model`` (a path or an id) as a directory name: its last part, with anything but letters, digits, ``.``,
    ``_`` and ``-`` replaced."""
    stem = model.strip().rstrip("/").rsplit("/", 1)[-1]
    return _UNSAFE.sub("_", stem).strip("_.-") or "session"


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return path.resolve() != root.resolve()


def place(settings: Settings, campaign: Campaign, environ: Mapping[str, str] | None = None) -> Path:
    """Where a new session goes. Nothing is made yet. Refuses a ``--session-dir`` that is not an absolute path below
    the workspace, or that already holds a session."""
    root = workspace_root(environ)
    if settings.session_dir is None:
        return root / model_basename(campaign.model) / f"{utc_now()}-{uuid4().hex[:8]}"
    target = Path(settings.session_dir).expanduser()
    if not target.is_absolute():
        raise Refused(f"--session-dir {settings.session_dir!r} is not an absolute path")
    if not _within(target, root):
        raise Refused(f"--session-dir {settings.session_dir!r} is not a directory below ${ENV_WORKSPACE}={root}")
    if (target / MANIFEST).exists():
        raise Refused(f"--session-dir {settings.session_dir!r} already holds a session; resume it with --resume-from")
    return target


def create(session_dir: Path, launch: Launch) -> None:
    """Make the session directory, and keep the base launch in it."""
    for name in ("", *_SKELETON):
        (session_dir / name).mkdir(parents=True, exist_ok=True)
    (session_dir / BASE_LAUNCH).write_text(json.dumps(launch.document, indent=2) + "\n", encoding="utf-8")


def keep_benchmark(session_dir: Path, benchmark_config: str) -> None:
    """Keep the AgentX benchmark config the session was started with, as Hyperloom 1.x does."""
    (session_dir / BENCHMARK).write_bytes(Path(benchmark_config).expanduser().read_bytes())


def write_benchmark(session_dir: Path, text: str) -> None:
    """Write the AgentX workload a session's own flags gave, as the benchmark config the session keeps."""
    (session_dir / BENCHMARK).write_text(text, encoding="utf-8")


def manifest(
    session_dir: Path,
    settings: Settings,
    campaign: Campaign,
    launch: Launch,
    *,
    workspace: Path,
    engine: Mapping[str, Any],
    argv: Sequence[str],
    environ: Mapping[str, str] | None = None,
    bench: Mapping[str, Any] | None = None,
    tree_commit: str = "",
) -> dict[str, Any]:
    """The manifest of a new session."""
    return {
        "schema": MANIFEST_SCHEMA,
        "session_id": session_dir.name,
        "created_utc": utc_now(),
        "hyperloom_version": __version__,
        "model": campaign.model,
        "framework": campaign.framework,
        "gpu_type": campaign.gpu_type,
        "workload": campaign.workload,
        "campaign": campaign.document(launch.tp),
        "recorded": dict(settings.recorded),
        "noted": list(settings.noted),
        "launch": {"from": BASE_LAUNCH, "kind": launch.kind, "tp": launch.tp},
        "workspace_root": str(workspace),
        # The commit the served tree was at when the session was made: the tree the campaign began on.
        "tree_commit": tree_commit,
        # Which bench makes the session's numbers: inference_suite's rounds, or the engine pack's own.
        "bench": dict(bench or {"by": "engine"}),
        "user_data_path": str(workspace_root(environ)),
        "engine": dict(engine),
        "starts": [start(argv)],
    }


def start(argv: Sequence[str]) -> dict[str, Any]:
    """One start of the session's process. The command line's ``--extra-env`` values are left out: one may be a
    secret."""
    shown = []
    hide = False
    for word in argv:
        if hide:
            name, eq, _ = word.partition("=")
            shown.append(f"{name}=..." if eq else "...")
            hide = False
            continue
        if word.startswith("--extra-env="):
            shown.append(f"--extra-env={word.split('=', 2)[1]}=...")
            continue
        hide = word == "--extra-env"
        shown.append(word)
    # The host is kept with the start: a session's reports may be written again on another machine.
    return {"utc": utc_now(), "pid": os.getpid(), "host": socket.gethostname(), "argv": shown}


def write_manifest(session_dir: Path, document: Mapping[str, Any]) -> Path:
    path = session_dir / MANIFEST
    scratch = path.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)
    return path


def resume(settings: Settings, argv: Sequence[str]) -> tuple[Path, dict[str, Any]]:
    """The session ``--resume-from`` names, and its manifest with this start added. Refuses a directory that holds no
    2.0 session, and a command line that gives a campaign setting differently from the session's."""
    session_dir = Path(str(settings.resume_from)).expanduser()
    path = session_dir / MANIFEST
    if not path.is_file():
        raise Refused(f"--resume-from {session_dir} holds no session (no {MANIFEST})")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        document = None
    if not isinstance(document, dict) or document.get("schema") != MANIFEST_SCHEMA:
        raise Refused(f"--resume-from {session_dir} is not a Hyperloom 2.0 session; 2.0 resumes only its own")
    if (document.get("started_from") or {}).get("state"):
        raise Refused(
            f"--resume-from {session_dir}: the tree this session was to begin on was not laid, and "
            f"{document['started_from']['state']}; nothing was begun here"
        )
    if isinstance(document.get("merge"), dict):
        raise Refused(
            f"--resume-from {session_dir} is the session of a merge, which holds no campaign to carry on",
            "a campaign starts from what a merge left; a merge that was cut is taken up by the step that asked for it",
        )
    if not (session_dir / ENGINE_CONFIG).is_file():
        raise Refused(f"--resume-from {session_dir} has no {ENGINE_CONFIG}: the session never reached its start")
    lines = differences(settings, document.get("campaign") or {})
    if lines:
        raise Refused(*lines)
    document.setdefault("starts", []).append(start(argv))
    return session_dir.resolve(), document


__all__ = [
    "BASE_LAUNCH",
    "DOSSIER_DIR",
    "ENGINE_CONFIG",
    "ENGINE_DIR",
    "MANIFEST",
    "MANIFEST_SCHEMA",
    "RUNS_DIR",
    "create",
    "manifest",
    "model_basename",
    "place",
    "resume",
    "start",
    "workspace_root",
    "write_manifest",
]
