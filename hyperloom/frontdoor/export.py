# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The export of what a campaign kept: its kept tree and its kept launch, as something that travels.

Only the engine can write one, and only while the campaign's own container holds its tree. A merge of campaigns
takes two, and a campaign may start from one. The front door asks for it at a campaign's close (``ask``) and reads
nothing of it: where an export lies below a session, and what is in it, are the engine's. What the front door
keeps is a mark in the session's manifest: whether the export was written, the engine's exit code, the time, and
the commit the campaign had kept then, by which a later reader tells an export of the session's kept point from
one of an earlier (``held``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, engine, jobs, session

#: The manifest's key for the mark, and the states it may have.
KEY = "export"
WRITTEN, NOT_WRITTEN = "written", "not written"


def mark(session_dir: Path, code: int | None) -> dict[str, Any]:
    """The manifest's mark for an export the engine was asked for and exited ``code`` on (``None``: it could not
    be started), at the commit the session's campaign has kept now."""
    return {
        "state": WRITTEN if code == 0 else NOT_WRITTEN,
        "engine_exit": code,
        "utc": session.utc_now(),
        "kept": jobs.kept_commit(session_dir / session.ENGINE_DIR),
    }


def ask(session_dir: Path, document: dict[str, Any], env: Mapping[str, str], say: Callable[[str], None]) -> None:
    """Ask the engine for the export of what the finished campaign of ``session_dir`` kept, and keep the mark in
    its manifest ``document``. ``env`` is the engine's environment. Asked once, straight after the engine's end:
    what follows a campaign checks other commits out of the tree.

    An export that is not written takes nothing from the campaign: ``say`` gets one line, and the caller exits as
    it would have."""
    log = session_dir / session.RUNS_DIR / f"export-{len(document['starts']):03d}.log"
    image = str((document.get("recorded") or {}).get("docker_image") or "")
    try:
        code = engine.run(engine.export_command(session_dir / session.ENGINE_CONFIG, image=image), env, log)
    except OSError as error:
        code = None
        say(f"the engine's export could not be started ({error})")
    document[KEY] = mark(session_dir, code)
    session.write_manifest(session_dir, document)
    if code != 0:
        say(
            f"the engine wrote no export of what this campaign kept (it exited {code}; its words are in {log}): "
            "the campaign's result stands, and a merge or a campaign that starts from this session will be refused"
        )


def held(directory: Path, what: str) -> dict[str, Any]:
    """The manifest of the session ``directory``, which a caller names as ``what`` (the base of a merge, what a
    campaign starts from). Refuses a directory that holds no session, a session with no written export, and one
    whose campaign was carried on since its export was written."""
    try:
        document = json.loads((directory / session.MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        document = None
    if not isinstance(document, dict) or document.get("schema") != session.MANIFEST_SCHEMA:
        raise Refused(f"{what}, {directory}, holds no Hyperloom 2.0 session")
    written = document.get(KEY) if isinstance(document.get(KEY), dict) else {}
    if written.get("state") != WRITTEN:
        raise Refused(
            f"{what}, {directory}, has no export of what its campaign kept: the campaign did not finish, or it "
            "ended before Hyperloom asked the engine for exports",
            "a campaign that is carried on to its end leaves one: hyperloom optimize --resume-from " + str(directory),
        )
    if str(written.get("kept") or "") != jobs.kept_commit(directory / session.ENGINE_DIR):
        raise Refused(
            f"{what}, {directory}, was carried on since its export was written: the export is of an earlier "
            "kept point than the session's",
        )
    return document


__all__ = ["KEY", "NOT_WRITTEN", "WRITTEN", "ask", "held", "mark"]
