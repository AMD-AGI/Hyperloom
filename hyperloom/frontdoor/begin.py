# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a new campaign begins, when its command line says so (``--start-from``).

A campaign begins on the served tree as it stands unless it is told otherwise. ``--start-from DIR`` begins it on
what the session in ``DIR`` kept: that session's kept tree, laid into the served tree before the campaign's first
start, and its kept launch as the launch the campaign begins with. ``--start-from installed`` begins it on the tree
as it was installed, whatever an earlier campaign in the same place left of it. A flow that merges what several
campaigns kept gives each of them a start, so that all began on the same tree.

The engine lays the tree (``arbor lay``): the front door knows the served tree's files and neither the libraries
built from them nor the packages beside them. The engine records where it laid the campaign (the commit and its
tree), and takes that as the campaign's start by itself; the front door names no commit to it.

The lay needs the session's config, so the session is made before it. A lay that is refused, or that fails and
puts the tree back, leaves the tree as it found it: the session that was just made is taken away and the run is
refused with the engine's words. A lay that could not put the tree back leaves everything for a person to see.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, engine, export, flags, launch, merge, session

#: The manifest's key for where a campaign was started from.
KEY = "started_from"
INSTALLED = flags.INSTALLED
#: The mark of a start whose lay left the served tree neither as it was found nor laid.
UNSAFE = "the served tree could not be put back"
#: The mark of a start whose lay found the session held by another process.
HELD = "another process holds the session"
_START_FILE = "start.json"


def of(settings: flags.Settings) -> Path | str | None:
    """What the command line says the campaign begins on: a session's directory, the word for the tree as
    installed, or ``None`` for the tree as it stands. A directory that is really named like the word is given
    with a path (``./installed``)."""
    given = settings.start_from
    if not given:
        return None
    return INSTALLED if given == INSTALLED else Path(given).expanduser().resolve()


def held(start_dir: Path, campaign: flags.Campaign) -> dict[str, Any]:
    """The manifest of the session a campaign starts from. Refuses a session with no current export of what its
    campaign kept, and one of another model, framework, workload or tensor-parallel size than this campaign's:
    the kept tree and the kept launch are of that campaign."""
    document = export.held(start_dir, "--start-from")
    theirs = document.get("campaign") or {}
    differ = [
        name
        for name, ours, other in (
            ("the model", campaign.model, document.get("model")),
            ("the framework", campaign.framework, document.get("framework")),
            ("the workload", campaign.workload, document.get("workload")),
        )
        if ours != other
    ]
    if campaign.tp is not None and campaign.tp != theirs.get("tp"):
        differ.append("the tensor-parallel size")
    if differ:
        raise Refused(
            f"--start-from {start_dir}: this campaign and that session's differ in {', '.join(differ)}; what a "
            "campaign kept is a tree and a launch for the thing it ran"
        )
    return document


def launch_of(start_dir: Path, document: Mapping[str, Any], campaign: flags.Campaign) -> launch.Launch:
    """The launch a campaign that starts from ``start_dir`` begins with: what that session's campaign kept, with
    this command line's ``--server-args`` and ``--extra-env`` after it, as they go after any base launch."""
    tp = int((document.get("campaign") or {}).get("tp") or 1)
    kept = merge.kept_launch(start_dir, tp)
    words = " ".join(part for part in (kept.flags, campaign.server_args) if part)
    env = {**kept.env, **campaign.extra_env}
    for mask in launch.GPU_MASKS & set(env):
        raise Refused(f"--extra-env sets {mask}; the cards a run sees are the ones its process sees")
    return launch.Launch(flags=words, env=env, tp=tp, document=kept.document, kind=KEY)


def lay(
    session_dir: Path,
    document: dict[str, Any],
    begins: Path | str,
    env: Mapping[str, str],
    say: Callable[[str], None],
) -> None:
    """Have the engine lay what the campaign begins on into the served tree, and keep where it began in the
    session's manifest ``document``. ``begins`` is a session's directory or ``INSTALLED``; ``env`` is the
    engine's environment. Refuses, with the engine's words, a lay that did not lay."""
    said: list[str] = []
    named = INSTALLED if begins == INSTALLED else str(Path(begins) / session.ENGINE_DIR)
    log = session_dir / session.RUNS_DIR / "lay.log"
    code = engine.run(
        engine.lay_command(session_dir / session.ENGINE_CONFIG, named),
        env,
        log,
        on_line=lambda line: said.append(line.decode(errors="replace").rstrip()),
    )
    where = _read(session_dir / session.ENGINE_DIR / _START_FILE) if code == 0 else {}
    if code == 0 and where.get("head"):
        document.update(tree_commit=str(where["head"]), tree=str(where.get("tree") or ""))
        document[KEY] = {"from": str(begins), "head": str(where["head"]), "tree": str(where.get("tree") or "")}
        session.write_manifest(session_dir, document)
        say(
            "the campaign begins on "
            + ("the tree as installed" if begins == INSTALLED else f"what the session {begins} kept")
            + f": the engine laid it ({str(where['head'])[:12]})"
        )
        return
    words = [line for line in said if line.strip()][-6:]
    if code == engine.ENGINE_TREE_NOT_PUT_BACK:
        document[KEY] = {"from": str(begins), "state": UNSAFE}
        session.write_manifest(session_dir, document)
        raise Refused(
            f"the engine could not lay what the campaign begins on, and {UNSAFE}: it needs a person before "
            "anything is served from it",
            *words,
            f"the session it was laid for is left as it is, for its records: {session_dir}",
        )
    if code == engine.ENGINE_LEASE_HELD:
        # A live process holds the session that was made a moment ago: whoever it is, it is not taken away under it.
        document[KEY] = {"from": str(begins), "state": HELD}
        session.write_manifest(session_dir, document)
        raise Refused(
            f"the engine did not lay what the campaign begins on: {HELD}; the session is left as it is",
            *words,
            f"look at what runs on {session_dir} before anything is begun there",
        )
    # Refused, or failed with the tree put back: nothing was begun, so the session made for it is taken away.
    shutil.rmtree(session_dir, ignore_errors=True)
    raise Refused(
        f"the engine did not lay what the campaign begins on (it exited {code}); the served tree is as it was, "
        "and no session is left",
        *words,
    )


def _read(path: Path) -> dict[str, Any]:
    import json

    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


__all__ = ["HELD", "INSTALLED", "KEY", "UNSAFE", "held", "launch_of", "lay", "of"]
