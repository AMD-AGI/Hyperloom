# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: the server's files and environment, and the blocks a host's inputs make in a program.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import codecs
import os
from pathlib import Path

from arbor.component_parts.names import (
    LOG_NAME,
    MASK_KEYS,
    NOTES_MAX_BYTES,
    NOTES_RULE,
    PID_NAME,
    SERVER_DIR,
    _CONFIG_ATTR,
    _HOST,
    _REPLACE,
    _SESSION_FILE,
)
from arbor.component_parts.config import block, is_component, log, server_on_host


# ── the serving path's files ───────────────────────────────────────────────────


def server_paths(session_dir) -> tuple[Path, Path]:
    """(PID file, log) of the server Arbor launches: ``<session>/server/``, not /tmp."""
    d = Path(session_dir) / SERVER_DIR
    return d / PID_NAME, d / LOG_NAME


def strip_masks(env: dict | None) -> dict:
    """``env`` without ROCR_/HIP_/CUDA_VISIBLE_DEVICES: the host sets them, never Arbor
    (a server must never land on cards outside its lease)."""
    return {k: v for k, v in (env or {}).items() if k not in MASK_KEYS}


def seed_env(config) -> dict:
    """The server_env seeded into arbor/config.json: in component mode without the GPU
    masks, which the host owns and the agent's rules forbid it to touch."""
    env = dict((getattr(config, _CONFIG_ATTR, config) or {}).get("server_env") or {})
    return strip_masks(env) if server_on_host(config) else env


def gpu_list(value) -> list[int] | None:
    """``gpu_ids`` as a list of ints: "4,5,6,7" or [4, 5, 6, 7], since a host's manifest
    may write either (a list crashed every iteration before); None when there are none."""
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    ids = [int(g) for g in items if str(g).strip()]
    return ids or None


# ── the host's notes and its bench command ─────────────────────────────────────


def notes_block(config) -> str:
    """The host's notes (``component.notes``) for the agent's prompt; "" when it names none.

    Read at every iteration: the host adds to them as it merges. The first
    NOTES_MAX_BYTES go in, with a line saying the rest is in the file; a file that
    cannot be read is said to be so in the prompt and the log, never fatal.
    """
    raw = block(config).get("notes")
    if not is_component(config) or not isinstance(raw, str) or not raw.strip():
        return ""
    path = Path(os.path.expandvars(os.path.expanduser(raw.strip())))
    head = f"## What the host has already merged\n{NOTES_RULE}\n"
    text, size, cut, exc = _read_head(path)
    if exc is not None:
        log(f"the host's notes {path} could not be read: {exc}")
        return head + f"(Its notes, `{path}`, could not be read this iteration: {exc.strerror or exc}.)\n"
    if not text:
        return head + f"(Its notes, `{path}`, are empty: it lists nothing yet.)\n"
    out = head + f"Its notes, from `{path}`:\n\n{text}\n"
    if cut:
        out += (
            f"\n[The notes are {size} bytes and only the first {NOTES_MAX_BYTES} are "
            f"above: read the rest in `{path}` before you choose a change.]\n"
        )
    return out


def _read_head(path: Path) -> tuple[str, int, bool, OSError | None]:
    """A host's file for the prompt: (its first NOTES_MAX_BYTES as text, its size, cut, error)."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        return "", 0, False, exc
    cut = len(data) > NOTES_MAX_BYTES
    # Incremental, so a multi-byte character the cap splits is left out, not mangled.
    text = codecs.getincrementaldecoder("utf-8")(errors=_REPLACE).decode(data[:NOTES_MAX_BYTES], final=not cut).rstrip()
    return text, len(data), cut, None


# ── the host's dossier pass: component.stop_at "map" and component.profile ────

PROFILE_RULE = (
    "The host has profiled this tree already, and these are its numbers. Cite them in "
    "the dossier's profile part, and profile only what they do not cover."
)


def host_reviews(config) -> bool:
    """The host reviewed the campaign before it started this run (``component.review``)."""
    return is_component(config) and block(config).get("review") == _HOST


def stops_at_map(config) -> bool:
    """The host's dossier pass: the run ends once its map is set (``component.stop_at``)."""
    return is_component(config) and block(config).get("stop_at") == "map"


def profile_block(config) -> str:
    """The host's profile (``component.profile``, a file the host wrote: PRELUDE's op shares for
    MB) for the agent's prompt; "" when it names none. Read at every iteration, like the notes."""
    raw = block(config).get("profile")
    if not is_component(config) or not isinstance(raw, str) or not raw.strip():
        return ""
    path = Path(os.path.expandvars(os.path.expanduser(raw.strip())))
    head = f"## The host's profile\n{PROFILE_RULE}\n"
    text, size, cut, exc = _read_head(path)
    if exc is not None:
        log(f"the host's profile {path} could not be read: {exc}")
        return head + (
            f"(Its profile, `{path}`, could not be read this iteration: {exc.strerror or exc}. Profile on your own.)\n"
        )
    if not text:
        return head + f"(Its profile, `{path}`, is empty. Profile on your own.)\n"
    out = head + f"From `{path}`:\n\n{text}\n"
    if cut:
        out += (
            f"\n[The profile is {size} bytes and only the first {NOTES_MAX_BYTES} are above: "
            f"read the rest in `{path}`.]\n"
        )
    return out


def dossier_pass_block(config) -> str:
    """What a dossier pass's agent is told the run is for; "" for any other run."""
    if not stops_at_map(config):
        return ""
    host = block(config).get("host") or "the host"
    return (
        f"## The host's dossier pass\n"
        f"This run is {host}'s dossier pass. It writes the dossier and its map, and ends "
        "when the map is set: no iteration here works the map. The host splits the map's "
        "open directions among several Arbors, and each works its share alone. So:\n"
        "- LEARN only: read, measure and profile, and change nothing in the served tree.\n"
        "- Make each open direction a component one Arbor can work alone. Join directions "
        "with depends_on only when one cannot start before another is done: joined "
        "directions go to the same Arbor.\n"
        "- Rank every direction: the host deals them out in rank order.\n"
    )


def map_ready(campaign, state, session_dir) -> str | None:
    """A dossier pass's end, checked before each iteration: once the map is set, it is
    promoted as the next iteration would promote it (``directions.advance``), and its summary
    returned; None until then."""
    from arbor import directions

    doc, err = directions.load(session_dir)
    if not doc or err or directions.is_lane(doc):
        return None
    if doc.get("pending"):
        directions.advance(campaign, state, session_dir)
        state.save(Path(session_dir) / _SESSION_FILE)
        doc, err = directions.load(session_dir)
        if not doc or err:
            return None
    live = [d["id"] for d in doc.get("directions") or [] if d.get("status") == directions.OPEN]
    if doc.get("phase") != "active" or not live:
        return None
    return f"a map of {len(live)} open directions ({', '.join(live)}) in {directions.map_path(session_dir)}"


def bench_command(config) -> str | None:
    """The host's bench command (``component.bench_command``); None: the pack's bench."""
    cmd = block(config).get("bench_command")
    if not is_component(config) or not isinstance(cmd, str) or not cmd.strip():
        return None
    return cmd.strip()


def _bench_file_wrong(f) -> bool:
    """Whether ``component.bench_read.file`` is no path under the command's ``{out}``."""
    return not isinstance(f, str) or not f.strip() or f.startswith("/") or ".." in f.replace("\\", "/").split("/")


def _bench_keys_wrong(keys) -> bool:
    """Whether ``component.bench_read.keys`` is no map of metric keys to dotted paths."""
    return (
        not isinstance(keys, dict)
        or not keys
        or not all(isinstance(k, str) and k and isinstance(v, str) and v.strip() for k, v in keys.items())
    )


def _bench_require_wrong(require) -> bool:
    """Whether ``component.bench_read.require`` is no map of dotted paths to the scalar each must equal."""
    return not isinstance(require, dict) or not all(
        isinstance(k, str) and k.strip() and (v is None or isinstance(v, (str, int, float, bool)))
        for k, v in require.items()
    )


def fill_bench(command: str, port, out) -> str:
    """The host's bench command, a shell line (arbor/measure/commands.py), with ``{port}`` and ``{out}``
    filled and quoted for the shell, nothing else changed: any other braces in it (a JSON
    argument) stay as they are."""
    from arbor.measure import commands

    return commands.fill(commands.Command(commands.SHELL, line=command), {"port": port, "out": out}).line
