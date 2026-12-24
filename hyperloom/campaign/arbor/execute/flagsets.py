# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A campaign's server flags and environment as maps, and their three-way merge.

What a campaign serves with is a tree and two flat maps beside it: ``server_flags`` (a command line) and
``server_env``. A workspace keeps them in ``arbor/config.json`` as ``{server_env, server_flags: str}``. To compare two
workspaces, or to merge what two workers kept onto one base, they are read as maps first (``flags_from_workspace``),
merged key by key (``merge_flag_sets``), and written back (``flags_to_workspace``). A key both sides changed to
different values is a conflict, a result and not an error (``FlagConflict``).

The integration merges with these (arbor/launcher/integrate.py), and a slot compares a worker's config with its base's
(arbor/slots/).
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass


@dataclass(frozen=True)
class FlagConflict:
    keys: tuple[str, ...]


def merge_flags(base: dict, ours: dict, theirs: dict) -> dict | FlagConflict:
    """3-way merge of a flat flag map (server_flags or server_env). None means absent."""
    out, clash = {}, []
    for key in sorted(set(base) | set(ours) | set(theirs)):
        b, o, t = base.get(key), ours.get(key), theirs.get(key)
        if t == b:
            v = o
        elif o == b or o == t:
            v = t
        else:
            clash.append(key)
            continue
        if v is not None:
            out[key] = v
    return FlagConflict(tuple(clash)) if clash else out


def parse_server_flags(text: str) -> dict:
    """A server_flags string as {flag: value}; a bare flag is True. Order is kept."""
    tokens, out, i = shlex.split(text or ""), {}, 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--") and "=" in tok:
            key, _, value = tok.partition("=")
            out[key] = value
        elif tok.startswith("--"):
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if nxt is not None and not nxt.startswith("--"):
                out[tok], i = nxt, i + 1
            else:
                out[tok] = True
        else:
            out[f"_pos{i}"] = tok
        i += 1
    return out


def render_server_flags(flags: dict) -> str:
    parts = []
    for key, value in flags.items():
        if key.startswith("_pos"):
            parts.append(shlex.quote(str(value)))
        elif value is True:
            parts.append(key)
        elif value is not None and value is not False:
            parts += [key, shlex.quote(str(value))]
    return " ".join(parts)


def flags_from_workspace(ws: dict) -> dict:
    """arbor/config.json ({server_env, server_flags: str}) as the maps merges work on."""
    flags = ws.get("server_flags") or ""
    return {
        "server_env": {k: (v if isinstance(v, dict) else str(v)) for k, v in (ws.get("server_env") or {}).items()},
        "server_flags": parse_server_flags(flags) if isinstance(flags, str) else dict(flags),
    }


def flags_to_workspace(flags: dict) -> dict:
    """The maps back into what a campaign config and arbor/config.json hold."""
    return {
        "server_env": dict(flags.get("server_env") or {}),
        "server_flags": render_server_flags(flags.get("server_flags") or {}),
    }


def workspace_from_session(doc) -> dict | None:
    """A session's workspace_config.json as {server_env, server_flags}, or None.

    The driver's mirror wraps it, {"workspace_config": {...}, "seed_digest", "job", "at"}
    (arbor/execute/flag_keeps.py); a bare one is read as it is.
    """
    if not isinstance(doc, dict):
        return None
    inner = doc.get("workspace_config") if "workspace_config" in doc else doc
    if isinstance(inner, dict) and ("server_env" in inner or "server_flags" in inner):
        return inner
    return None


def merge_flag_sets(base: dict, ours: dict, theirs: dict) -> dict | FlagConflict:
    """{"server_flags": {...}, "server_env": {...}} merged per map."""
    out, clash = {}, []
    for part in sorted(set(base) | set(ours) | set(theirs)):
        r = merge_flags(base.get(part) or {}, ours.get(part) or {}, theirs.get(part) or {})
        if isinstance(r, FlagConflict):
            clash += [f"{part}.{k}" for k in r.keys]
        else:
            out[part] = r
    return FlagConflict(tuple(clash)) if clash else out
