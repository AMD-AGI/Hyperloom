# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints: pausing.

A part of ``arbor.checkpoints``, which gives every name here back; import from there.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import time
from pathlib import Path

from arbor.checkpoints.layout import DIR, NAMES, PAUSE, PAUSED, _ISO_UTC, _REPLACE, _UTF8
from arbor.checkpoints.store import _write_json, load
from arbor.checkpoints.writing import Of, write

# The entry's logger, by its name: the same one as before the module was a package.
log = logging.getLogger("arbor.checkpoints")


# ── pause ─────────────────────────────────────────────────────────────────────────────────────────────────────────────


def request_pause(session_dir, reason: str = "") -> Path:
    """Ask the session's driver to pause at its next pass boundary: ``<session>/PAUSE``."""
    path = Path(session_dir) / PAUSE
    _write_json(
        path,
        {
            "at": time.strftime(_ISO_UTC, time.gmtime()),
            "reason": reason,
            "by": f"{os.environ.get('USER') or os.environ.get('USERNAME') or '?'}@{socket.gethostname()}",
        },
    )
    return path


def pause_requested(session_dir) -> dict | None:
    path = Path(session_dir) / PAUSE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding=_UTF8)) or {}
    except (OSError, ValueError):
        return {"reason": path.read_text(errors=_REPLACE).strip()[:200]}


def pause_now(of: Of, iteration: int, stop=None) -> dict:
    """The driver's pause at a pass boundary: its server stopped (``stop``), the tree checked committed, the checkpoint
    ``pause-NNNN`` written, ``paused.json`` recorded and ``PAUSE`` cleared. What was done."""
    from arbor.execute import workspace as ws

    config, session_dir = of.config, Path(of.session_dir)
    asked = pause_requested(session_dir) or {}
    out = {"iteration": int(iteration), "asked": asked, "at": time.strftime(_ISO_UTC, time.gmtime())}
    if stop is not None:
        try:
            stop(config)
            out["server"] = "stopped"
        except Exception as exc:  # the checkpoint matters more than the server's stop
            log.debug("the server was not stopped at a pause", exc_info=True)
            out["server"] = f"not stopped: {exc}"[:300]
    container, workspace = config.get("docker_container") or "", config.get("workspace_root") or ""
    if container and workspace:
        try:
            dirty = ws.git(container, workspace, *ws.STATUS).strip()
            out["tree_clean"] = not dirty
            if dirty:
                out["dirty"] = dirty.splitlines()[:20]
        except RuntimeError as exc:
            out["tree_clean"] = None
            out["tree_error"] = str(exc)[:300]
    name = f"pause-{int(iteration):04d}"
    if (session_dir / DIR / NAMES / f"{name}.json").exists():
        name = f"{name}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    try:
        write(of, iteration, name=name, reason=f"pause: {asked.get('reason') or 'asked'}")
        out["checkpoint"] = name
        out["id"] = (load(session_dir, name) or (0, {}))[1].get("id")
    except Exception as exc:  # the pause still ends the run; the record says the checkpoint failed
        log.debug("the pause's checkpoint was not written", exc_info=True)
        out["checkpoint_error"] = str(exc)[:300]
    _write_json(session_dir / PAUSED, out)
    with contextlib.suppress(OSError):
        (session_dir / PAUSE).unlink()
    return out
