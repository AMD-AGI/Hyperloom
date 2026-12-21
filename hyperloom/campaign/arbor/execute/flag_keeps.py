# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The flag KEEPs across containers.

A KEEP that changes the server's flags or environment lands in the container's ``arbor/config.json``. A campaign
that goes on in a fresh container (the next job of a chain, a host's next leg, a restart) gets one seeded from
the config, and its first iteration there would run without the flags its KEEPs added. So each such KEEP is
mirrored to the session (``workspace_config.json``, beside ``landed.patch``), and a start in a fresh container
puts the mirror back, unless the operator changed the seed meanwhile.

Every run in a container uses this, rolling or not (arbor/driver.py after a KEEP, arbor/master/ at a start).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path


_logger = logging.getLogger(__name__)


def _say(msg: str) -> None:
    print(f"[arbor] roll: {msg}", flush=True)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def seed_digest(config: dict) -> str:
    """The campaign config's server_env and server_flags: what a fresh container is seeded with."""
    seed = {"server_env": config.get("server_env", {}), "server_flags": config.get("server_flags", "")}
    return hashlib.sha256(json.dumps(seed, sort_keys=True).encode()).hexdigest()[:16]


def mirror_workspace_config(config: dict, session: Path, job: str = "", clock=time.time) -> None:
    """Copy the container's arbor/config.json (flag KEEPs) to the session, beside landed.patch."""
    container, workspace = config.get("docker_container", ""), config.get("workspace_root", "")
    if not container or not workspace:
        return
    try:
        from arbor.execute.workspace import read_workspace_config

        ws = read_workspace_config(container, workspace)
    except Exception as exc:
        # Bookkeeping after a verdict: whatever the container answers, the KEEP stands, and the line says so.
        _logger.debug("the container's arbor/config.json was not read for its mirror", exc_info=True)
        _say(f"could not read arbor/config.json to mirror it: {exc}")
        return
    if ws:
        _atomic_write(
            Path(session) / "workspace_config.json",
            json.dumps(
                {"workspace_config": ws, "seed_digest": seed_digest(config), "job": job, "at": clock()}, indent=1
            )
            + "\n",
        )


def restore_workspace_config(config: dict, session: Path) -> bool:
    """Into a fresh container: the mirrored flag KEEPs, unless the operator changed the seed."""
    m = _read_json(Path(session) / "workspace_config.json")
    container, workspace = config.get("docker_container", ""), config.get("workspace_root", "")
    if not m or not container or not workspace:
        return False
    if m.get("seed_digest") != seed_digest(config):
        _say(
            "workspace_config.json predates a change to the config's server_env/server_flags -- "
            "the operator's edit wins, not restoring it"
        )
        return False
    try:
        from arbor.execute.workspace import git, read_workspace_config, write_workspace_config

        cur = read_workspace_config(container, workspace)
        seed = {"server_env": config.get("server_env", {}), "server_flags": config.get("server_flags", "")}
        want = m.get("workspace_config") or {}
        if cur == want:
            return False
        if cur and cur != seed:
            _say("the container's arbor/config.json is neither the seed nor the mirror -- leaving it")
            return False
        write_workspace_config(container, workspace, want.get("server_env", {}), want.get("server_flags", ""))
        git(container, workspace, "add", "-f", "arbor/config.json")
        git(container, workspace, "commit", "-q", "-m", "restore: workspace config")
        _say("restored arbor/config.json (flag KEEPs) from the session")
        return True
    except Exception as exc:
        # A start goes on without the mirror, whatever the container answers: the line says the flags are the seed's.
        _logger.debug("the mirrored arbor/config.json was not put back", exc_info=True)
        _say(f"could not restore arbor/config.json: {exc}")
        return False
