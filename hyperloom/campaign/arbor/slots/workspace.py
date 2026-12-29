# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Slots: a slot's own workspace: laid on the base, what it kept, its servers stopped.

A part of ``arbor.slots``, which gives every name here back; import from there.
"""

from __future__ import annotations

from pathlib import Path
from arbor import component
from arbor.execute import workspace as ws

from arbor.slots.layout import BASE_PREFIX, Slot, _BINARY, _GIT_RESET, _HARD, _HEAD, _REV_PARSE
from arbor.slots.packages import _apply


def prepare(slot: Slot, base: dict, label: str) -> str:
    """The slot's workspace at the round's base: reset to its first commit, the base's patch and config committed as
    one commit; that commit. RuntimeError when the base does not apply."""

    c, root = slot.container, slot.workspace
    ws.git(c, root, _GIT_RESET, "-q", _HARD, ws._root_commit(c, root))
    ws.git(c, root, "clean", "-fdq")
    patch = Path(base["patch"]).read_bytes() if base.get("patch") else b""
    if patch.strip():
        ok, err = _apply(c, root, patch)
        if not ok:
            raise RuntimeError(f"the base does not apply in slot {slot.name}: {err}")
    cfg = base.get("config") or {}
    env = component.strip_masks(cfg.get("server_env") or {})  # the slot's gpu_ids set its cards
    ws.write_workspace_config(c, root, env, cfg.get("server_flags") or "")
    return ws.commit(c, root, f"{BASE_PREFIX} {label}")


def workspace_kept(slot: Slot, base_commit: str, config: dict, out: Path, session_dir=None) -> dict | None:
    """What a worker kept in ``slot`` on top of ``base_commit``, also when that is nothing in the workspace: ``out``
    (the served files' diff), the config at both ends, the commit it ends at (``head``); with ``patch``: None for
    a worker that has a kept record and kept nothing in the workspace, for a caller that looks at the editable
    packages too (``package_additions``). None for a session with no kept record.

    ``session_dir``: the worker's session. The addition then ends at the commit the worker last kept (its
    ``kept.json``, arbor/execute/kept.py), not at the workspace's HEAD. A worker that was killed inside an iteration
    leaves that iteration's commit at HEAD: it never judged it and never went back to its kept tree, so taken from
    HEAD the change would reach the master's integration past the worker's own gates. Where the workspace was left
    at another tree than the kept one, the addition says so (``left``: the kept commit and the workspace's). A
    session with no kept record never started its first iteration: it kept nothing. Trees are compared, not
    commits: after a revert HEAD is a restore commit whose tree is the kept one."""

    c, root = slot.container, slot.workspace
    head, left = ws.git(c, root, _REV_PARSE, _HEAD), None
    if session_dir is not None:
        from arbor.execute import kept

        point = kept.load(session_dir)
        if point is None:
            return None
        at, head = head, point["workspace"]
        if ws.git(c, root, _REV_PARSE, f"{head}^{{tree}}") != ws.git(c, root, _REV_PARSE, f"{at}^{{tree}}"):
            left = {"kept": head, "workspace": at}
    out.parent.mkdir(parents=True, exist_ok=True)
    ws._write_diff(c, root, out, _BINARY, base_commit, head, "--", *ws.landed_pathspec(config))
    before = ws.config_at(c, root, base_commit) or {}
    after = ws.config_at(c, root, head) or {}
    from arbor.execute.flagsets import flags_from_workspace

    if not out.read_bytes().strip() and flags_from_workspace(before) == flags_from_workspace(after):
        out.unlink()  # no file, no addition (a run's records once read an empty one as one)
        return {
            "patch": None,
            "base_config": before,
            "config": after,
            "head": head,
            "base": base_commit,
            **({"left": left} if left else {}),
        }
    return {
        "patch": str(out),
        "base_config": before,
        "config": after,
        "head": head,
        "base": base_commit,
        **({"left": left} if left else {}),
    }


def addition(slot: Slot, base_commit: str, config: dict, out: Path, session_dir=None) -> dict | None:
    """What a worker kept in ``slot``'s workspace on top of ``base_commit`` (``workspace_kept``); None when it kept
    nothing there."""
    found = workspace_kept(slot, base_commit, config, out, session_dir)
    return found if found and found["patch"] is not None else None


def stop(slot: Slot) -> None:
    """Stop whatever server the slot's container still runs, so its cards are free for the master's A/Bs."""

    stop_server(slot.container, list(slot.gpu_ids))


def stop_master(config: dict) -> None:
    """Stop whatever server the master's container still runs, before the slots take the cards."""

    stop_server(config.get("docker_container", ""), component.gpu_list(config.get("gpu_ids")))


def stop_server(container: str, gpu_ids: list[int] | None) -> None:
    if not container or container == ws.HOST:
        return
    from arbor.execute.preflight import stop_server as stop_it

    stop_it(container, gpu_ids=gpu_ids)
